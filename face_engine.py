"""Multi-face detection + recognition backend (pure OpenCV, no dlib).

Detection:   YuNet  (cv2.FaceDetectorYN, OpenCV Zoo face_detection_yunet_2023mar.onnx)
             with a fallback chain for hard webcam frames, tried only when the previous
             step found nothing: low-confidence YuNet -> contrast-enhanced (CLAHE + gamma)
             -> 2x upscale (far faces) -> rotated +-30 deg (tilted heads) -> Haar
             frontal/profile proposals re-checked by YuNet. last_timings["detector"] says
             which step found the faces.
Recognition: SFace  (cv2.FaceRecognizerSF, OpenCV Zoo face_recognition_sface_2021dec.onnx)

A face is "recognized" when the cosine similarity between its 128-d SFace
embedding and the best enrolled embedding of a person is >= match_threshold
(0.363 is the threshold recommended by the SFace authors / OpenCV docs).
Every recognition result can be appended to a CSV log.
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DET_MODEL = "face_detection_yunet_2023mar.onnx"
REC_MODEL = "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    DET_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + DET_MODEL,
    REC_MODEL: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + REC_MODEL,
}
DEFAULT_DB = HERE / "known_faces.npz"
UNKNOWN = "Unknown"
CSV_FIELDS = ["timestamp", "source", "frame", "face_idx", "name", "similarity",
              "det_score", "x", "y", "w", "h"]


UPLOAD_MAX_SIDE = 1600      # enrollment / photo uploads are scaled to this before any processing


def load_image_bytes(data: bytes, max_side: int = UPLOAD_MAX_SIDE) -> np.ndarray | None:
    """Decode an uploaded photo without holding a full-size copy: big JPEGs are decoded at
    1/2, 1/4 or 1/8 size directly (cv2.IMREAD_REDUCED_*), then resized to max_side.
    EXIF rotation is applied (phone portraits come out upright). None if unreadable."""
    buf = np.frombuffer(data, np.uint8)
    flag = cv2.IMREAD_COLOR
    if len(data) > 1_500_000:
        probe = cv2.imdecode(buf, cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if probe is not None:
            side = max(probe.shape[:2]) * 8
            for f, k in ((cv2.IMREAD_REDUCED_COLOR_8, 8), (cv2.IMREAD_REDUCED_COLOR_4, 4),
                         (cv2.IMREAD_REDUCED_COLOR_2, 2)):
                if side / k >= max_side:
                    flag = f
                    break
    img = cv2.imdecode(buf, flag)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def ensure_models(models_dir: Path = MODELS_DIR) -> None:
    """Download the two ONNX models from the official OpenCV Zoo if missing."""
    import urllib.request
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = models_dir / name
        if not path.exists() or path.stat().st_size < 100_000:
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, path)


@dataclass
class FaceResult:
    box: tuple[int, int, int, int]   # x, y, w, h in original-image pixels
    det_score: float
    name: str
    similarity: float                # best cosine similarity (−1..1); 0 if DB empty
    candidates: list = None          # top people as [(name, similarity)], best first
    crop: np.ndarray = None          # 112x112 aligned face (BGR) used for the embedding


class FaceDB:
    """Enrolled faces: one or more embeddings per person, persisted as .npz."""

    def __init__(self, path: Path = DEFAULT_DB):
        self.path = Path(path)
        self.names: list[str] = []
        self.feats = np.zeros((0, 128), dtype=np.float32)
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.names = [str(n) for n in data["names"]]
            self.feats = data["feats"].astype(np.float32)

    def add(self, name: str, feat: np.ndarray) -> None:
        self.names.append(name)
        self.feats = np.vstack([self.feats, _l2norm(feat).reshape(1, -1)])

    def remove(self, name: str) -> int:
        keep = [i for i, n in enumerate(self.names) if n != name]
        removed = len(self.names) - len(keep)
        self.names = [self.names[i] for i in keep]
        self.feats = self.feats[keep] if keep else np.zeros((0, 128), np.float32)
        return removed

    def people(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for n in self.names:
            out[n] = out.get(n, 0) + 1
        return out

    def save(self) -> None:
        np.savez(self.path, names=np.array(self.names, dtype=str), feats=self.feats)

    def match(self, feat: np.ndarray) -> tuple[str | None, float]:
        """Return (best person name, cosine similarity) or (None, 0.0) if empty."""
        if not self.names:
            return None, 0.0
        sims = self.feats @ _l2norm(feat).reshape(-1)
        i = int(np.argmax(sims))
        return self.names[i], float(sims[i])

    def _person_index(self):
        """(people, template -> person id), cached until the database changes."""
        key = (len(self.names), id(self.feats), float(self.feats.sum()) if len(self.names) else 0.0)
        if getattr(self, "_pidx_key", None) != key:
            people = list(dict.fromkeys(self.names))
            pos = {n: i for i, n in enumerate(people)}
            self._pidx = (people, np.array([pos[n] for n in self.names], np.intp))
            self._pidx_key = key
        return self._pidx

    def best_per_person(self, feats: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Vectorised: one matrix product for all query faces x all templates, then the best
        template per person. feats: (n, 128) -> (people, (n, people) similarities)."""
        people, pid = self._person_index()
        q = np.asarray(feats, np.float32).reshape(-1, 128)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        sims = q @ self.feats.T                                     # (n, templates)
        out = np.full((len(q), len(people)), -1.0, np.float32)
        np.maximum.at(out.T, pid, sims.T)                           # max over each person's templates
        return people, out

    def rank(self, feat: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """Best similarity per person, top-k, best first."""
        if not self.names:
            return []
        people, sims = self.best_per_person(feat)
        order = np.argsort(-sims[0], kind="stable")[:k]
        return [(people[i], round(float(sims[0][i]), 4)) for i in order]


def _iou_xywh(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return float(inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-6))


def _l2norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def enhance(img: np.ndarray) -> np.ndarray:
    """Low-light / backlight rescue: CLAHE on the L channel, then lift the shadows with a
    gamma chosen from the median brightness (dark frames get a stronger lift)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    med = float(np.median(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))) / 255.0
    gamma = float(np.clip(np.log(0.5) / np.log(min(max(med, 0.05), 0.95)), 0.4, 1.0))
    if gamma < 0.97:
        out = cv2.LUT(out, (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8))
    return out


def _haar(name: str):
    c = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return None if c.empty() else c


class FaceEngine:
    """rescue_threshold: minimum YuNet score accepted by the fallback steps, which only run
    when nothing passed det_threshold. robust=False gives the plain single-pass YuNet."""

    def __init__(self, db: FaceDB | None = None, models_dir: Path = MODELS_DIR,
                 det_threshold: float = 0.8, match_threshold: float = 0.363,
                 max_side: int = 1280, robust: bool = True, rescue_threshold: float = 0.6):
        ensure_models(models_dir)
        self.det_threshold = det_threshold
        self.rescue_threshold = rescue_threshold
        # the network keeps candidates down to this floor; each step filters by its own threshold
        self.detector = cv2.FaceDetectorYN.create(
            str(models_dir / DET_MODEL), "", (320, 320), self._floor(), 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(models_dir / REC_MODEL), "")
        self.db = db if db is not None else FaceDB()
        self.match_threshold = match_threshold
        self.max_side = max_side
        self.robust = robust
        self.heavy_rescue = True     # live mode turns the slow steps (2x upscale, Haar) off on some frames
        self.last_timings: dict = {}
        self._cascades = None

    def _floor(self) -> float:
        return min(0.45, self.det_threshold, self.rescue_threshold)

    def set_thresholds(self, det_threshold: float | None = None, match_threshold: float | None = None):
        if det_threshold is not None:
            self.det_threshold = det_threshold
            self.detector.setScoreThreshold(self._floor())
        if match_threshold is not None:
            self.match_threshold = match_threshold

    # ---- low level -------------------------------------------------------
    def _detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Detect on a (possibly downscaled) copy. Returns (small_img, faces, scale)."""
        if img is None or getattr(img, "size", 0) == 0:
            raise ValueError("empty image (unreadable file?)")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        h, w = img.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = img if scale == 1.0 else cv2.resize(img, (int(w * scale), int(h * scale)))
        small = np.ascontiguousarray(small)
        raw = self._yunet(small)
        faces = raw[raw[:, 14] >= self.det_threshold]
        self.last_detector = "yunet"
        if len(faces) or not self.robust:
            return small, faces, scale
        return self._rescue(small, raw, scale)

    def _yunet(self, img: np.ndarray) -> np.ndarray:
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.detector.detect(img)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def _rescue(self, small: np.ndarray, raw: np.ndarray, scale: float):
        """Fallback chain for frames where YuNet found nothing above det_threshold.
        Returns (image to align on, faces in that image's pixels, its scale to the input)."""
        thr = self.rescue_threshold
        keep = lambda f: f[f[:, 14] >= thr]  # noqa: E731
        empty = np.zeros((0, 15), np.float32)
        if len(keep(raw)):
            self.last_detector = "yunet-low"
            return small, keep(raw), scale
        bright = enhance(small)
        faces = keep(self._yunet(bright))
        if len(faces):
            self.last_detector = "yunet+enhance"
            return bright, faces, scale
        h, w = small.shape[:2]
        for ang in (30, -30):                                 # tilted heads
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            faces = keep(self._yunet(cv2.warpAffine(bright, M, (w, h), borderMode=cv2.BORDER_REPLICATE)))
            if len(faces):
                self.last_detector = "yunet-rotated"
                return bright, self._unrotate(faces, cv2.invertAffineTransform(M)), scale
        if not self.heavy_rescue:
            self.last_detector = "none"
            return small, empty, scale
        if max(small.shape[:2]) <= 960:                       # far / tiny faces on webcam frames
            big = cv2.resize(bright, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            faces = keep(self._yunet(big))
            if len(faces):
                self.last_detector = "yunet-2x"
                return big, faces, scale * 2
        faces = self._haar_verified(bright)
        if len(faces):
            self.last_detector = "haar+yunet"
            return bright, faces, scale
        self.last_detector = "none"
        return small, empty, scale

    @staticmethod
    def _unrotate(faces: np.ndarray, Minv: np.ndarray) -> np.ndarray:
        out = faces.copy()
        for f in out:
            x, y, w, h = f[:4]
            corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], np.float32)
            pts = np.vstack([corners, f[4:14].reshape(5, 2)])
            pts = pts @ Minv[:, :2].T + Minv[:, 2]
            x0, y0 = pts[:4].min(0)
            x1, y1 = pts[:4].max(0)
            f[:4] = [x0, y0, x1 - x0, y1 - y0]
            f[4:14] = pts[4:].reshape(-1)
        return out

    def _haar_verified(self, img: np.ndarray) -> np.ndarray:
        """Haar frontal + profile cascades propose regions; each region is cropped with a
        margin, upscaled and re-checked by YuNet, which also supplies the 5 landmarks that
        SFace alignment needs. Unconfirmed Haar boxes are dropped (no false boxes on walls)."""
        if self._cascades is None:
            self._cascades = [c for c in (_haar("haarcascade_frontalface_default.xml"),
                                          _haar("haarcascade_profileface.xml")) if c is not None]
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        r = min(1.0, 480.0 / max(gray.shape[:2]))             # Haar on <= 480 px: fast enough for live
        gray = cv2.resize(gray, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else gray
        min_side = max(16, min(gray.shape[:2]) // 24)
        boxes = []
        for c in self._cascades:
            for flip in (False, True) if c is self._cascades[-1] else (False,):
                g = cv2.flip(gray, 1) if flip else gray
                for x, y, w, h in c.detectMultiScale(g, 1.15, 4, minSize=(min_side, min_side)):
                    x = g.shape[1] - x - w if flip else x
                    boxes.append(tuple(int(v / r) for v in (x, y, w, h)))
        H, W = img.shape[:2]
        found = []
        for x, y, w, h in boxes[:12]:
            m = int(0.6 * max(w, h))
            x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
            crop = img[y0:y1, x0:x1]
            k = max(1.0, 240.0 / max(crop.shape[:2]))
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
            faces = self._yunet(np.ascontiguousarray(crop))
            faces = faces[faces[:, 14] >= max(0.5, self._floor())]
            for f in faces:
                f = f.copy()
                f[:14] /= k
                f[0:14:2] += x0
                f[1:14:2] += y0
                if all(_iou_xywh(f[:4], g[:4]) < 0.3 for g in found):
                    found.append(f)
        return np.array(found, np.float32).reshape(-1, 15)

    def embed_faces(self, img: np.ndarray):
        """Return [(face_row_in_small_coords, scale, 128-d embedding, aligned_crop)].

        Stage timings (ms) of the last call are stored in self.last_timings.
        """
        t0 = time.perf_counter()
        small, faces, scale = self._detect(img)
        t1 = time.perf_counter()
        out = []
        for f in faces:
            aligned = self.recognizer.alignCrop(small, f)
            out.append((f, scale, _l2norm(self.recognizer.feature(aligned)), aligned))
        t2 = time.perf_counter()
        self.last_timings = {"detect_ms": (t1 - t0) * 1e3, "embed_ms": (t2 - t1) * 1e3,
                             "match_ms": 0.0, "faces": len(out),
                             "detector": getattr(self, "last_detector", "yunet")}
        return out

    def template(self, crop: np.ndarray) -> np.ndarray:
        """Enrollment template from one aligned 112x112 face: the mean embedding of the crop and
        its mirror image (covers the mirrored pose). Measured on webcam-like frames: genuine
        matches above threshold 11/14 vs 10/14 with the plain embedding, impostor max unchanged.
        Lighting variants (gamma / CLAHE) were tried too and lowered genuine scores, so not used."""
        variants = [crop, cv2.flip(crop, 1)]
        feats = [_l2norm(self.recognizer.feature(np.ascontiguousarray(v))) for v in variants]
        return _l2norm(np.mean(feats, axis=0))

    # ---- high level ------------------------------------------------------
    def enroll(self, name: str, img: np.ndarray, augment: bool = True) -> bool:
        """Enroll the largest face in img under name (one template per photo; with augment,
        the flip-averaged template()). Returns False if no face."""
        best = None
        for f, _scale, feat, crop in self.embed_faces(img):
            area = f[2] * f[3]
            if best is None or area > best[0]:
                best = (area, feat, crop)
        self.last_enrolled_crop = None if best is None else best[2]
        if best is None:
            return False
        self.db.add(name, self.template(best[2]) if augment else best[1])
        return True

    def recognize(self, img: np.ndarray) -> list[FaceResult]:
        embedded = self.embed_faces(img)
        t0 = time.perf_counter()
        results = self._match_all([(f, s, c) for f, s, _, c in embedded], [e[2] for e in embedded])
        self.last_timings["match_ms"] = (time.perf_counter() - t0) * 1e3
        return results

    def _match_all(self, faces, feats) -> list[FaceResult]:
        """faces: [(row, scale, crop)], feats: their embeddings. One matrix product for all."""
        if not faces:
            return []
        if self.db.names:
            people, sims = self.db.best_per_person(np.vstack(feats))
        results = []
        for i, (f, scale, crop) in enumerate(faces):
            x, y, w, h = (f[:4] / scale).round().astype(int).tolist()
            if self.db.names:
                order = np.argsort(-sims[i], kind="stable")[:3]
                cands = [(people[j], round(float(sims[i][j]), 4)) for j in order]
                person, sim = cands[0][0], float(sims[i][order[0]])
            else:
                cands, person, sim = [], None, 0.0
            name = person if person is not None and sim >= self.match_threshold else UNKNOWN
            results.append(FaceResult((x, y, w, h), float(f[14]), name, round(sim, 4), cands, crop))
        return results

    # ---- live: detect every frame, embed only the faces that need it -------
    def detect(self, img: np.ndarray):
        """Detection only. Returns (small, faces, scale, boxes in input pixels)."""
        t0 = time.perf_counter()
        small, faces, scale = self._detect(img)
        self.last_timings = {"detect_ms": (time.perf_counter() - t0) * 1e3, "embed_ms": 0.0, "match_ms": 0.0,
                             "faces": len(faces), "detector": getattr(self, "last_detector", "yunet")}
        boxes = [tuple((f[:4] / scale).round().astype(int).tolist()) for f in faces]
        return small, faces, scale, boxes

    def describe(self, small: np.ndarray, faces, scale: float, which) -> dict[int, FaceResult]:
        """Embed + match only faces[i] for i in which. Returns {i: FaceResult}."""
        t0 = time.perf_counter()
        sel = list(which)
        crops = [self.recognizer.alignCrop(small, faces[i]) for i in sel]
        feats = [_l2norm(self.recognizer.feature(c)) for c in crops]
        t1 = time.perf_counter()
        res = self._match_all([(faces[i], scale, c) for i, c in zip(sel, crops)], feats)
        self.last_timings["embed_ms"] += (t1 - t0) * 1e3
        self.last_timings["match_ms"] += (time.perf_counter() - t1) * 1e3
        return dict(zip(sel, res))


def _dashed_rect(img, p1, p2, color, thick, dash=12):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / length), int(a[1] + (b[1] - a[1]) * s / length))
            pb = (int(a[0] + (b[0] - a[0]) * e / length), int(a[1] + (b[1] - a[1]) * e / length))
            cv2.line(img, pa, pb, color, thick)


def annotate(img: np.ndarray, results: list[FaceResult]) -> np.ndarray:
    """Overlay: recognized = solid violet box + violet label; Unknown = dashed coral box +
    coral label. Solid vs dashed keeps the two distinguishable without colour."""
    out = img.copy()
    thick = max(2, round(max(img.shape[:2]) / 500))
    white, black = (255, 255, 255), (0, 0, 0)
    violet, coral = (255, 74, 109), (46, 87, 228)        # BGR of #6D4AFF / #E4572E
    for r in results:
        x, y, w, h = r.box
        known = r.name != UNKNOWN
        if known:
            cv2.rectangle(out, (x, y), (x + w, y + h), black, thick + 2)
            cv2.rectangle(out, (x, y), (x + w, y + h), violet, thick)
        else:
            _dashed_rect(out, (x, y), (x + w, y + h), black, thick + 2)
            _dashed_rect(out, (x, y), (x + w, y + h), coral, thick)
        label = f"{r.name} {r.similarity:.2f}"
        fs = 0.5 * thick
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        lx = max(0, min(x, out.shape[1] - tw - 6))      # keep label inside the image
        ly = max(th + 8, y)
        bg, fg = (violet, white) if known else (coral, white)
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 6, ly), bg, -1)
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 6, ly), fg, 1)
        cv2.putText(out, label, (lx + 3, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, fg, thick)
    return out


class SafeCsvLog:
    """Shared, thread-safe CSV log for the web app that can never break the UI.

    Tries the given path (creating its folder), then the system temp folder; if neither is
    writable it keeps logging in memory only (the app's session table still has every row).
    Each write opens, appends and closes the file under a lock, so one instance can be shared
    by all sessions (st.cache_resource) without a long-lived file handle."""

    def __init__(self, path: str | os.PathLike, fallback_dir: str | os.PathLike | None = None):
        import tempfile
        import threading
        self._lock = threading.Lock()
        self.memory: list[dict] = []
        self.path: Path | None = None
        self.error: str | None = None
        for cand in (Path(path), Path(fallback_dir or tempfile.gettempdir()) / "face_demo_logs" / Path(path).name):
            try:
                cand.parent.mkdir(parents=True, exist_ok=True)
                with open(cand, "a", newline="", encoding="utf-8") as fh:
                    if fh.tell() == 0:
                        csv.DictWriter(fh, fieldnames=CSV_FIELDS).writeheader()
                self.path = cand
                break
            except OSError as e:
                self.error = f"{cand}: {e}"

    @property
    def where(self) -> str:
        return str(self.path) if self.path else "memory only (no writable folder)"

    def log(self, source: str, results: list[FaceResult], frame: int = 0, timestamp: str | None = None) -> None:
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        rows = [dict(timestamp=ts, source=source, frame=frame, face_idx=i, name=r.name, similarity=r.similarity,
                     det_score=round(r.det_score, 4), x=r.box[0], y=r.box[1], w=r.box[2], h=r.box[3])
                for i, r in enumerate(results)]
        with self._lock:
            if self.path is not None:
                try:
                    with open(self.path, "a", newline="", encoding="utf-8") as fh:
                        csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerows(rows)
                    return
                except OSError as e:                     # disk vanished / read-only: keep going in memory
                    self.error, self.path = f"{self.path}: {e}", None
            self.memory.extend(rows)
            del self.memory[:-5000]


class CsvLogger:
    """Append-only CSV log of every recognized/unknown face."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)     # logs/ is gitignored: absent on a fresh deploy
        new = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=CSV_FIELDS)
        if new:
            self._w.writeheader()

    def log(self, source: str, results: list[FaceResult], frame: int = 0,
            timestamp: str | None = None) -> None:
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        for i, r in enumerate(results):
            x, y, w, h = r.box
            self._w.writerow(dict(timestamp=ts, source=source, frame=frame, face_idx=i,
                                  name=r.name, similarity=r.similarity,
                                  det_score=round(r.det_score, 4), x=x, y=y, w=w, h=h))
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
