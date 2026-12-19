"""Multi-face detection + recognition backend (pure OpenCV, no dlib).

Detection:   YuNet  (cv2.FaceDetectorYN, OpenCV Zoo face_detection_yunet_2023mar.onnx)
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

    def rank(self, feat: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """Best similarity per person, top-k, best first."""
        if not self.names:
            return []
        sims = self.feats @ _l2norm(feat).reshape(-1)
        best: dict[str, float] = {}
        for n, s in zip(self.names, sims):
            best[n] = max(best.get(n, -1.0), float(s))
        return sorted(((n, round(s, 4)) for n, s in best.items()), key=lambda t: -t[1])[:k]


def _l2norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


class FaceEngine:
    def __init__(self, db: FaceDB | None = None, models_dir: Path = MODELS_DIR,
                 det_threshold: float = 0.8, match_threshold: float = 0.363,
                 max_side: int = 1280):
        ensure_models(models_dir)
        self.detector = cv2.FaceDetectorYN.create(
            str(models_dir / DET_MODEL), "", (320, 320), det_threshold, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(models_dir / REC_MODEL), "")
        self.db = db if db is not None else FaceDB()
        self.match_threshold = match_threshold
        self.max_side = max_side
        self.last_timings: dict = {}

    def set_thresholds(self, det_threshold: float | None = None, match_threshold: float | None = None):
        if det_threshold is not None:
            self.detector.setScoreThreshold(det_threshold)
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
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        return small, (faces if faces is not None else np.zeros((0, 15), np.float32)), scale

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
                             "match_ms": 0.0, "faces": len(out)}
        return out

    # ---- high level ------------------------------------------------------
    def enroll(self, name: str, img: np.ndarray) -> bool:
        """Enroll the largest face in img under name. Returns False if no face."""
        best = None
        for f, _scale, feat, crop in self.embed_faces(img):
            area = f[2] * f[3]
            if best is None or area > best[0]:
                best = (area, feat, crop)
        self.last_enrolled_crop = None if best is None else best[2]
        if best is None:
            return False
        self.db.add(name, best[1])
        return True

    def recognize(self, img: np.ndarray) -> list[FaceResult]:
        results = []
        embedded = self.embed_faces(img)
        t0 = time.perf_counter()
        for f, scale, feat, crop in embedded:
            x, y, w, h = (f[:4] / scale).round().astype(int).tolist()
            person, sim = self.db.match(feat)
            name = person if person is not None and sim >= self.match_threshold else UNKNOWN
            results.append(FaceResult((x, y, w, h), float(f[14]), name, round(sim, 4),
                                      self.db.rank(feat), crop))
        self.last_timings["match_ms"] = (time.perf_counter() - t0) * 1e3
        return results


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
    """Monochrome overlay that reads on any photo: every box is white over a black halo.
    Recognized = solid box, white label with black text; Unknown = dashed box, black label
    with white text and a "?" marker. Shape and label carry the meaning, not colour."""
    out = img.copy()
    thick = max(2, round(max(img.shape[:2]) / 500))
    white, black = (255, 255, 255), (0, 0, 0)
    for r in results:
        x, y, w, h = r.box
        known = r.name != UNKNOWN
        if known:
            cv2.rectangle(out, (x, y), (x + w, y + h), black, thick + 2)
            cv2.rectangle(out, (x, y), (x + w, y + h), white, thick)
        else:
            _dashed_rect(out, (x, y), (x + w, y + h), black, thick + 2)
            _dashed_rect(out, (x, y), (x + w, y + h), white, thick)
        label = f"{r.name} {r.similarity:.2f}" if known else f"? {r.name} {r.similarity:.2f}"
        fs = 0.5 * thick
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        lx = max(0, min(x, out.shape[1] - tw - 6))      # keep label inside the image
        ly = max(th + 8, y)
        bg, fg = (white, black) if known else (black, white)
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 6, ly), bg, -1)
        cv2.rectangle(out, (lx, ly - th - 8), (lx + tw + 6, ly), fg, 1)
        cv2.putText(out, label, (lx + 3, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, fg, thick)
    return out


class CsvLogger:
    """Append-only CSV log of every recognized/unknown face."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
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
