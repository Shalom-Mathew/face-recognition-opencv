"""Live face recognition on a stream of frames (camera, browser camera, replayed video).

LiveRecognizer wraps FaceEngine (YuNet detector + SFace embeddings) and adds what a live
feed needs on top of single-photo recognition:

* tracking: faces are linked across frames by box overlap (IoU), so each person on screen
  keeps one track id;
* temporal voting: a track only shows a name when most of its last `window` frames matched
  that person above the threshold; otherwise it shows Unknown. One lucky frame of a
  stranger cannot flash a name, and one blurry frame of a known person does not drop it;
* sightings: one row per track (first seen, last seen, frames, best similarity) instead of
  a CSV row per frame;
* feedback: a status strip on every frame (which detector step found the face, fps) and a
  "No face detected" hint when nothing is found. While no face is found, the slow rescue
  steps (2x upscale, Haar) run on every 3rd frame only, so the feed stays fluid.

Also: private_db_path() / calibrate() for the "enroll me from my own photos" flow.
"""
from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from face_engine import UNKNOWN, FaceDB, FaceEngine, FaceResult, annotate

HERE = Path(__file__).resolve().parent
PRIVATE_DIR = HERE / "private_faces"          # gitignored: your own photos, embeddings, calibration
PRIVATE_DB = PRIVATE_DIR / "private_db.npz"
CALIBRATION = PRIVATE_DIR / "calibration.json"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _thumb(gray: np.ndarray, box) -> np.ndarray:
    """Tiny normalised patch of a face box: a cheap 'is this still the same face?' check."""
    x, y, w, h = box
    H, W = gray.shape[:2]
    patch = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    if patch.size == 0:
        return np.zeros(256, np.float32)
    v = cv2.resize(patch, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix, iy = max(0, min(ax + aw, bx + bw) - max(ax, bx)), max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1)


@dataclass
class Track:
    tid: int
    box: tuple
    votes: deque                      # (name above threshold or Unknown, similarity) per frame
    first_seen: datetime
    last_seen: datetime
    frames: int = 0
    best: dict = field(default_factory=dict)     # name -> best similarity seen
    missed: int = 0
    label: str = UNKNOWN
    sim: float = 0.0
    since_embed: int = 0              # frames since this face was last embedded
    last: FaceResult | None = None    # last recognition result (crop, candidates) between embeddings
    thumb: np.ndarray | None = None   # 16x16 normalised gray patch at the last embedding


class LiveRecognizer:
    def __init__(self, engine: FaceEngine, window: int = 5, iou: float = 0.3, max_missed: int = 8,
                 aliases: dict | None = None, recog_every: int = 3, jump_iou: float = 0.5):
        """recog_every: embed + match a tracked face only every N frames (new faces and faces
        that jump, IoU < jump_iou with their previous box, are always embedded); detection
        still runs on every frame, so boxes follow the face smoothly. 1 = every frame."""
        self.engine, self.window, self.iou, self.max_missed = engine, window, iou, max_missed
        self.recog_every, self.jump_iou = max(1, recog_every), jump_iou
        self.embedded = 0                     # faces embedded (SFace runs) so far
        self.aliases = dict(aliases or {})    # enrolled name -> label shown on the live screen
        self.tracks: list[Track] = []
        self.done: list[Track] = []
        self._next = 1
        self.frames = 0
        self.timings: list[dict] = []
        self.empty_streak = 0
        self._fps = deque(maxlen=15)

    def _vote(self, t: Track) -> tuple[str, float]:
        """Name shown for a track: majority of the window, and only if it has >= half the votes."""
        known = [(n, s) for n, s in t.votes if n != UNKNOWN]
        if known:
            name, count = Counter(n for n, _ in known).most_common(1)[0]
            if count * 2 >= len(t.votes):
                return name, float(np.mean([s for n, s in known if n == name]))
        return UNKNOWN, float(np.mean([s for _, s in t.votes]))

    def process(self, frame: np.ndarray, now: datetime | None = None):
        """Recognise faces in one frame. Returns (annotated_bgr, smoothed results, timings)."""
        now = now or datetime.now()
        t0 = time.perf_counter()
        self.engine.heavy_rescue = self.empty_streak % 3 == 0
        small, faces, scale, boxes = self.engine.detect(frame)
        self.empty_streak = 0 if boxes else self.empty_streak + 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        thumbs = [_thumb(gray, b) for b in boxes]
        free = list(self.tracks)
        assigned: list[tuple[int, Track, bool]] = []          # (face index, track, needs embedding)
        for i in sorted(range(len(boxes)), key=lambda i: -boxes[i][2] * boxes[i][3]):
            b = boxes[i]
            best = max(free, key=lambda t: _iou(t.box, b), default=None)
            if best is not None and _iou(best.box, b) >= self.iou:
                t = best
                free.remove(t)
                need = (t.last is None or t.since_embed + 1 >= self.recog_every
                        or _iou(t.box, b) < self.jump_iou                 # jumped
                        or float(thumbs[i] @ t.thumb) < 0.8)              # looks different: re-check
            else:
                t = Track(self._next, b, deque(maxlen=self.window), now, now)
                self._next += 1
                self.tracks.append(t)
                need = True
            assigned.append((i, t, need))
        fresh = self.engine.describe(small, faces, scale, [i for i, _, need in assigned if need])
        self.embedded += len(fresh)
        tim = dict(self.engine.last_timings)
        shown: list[FaceResult] = []
        for i, t, need in assigned:
            t.box, t.last_seen, t.missed = boxes[i], now, 0
            t.frames += 1
            if need:
                r = fresh[i]
                t.last, t.since_embed, t.thumb = r, 0, thumbs[i]
                t.votes.append((r.name, r.similarity))
                person = r.candidates[0][0] if r.candidates else None
                if person is not None:
                    t.best[person] = max(t.best.get(person, -1.0), r.similarity)
                t.label, t.sim = self._vote(t)
            else:
                t.since_embed += 1
            r = t.last
            shown.append(FaceResult(boxes[i], float(faces[i][14]), self._alias(t.label), round(t.sim, 4),
                                    [(self._alias(n), c) for n, c in (r.candidates or [])], r.crop))
        for t in free:                                    # faces not seen in this frame
            t.missed += 1
        for t in [t for t in self.tracks if t.missed > self.max_missed]:
            self.tracks.remove(t)
            self.done.append(t)
        self.frames += 1
        tim["total_ms"] = (time.perf_counter() - t0) * 1e3
        self.timings.append(tim)
        self._fps.append(time.perf_counter())
        fps = (len(self._fps) - 1) / (self._fps[-1] - self._fps[0]) if len(self._fps) > 1 and self._fps[-1] > self._fps[0] else 0.0
        tim["fps"] = round(fps, 1)
        return status_overlay(annotate(frame, shown), len(shown), tim.get("detector", "yunet"), fps), shown, tim

    def _alias(self, name: str) -> str:
        return self.aliases.get(name, name)

    def sightings(self) -> list[dict]:
        """One row per tracked face: who, when, for how long, how confident."""
        rows = []
        for t in self.done + self.tracks:
            name = self._alias(t.label)
            rows.append({"track": t.tid, "name": name, "first_seen": t.first_seen.strftime("%H:%M:%S"),
                         "last_seen": t.last_seen.strftime("%H:%M:%S"), "frames": t.frames,
                         "best_similarity": round(max(t.best.values()), 3) if t.best else None,
                         "closest_enrolled": self._alias(max(t.best, key=t.best.get)) if t.best else None})
        return rows


NO_FACE_HINT = "No face detected - move closer / add light in front of you"


def status_overlay(img: np.ndarray, faces: int, detector: str, fps: float) -> np.ndarray:
    """Bottom strip: face count, detector step, fps; plus a hint banner when no face is found."""
    h, w = img.shape[:2]
    fs = max(0.4, w / 1400)
    th = int(28 * fs / 0.45)
    cv2.rectangle(img, (0, h - th), (w, h), (24, 24, 24), -1)
    text = f"faces: {faces}   detector: {detector if faces else '-'}   {fps:4.1f} fps"
    cv2.putText(img, text, (8, h - th // 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    if not faces:
        (tw, tt), _ = cv2.getTextSize(NO_FACE_HINT, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        x = max(4, (w - tw) // 2)
        cv2.rectangle(img, (x - 6, 8), (x + tw + 6, 16 + tt + 6), (46, 87, 228), -1)
        cv2.putText(img, NO_FACE_HINT, (x, 14 + tt), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ------------------------------------------------------ private enrollment ----
def sample_aliases(train_dir: Path) -> dict[str, str]:
    """Live-screen labels for the sample people: sample_data/train/<name> -> person_1..person_N
    (sorted by folder name). Only the live camera view uses them; the photo demo keeps the names."""
    names = sorted(d.name for d in Path(train_dir).iterdir() if d.is_dir()) if Path(train_dir).is_dir() else []
    return {n: f"person_{i}" for i, n in enumerate(names, 1)}


def display_name(person_dir: Path) -> str:
    """Name shown on screen for private_faces/<folder>: the first line of name.txt in that
    folder if present (e.g. folder "owner" + name.txt with your name), else the folder name."""
    f = Path(person_dir) / "name.txt"
    try:
        name = f.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        return name or Path(person_dir).name
    except (OSError, IndexError):
        return Path(person_dir).name


def enroll_folder(engine: FaceEngine, folder: Path = PRIVATE_DIR) -> dict[str, tuple[int, int]]:
    """Enroll private_faces/<folder>/*.jpg under display_name(). Returns {name: (enrolled, photos)}."""
    out = {}
    for person in sorted(d for d in Path(folder).iterdir() if d.is_dir()):
        photos = sorted(p for p in person.iterdir() if p.suffix.lower() in IMG_EXT)
        name = display_name(person)
        engine.db.remove(name)
        ok = sum(engine.enroll(name, cv2.imread(str(p))) for p in photos)
        out[name] = (ok, len(photos))
    return out


MAX_ENROLL_PHOTOS = 10


def enroll_photos(engine: FaceEngine, name: str, photos, on_progress=None) -> list[dict]:
    """Enroll uploaded photos one at a time. photos: [(file_name, bytes)].
    Returns one row per photo: {"photo", "file", "ok", "faces", "message"}; never raises for a
    bad photo, so one unreadable or face-less file cannot leave the enrollment half-done."""
    from face_engine import load_image_bytes
    rows = []
    for i, (fname, data) in enumerate(photos, 1):
        row = {"photo": i, "file": fname, "ok": False, "faces": 0, "message": ""}
        try:
            if i > MAX_ENROLL_PHOTOS:
                row["message"] = f"Skipped: at most {MAX_ENROLL_PHOTOS} photos per enrollment"
            else:
                img = load_image_bytes(data)
                if img is None:
                    row["message"] = f"Photo {i} could not be read (not a JPG/PNG/WEBP image?)"
                else:
                    row["faces"] = len(engine.embed_faces(img))
                    if row["faces"] == 0:
                        row["message"] = (f"No face found in photo {i}. Use a photo where your face is "
                                          "large, front-facing and well lit")
                    else:
                        row["ok"] = engine.enroll(name, img)
                        row["message"] = "Enrolled" + (" (largest of %d faces used)" % row["faces"]
                                                       if row["faces"] > 1 else "")
        except Exception as e:                                  # keep going with the next photo
            row["message"] = f"Photo {i} failed: {type(e).__name__}: {e}"
        rows.append(row)
        if on_progress:
            on_progress(i, len(photos), row)
    return rows


def load_private_db() -> FaceDB | None:
    return FaceDB(PRIVATE_DB) if PRIVATE_DB.exists() else None


def save_private(db: FaceDB, names: list[str]) -> None:
    """Store only these people's embeddings (never photos) in the private database."""
    PRIVATE_DIR.mkdir(exist_ok=True)
    priv = FaceDB(PRIVATE_DB)
    for n in names:
        priv.remove(n)
        for m, f in zip(db.names, db.feats):
            if m == n:
                priv.add(n, f)
    priv.save()


def calibrate(engine: FaceEngine, person: str, impostor_images: list[np.ndarray], floor: float = 0.363) -> dict:
    """Pick a match threshold for `person` from data.

    genuine  = leave-one-out similarities between that person's own enrolled embeddings
    impostor = similarity of every face in impostor_images to that person's embeddings
    The threshold is placed between the highest impostor score and the lowest genuine score
    (never below the SFace default), so strangers stay Unknown.
    """
    db = engine.db
    own = db.feats[[i for i, n in enumerate(db.names) if n == person]]
    if len(own) == 0:
        raise ValueError(f"{person!r} is not enrolled")
    sims = own @ own.T
    genuine = [float(sims[i][np.arange(len(own)) != i].max()) for i in range(len(own))] if len(own) > 1 else []
    impostor = []
    for img in impostor_images:
        for _f, _s, feat, _c in engine.embed_faces(img):
            impostor.append(float((own @ feat).max()))
    hi_imp = max(impostor) if impostor else 0.0
    lo_gen = min(genuine) if genuine else 1.0
    thr = max(floor, round((hi_imp + lo_gen) / 2, 3) if lo_gen > hi_imp else round(hi_imp + 0.02, 3))
    return {"person": person, "threshold": thr, "genuine_min": round(lo_gen, 3),
            "genuine_mean": round(float(np.mean(genuine)), 3) if genuine else None,
            "impostor_max": round(hi_imp, 3), "impostor_mean": round(float(np.mean(impostor)), 3) if impostor else None,
            "impostor_faces": len(impostor), "own_photos": int(len(own)),
            "separable": bool(lo_gen > hi_imp), "when": datetime.now().isoformat(timespec="seconds")}


def save_calibration(result: dict, path: Path = CALIBRATION) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def load_calibration() -> dict | None:
    try:
        return json.loads(CALIBRATION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ cameras ----
def open_camera(index: int):
    """cv2.VideoCapture with the DirectShow fallback that some Windows webcams need."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened() and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    return cap


def list_cameras(max_index: int = 4) -> list[dict]:
    """Camera indices that deliver a frame: [{"index", "width", "height"}]. Empty on a server."""
    found = []
    for i in range(max_index):
        cap = open_camera(i)
        try:
            if not cap.isOpened():
                continue
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append({"index": i, "width": int(frame.shape[1]), "height": int(frame.shape[0])})
                    break
        finally:
            cap.release()
    return found


def camera_frames(source, warmup: int = 5, max_failures: int = 30, realtime: bool = False):
    """Yield BGR frames from a camera index or a video file. Webcams: skip warm-up frames,
    retry dropped reads, reopen once. Files: optionally paced at their own frame rate.
    The capture is released when the generator is closed (also on an exception)."""
    is_cam = isinstance(source, int)
    cap = open_camera(source) if is_cam else cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise IOError(f"cannot open {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps = fps if 1 < fps < 240 else 25.0
    fails, reopened, n, t0 = 0, False, 0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if not is_cam:
                    return
                fails += 1
                if fails <= max_failures:
                    time.sleep(0.01)
                    continue
                if reopened:
                    return
                cap.release()
                cap, reopened, fails = open_camera(source), True, 0
                continue
            fails = 0
            n += 1
            if is_cam and n <= warmup:
                continue
            if realtime and not is_cam:
                lag = n / fps - (time.perf_counter() - t0)
                if lag > 0:
                    time.sleep(lag)
            yield frame
    finally:
        cap.release()
