"""Detector fallback chain, enrollment templates and the Unknown threshold.

Run:  venv\\Scripts\\python.exe -m pytest tests  (or)  venv\\Scripts\\python.exe tests\\test_detection_robust.py

The "webcam-like" frames are the sample photos made harder the way a laptop camera makes
them hard: a bright window behind the person (auto-exposure darkens the face), a small
face far from the camera, a strongly tilted head, sensor noise + heavy JPEG.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import UNKNOWN, FaceDB, FaceEngine  # noqa: E402
from face_live import PRIVATE_DIR, IMG_EXT, LiveRecognizer, NO_FACE_HINT  # noqa: E402

SAMPLES = sorted((ROOT / "sample_data").rglob("*.jpg"))
TRAIN = ROOT / "sample_data" / "train"


def _gamma(img, g):
    return cv2.LUT(img, (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8))


def _frame(img, frac):
    h, w = img.shape[:2]
    s = 640 * frac / w
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)[:480, :640]
    out = np.full((480, 640, 3), 200, np.uint8)
    y, x = (480 - small.shape[0]) // 2, (640 - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def hard_frames(img, rng):
    base = _frame(img, 0.9)
    backlit = (_gamma(base, 3.0) * 0.3).astype(np.uint8)
    glow = np.zeros_like(backlit)
    cv2.circle(glow, (520, 60), 300, (255, 255, 255), -1)
    noisy = np.clip(base * 0.35 + 70 + rng.normal(0, 22, base.shape), 0, 255).astype(np.uint8)
    yield "backlit", cv2.add(backlit, cv2.GaussianBlur(glow, (0, 0), 40))
    yield "noisy", cv2.imdecode(cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], 1)
    yield "tiny", _frame(img, 0.10)
    yield "tilt50", cv2.warpAffine(base, cv2.getRotationMatrix2D((320, 240), 50, 1.0), (640, 480),
                                   borderValue=(200, 200, 200))


def _detect_rates():
    plain = FaceEngine(db=FaceDB(Path("__none__.npz")), robust=False)
    robust = FaceEngine(db=FaceDB(Path("__none__.npz")))
    rng = np.random.default_rng(0)
    rates, steps = {}, set()
    for p in SAMPLES:
        for cond, f in hard_frames(cv2.imread(str(p)), rng):
            r = rates.setdefault(cond, [0, 0, 0])
            r[0] += bool(plain.embed_faces(f))
            r[1] += bool(robust.embed_faces(f))
            r[2] += 1
            steps.add(robust.last_timings["detector"])
    return rates, steps


def test_every_enrolled_photo_has_a_face():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    photos = [p for p in TRAIN.rglob("*") if p.suffix.lower() in IMG_EXT]
    assert photos
    for p in photos:
        assert len(eng.embed_faces(cv2.imread(str(p)))) >= 1, p.name


def test_fallback_chain_finds_more_faces_on_hard_frames():
    rates, steps = _detect_rates()
    for cond, (plain, robust, n) in rates.items():
        print(f"  {cond:8s} plain {plain}/{n}  robust {robust}/{n}")
        assert robust >= plain, cond
    assert rates["backlit"][1] >= rates["backlit"][0] + 4          # measured: 3/13 -> 9/13
    assert sum(r[1] for r in rates.values()) >= 0.9 * sum(r[2] for r in rates.values())
    assert steps - {"yunet", "none"}, steps                         # fallback steps really fired


def test_no_false_faces_on_empty_frames():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(5)]
    for i in range(5):                                   # plain walls with a bright lamp / window
        f = np.full((480, 640, 3), 60 + 35 * i, np.uint8)
        glow = np.zeros_like(f)
        cv2.circle(glow, (100 + 100 * i, 80 + 60 * i), 200, (255, 255, 255), -1)
        frames.append(cv2.add(f, cv2.GaussianBlur(glow, (0, 0), 50)))
    for f in frames:
        assert eng.embed_faces(f) == [], eng.last_timings


def test_unknown_for_non_enrolled_and_threshold_boundary():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    for p in (TRAIN / "obama").iterdir():
        assert eng.enroll("obama", cv2.imread(str(p)))
    img = cv2.imread(str(ROOT / "sample_data" / "test" / "obama_and_biden.jpg"))
    res = eng.recognize(img)
    names = sorted(r.name for r in res)
    assert names.count("obama") == 1 and names.count(UNKNOWN) == len(res) - 1, names
    obama = next(r for r in res if r.name == "obama")
    eng.match_threshold = obama.similarity + 0.001                 # just above its score -> Unknown
    assert "obama" not in {r.name for r in eng.recognize(img)}
    eng.match_threshold = obama.similarity - 0.001
    assert "obama" in {r.name for r in eng.recognize(img)}


def test_augmented_template_not_worse_on_hard_frames():
    """One template per photo, averaged with its mirror image: on webcam-like frames of
    enrolled people it accepts at least as many genuine faces as the plain embedding, and
    strangers stay below the threshold."""
    tests = {"obama": "obama1.jpg", "alex_lacamoire": "alex_lacamoire1.jpg", "kit_harington": "johnsnow_test1.jpg"}
    counts = {}
    for augment in (False, True):
        eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
        for person in TRAIN.iterdir():
            for p in person.iterdir():
                assert eng.enroll(person.name, cv2.imread(str(p)), augment=augment)
        rng = np.random.default_rng(0)
        hits = total = 0
        for person, fn in tests.items():
            img = cv2.imread(str(ROOT / "sample_data" / "test" / fn))
            for _, f in list(hard_frames(img, rng)) + [("clean", img)]:
                res = eng.recognize(f)
                if res:
                    total += 1
                    hits += max(res, key=lambda r: r.box[2] * r.box[3]).name == person
                assert all(r.name in (person, UNKNOWN) for r in res), [r.name for r in res]
        counts[augment] = hits
        print(f"  augment={augment}: enrolled person named on {hits}/{total} frames")
    assert counts[True] >= counts[False]


def test_live_feedback_overlay_and_throttle():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    rec = LiveRecognizer(eng)
    blank = np.full((480, 640, 3), 128, np.uint8)
    heavy = []
    for _ in range(6):
        out, shown, tim = rec.process(blank.copy())
        heavy.append(eng.heavy_rescue)
        assert shown == [] and "fps" in tim
    assert heavy == [True, False, False, True, False, False], heavy   # slow steps every 3rd empty frame
    assert not np.array_equal(out, blank)                               # hint banner + status strip drawn
    assert NO_FACE_HINT.startswith("No face detected")
    face = cv2.imread(str(ROOT / "sample_data" / "test" / "obama1.jpg"))
    _, shown, tim = rec.process(face)
    assert shown and rec.empty_streak == 0 and tim["detector"] != "none"


def test_owner_enrollment_photos_if_present():
    """Runs only on the owner's computer, where private_faces/owner/ holds their photos."""
    folder = PRIVATE_DIR / "owner"
    photos = [p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT] if folder.is_dir() else []
    if not photos:
        print("  SKIP: no photos in private_faces/owner")
        return
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    found = [len(eng.embed_faces(cv2.imread(str(p)))) for p in photos]
    print(f"  owner photos: faces per photo {found}")
    assert sum(n >= 1 for n in found) >= max(1, int(0.8 * len(photos)))


if __name__ == "__main__":
    for t in (test_every_enrolled_photo_has_a_face, test_fallback_chain_finds_more_faces_on_hard_frames,
              test_no_false_faces_on_empty_frames, test_unknown_for_non_enrolled_and_threshold_boundary,
              test_augmented_template_not_worse_on_hard_frames, test_live_feedback_overlay_and_throttle,
              test_owner_enrollment_photos_if_present):
        t()
        print("PASS", t.__name__)
