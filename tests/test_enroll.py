"""Enroll path: uploaded photos (good, face-less, unreadable, very large) and the Enroll form.

Run:  venv\\Scripts\\python.exe -m pytest tests  (or)  venv\\Scripts\\python.exe tests\\test_enroll.py
"""
import os
import sys
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from face_engine import UPLOAD_MAX_SIDE, CsvLogger, FaceDB, FaceEngine, load_image_bytes  # noqa: E402
from face_live import MAX_ENROLL_PHOTOS, enroll_photos  # noqa: E402

TRAIN = ROOT / "sample_data" / "train"


def _jpg(img, q=92) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def _big_photo(path=TRAIN / "obama" / "obama2.jpg") -> bytes:
    """A 6000x4500 'phone photo' (several MB) of a sample face."""
    img = cv2.imread(str(path))
    return _jpg(cv2.resize(img, (6000, 4500), interpolation=cv2.INTER_CUBIC), 97)


def test_large_photo_is_scaled_on_arrival():
    data = _big_photo()
    assert len(data) > 1_500_000, len(data)
    tracemalloc.start()
    t0 = time.perf_counter()
    img = load_image_bytes(data)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert img is not None and max(img.shape[:2]) <= UPLOAD_MAX_SIDE, img.shape
    print(f"  {len(data) / 1e6:.1f} MB photo -> {img.shape[1]}x{img.shape[0]} in {dt * 1e3:.0f} ms, "
          f"peak numpy memory {peak / 1e6:.1f} MB (a full decode would be {6000 * 4500 * 3 / 1e6:.0f} MB)")
    assert peak < 40e6, peak


def test_enroll_photos_reports_each_photo():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    good = [(p.name, p.read_bytes()) for p in sorted((TRAIN / "biden").iterdir())]
    blank = ("blank_wall.jpg", _jpg(np.full((600, 800, 3), 210, np.uint8)))
    broken = ("notes.jpg", b"this is not an image")
    photos = [good[0], blank, broken, ("phone_photo.jpg", _big_photo(sorted((TRAIN / "biden").iterdir())[1])), good[1]]
    seen = []
    rows = enroll_photos(eng, "biden", photos, on_progress=lambda i, n, r: seen.append((i, n)))
    for r in rows:
        print(f"  photo {r['photo']} {r['file']}: ok={r['ok']} faces={r['faces']} - {r['message']}")
    assert [r["ok"] for r in rows] == [True, False, False, True, True]
    assert rows[1]["message"].startswith("No face found in photo 2")
    assert "could not be read" in rows[2]["message"]
    assert seen == [(i, 5) for i in range(1, 6)]
    assert eng.db.people() == {"biden": 3}
    # the enrolled person is recognised afterwards, a stranger is not
    test = cv2.imread(str(ROOT / "sample_data" / "test" / "obama_and_biden.jpg"))
    names = sorted(r.name for r in eng.recognize(test))
    assert names.count("biden") == 1 and "obama" not in names, names


def test_enroll_photo_limit():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    one = (TRAIN / "biden").iterdir().__next__().read_bytes()
    rows = enroll_photos(eng, "x", [(f"p{i}.jpg", one) for i in range(MAX_ENROLL_PHOTOS + 2)])
    assert sum(r["ok"] for r in rows) == MAX_ENROLL_PHOTOS
    assert rows[-1]["message"].startswith("Skipped")


def test_csv_logger_creates_missing_folder(tmp_path=None):
    import tempfile
    d = Path(tmp_path or tempfile.mkdtemp()) / "logs" / "nested"
    CsvLogger(d / "faces_log.csv").close()                      # the hosted app crashed here before
    assert (d / "faces_log.csv").exists()


def test_log_never_breaks_recognition():
    """Missing folder -> created; unwritable path -> temp folder; nothing writable -> memory."""
    import tempfile
    from face_engine import SafeCsvLog
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    res = eng.recognize(cv2.imread(str(ROOT / "sample_data" / "test" / "obama_and_biden.jpg")))
    base = Path(tempfile.mkdtemp())
    log = SafeCsvLog(base / "fresh" / "logs" / "faces_log.csv")          # like a fresh Render deploy
    log.log("t", res)
    assert log.path == base / "fresh" / "logs" / "faces_log.csv" and len(log.path.read_text().splitlines()) == 4
    blocker = base / "a_file"
    blocker.write_text("x")                                               # a file where a folder should be
    log = SafeCsvLog(blocker / "logs" / "faces_log.csv", fallback_dir=base / "tmp")
    log.log("t", res)
    assert log.path == base / "tmp" / "face_demo_logs" / "faces_log.csv", log.path
    log = SafeCsvLog(blocker / "logs" / "faces_log.csv", fallback_dir=blocker / "tmp")
    log.log("t", res)
    assert log.path is None and len(log.memory) == 3 and log.error, log.error
    print("  fallbacks:", log.where)


def test_enroll_form_explains_instead_of_disabling():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    submit = next(b for b in at.button if b.label == "Enroll")
    assert not submit.disabled                                  # never a dead, greyed-out button
    submit.click().run()
    assert [e.value for e in at.error] == ["Type a name first."], [e.value for e in at.error]
    at.text_input[0].set_value("Tester")
    next(b for b in at.button if b.label == "Enroll").click().run()
    errs = [e.value for e in at.error]
    assert errs and errs[0].startswith("Add at least one photo"), errs
    assert not at.exception, at.exception


if __name__ == "__main__":
    for t in (test_large_photo_is_scaled_on_arrival, test_enroll_photos_reports_each_photo, test_enroll_photo_limit,
              test_csv_logger_creates_missing_folder, test_log_never_breaks_recognition, test_enroll_form_explains_instead_of_disabling):
        t()
        print("PASS", t.__name__)
