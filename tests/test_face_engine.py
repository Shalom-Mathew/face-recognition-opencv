"""End-to-end checks for face_engine on the bundled sample_data.

Run:  venv\\Scripts\\python.exe -m pytest tests  (or)  venv\\Scripts\\python.exe tests\\test_face_engine.py
"""
import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import UNKNOWN, CsvLogger, FaceDB, FaceEngine  # noqa: E402
import face_cli  # noqa: E402

TRAIN = ROOT / "sample_data" / "train"
TEST = ROOT / "sample_data" / "test"
# expected multiset of enrolled names per test image (extra faces must be Unknown)
EXPECTED = {
    "alex_lacamoire1.jpg": {"alex_lacamoire"},
    "johnsnow_test1.jpg": {"kit_harington"},
    "kit_with_rose.jpg": {"kit_harington", "rose_leslie"},
    "obama1.jpg": {"obama"},
    "obama_and_biden.jpg": {"obama", "biden"},
    "two_people.jpg": {"obama", "biden"},
}


def _engine(tmp, skip=()):
    eng = FaceEngine(db=FaceDB(Path(tmp) / "db.npz"))
    for person in TRAIN.iterdir():
        if person.name in skip:
            continue
        for img in person.iterdir():
            assert eng.enroll(person.name, cv2.imread(str(img))), img
    return eng


def test_closed_set_recognition():
    with tempfile.TemporaryDirectory() as tmp:
        eng = _engine(tmp)
        for fname, want in EXPECTED.items():
            got = [r.name for r in eng.recognize(cv2.imread(str(TEST / fname)))]
            named = {n for n in got if n != UNKNOWN}
            assert named == want, (fname, got)
            assert len([n for n in got if n != UNKNOWN]) == len(want), (fname, got)  # no duplicates


def test_unenrolled_person_is_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        eng = _engine(tmp, skip={"rose_leslie"})
        got = sorted(r.name for r in eng.recognize(cv2.imread(str(TEST / "kit_with_rose.jpg"))))
        assert got == sorted(["kit_harington", UNKNOWN]), got


def test_db_roundtrip_and_no_face():
    with tempfile.TemporaryDirectory() as tmp:
        eng = _engine(tmp)
        eng.db.save()
        db2 = FaceDB(Path(tmp) / "db.npz")
        assert db2.people() == eng.db.people() and np.allclose(db2.feats, eng.db.feats)
        blank = np.full((480, 640, 3), 127, np.uint8)
        assert eng.recognize(blank) == [] and eng.enroll("nobody", blank) is False


def test_cli_images_and_video_csv():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = str(tmp / "db.npz")
        assert face_cli.main(["--db", db, "enroll-dir", str(TRAIN)]) == 0
        # build a short video: 10 frames of two_people.jpg, 10 blank frames
        img = cv2.resize(cv2.imread(str(TEST / "two_people.jpg")), (960, 540))
        vid = tmp / "clip.avi"
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 540))
        for i in range(20):
            w.write(img if i < 10 else np.zeros_like(img))
        w.release()
        log = tmp / "log.csv"
        face_cli.main(["--db", db, "recognize", str(TEST), str(vid), "--log", str(log),
                       "--out", str(tmp / "out"), "--every", "5"])
        rows = list(csv.DictReader(open(log, encoding="utf-8")))
        img_rows = [r for r in rows if not r["source"].endswith(".avi")]
        vid_rows = [r for r in rows if r["source"].endswith(".avi")]
        assert len(img_rows) == 10
        # frames 0 and 5 contain two faces, frames 10 and 15 are blank
        assert sorted((r["frame"], r["name"]) for r in vid_rows) == [
            ("0", "biden"), ("0", "obama"), ("5", "biden"), ("5", "obama")]
        assert (tmp / "out" / "clip_annotated.mp4").stat().st_size > 0
        assert len(list((tmp / "out").glob("*_annotated.jpg"))) == 6


def test_unusual_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        eng = _engine(tmp)
        img = cv2.imread(str(TEST / "two_people.jpg"))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        assert sorted(r.name for r in eng.recognize(bgra)) == ["biden", "obama"]
        assert len(eng.recognize(gray)) == 2           # grayscale still detects both faces
        try:
            eng.recognize(None)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
