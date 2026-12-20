"""Tests for live recognition (face_live.py), the enroll-me flow and the Live camera view.

Run:  venv\\Scripts\\python.exe tests\\test_face_live.py
"""
import shutil
import sys
import tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from browser_camera import encode_frame  # noqa: E402
from face_engine import UNKNOWN, FaceDB, FaceEngine  # noqa: E402
from face_live import LiveRecognizer, Track, list_cameras  # noqa: E402

TRAIN, TEST = ROOT / "sample_data" / "train", ROOT / "sample_data" / "test"
TMPDB = Path(tempfile.gettempdir()) / "face_live_test_never_saved.npz"


def engine_with(people):
    eng = FaceEngine(db=FaceDB(TMPDB))
    for person in people:
        for p in sorted((TRAIN / person).iterdir()):
            eng.enroll(person, cv2.imread(str(p)))
    return eng


def test_live_tracks_and_names():
    eng = engine_with([d.name for d in TRAIN.iterdir()])
    rec = LiveRecognizer(eng, window=5)
    img = cv2.imread(str(TEST / "obama_and_biden.jpg"))
    for i in range(6):                          # same scene, slightly shifted: three stable tracks
        frame = np.roll(img, 4 * i, axis=1)
        _, shown, tim = rec.process(frame)
    # the photo has a third, unenrolled person in the background: Unknown
    assert sorted(r.name for r in shown) == [UNKNOWN, "biden", "obama"], [r.name for r in shown]
    assert len(rec.tracks) == 3 and {t.frames for t in rec.tracks} == {6}
    rows = rec.sightings()
    assert sorted(r["name"] for r in rows) == [UNKNOWN, "biden", "obama"]
    print("live tracks:", rows, f"| {np.median([t['total_ms'] for t in rec.timings]):.0f} ms/frame")


def test_strangers_stay_unknown():
    eng = engine_with(["obama"])                # only one person enrolled, like "only me"
    rec = LiveRecognizer(eng, window=5)
    for name in ("alex_lacamoire1.jpg", "kit_with_rose.jpg", "johnsnow_test1.jpg"):
        _, shown, _ = rec.process(cv2.imread(str(TEST / name)))
        assert shown and all(r.name == UNKNOWN for r in shown), (name, [(r.name, r.similarity) for r in shown])
    _, shown, _ = rec.process(cv2.imread(str(TEST / "obama1.jpg")))
    assert [r.name for r in shown] == ["obama"]


def test_voting_blocks_single_lucky_frame():
    rec = LiveRecognizer(engine_with([]), window=5)
    t = Track(1, (0, 0, 10, 10), deque([(UNKNOWN, 0.2)] * 4 + [("person_1", 0.4)], maxlen=5), None, None)
    assert rec._vote(t)[0] == UNKNOWN                # 1 of 5 frames is not enough
    t.votes = deque([("person_1", 0.6)] * 3 + [(UNKNOWN, 0.3)] * 2, maxlen=5)
    assert rec._vote(t)[0] == "person_1"               # majority keeps the name through a blurry frame


def test_enroll_me_calibration():
    import enroll_me
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        me = tmp / "faces" / "Tester"
        shutil.copytree(TRAIN / "obama", me)                    # stand-in for your own photos
        shutil.copy(TEST / "obama1.jpg", me / "extra.jpg")
        imp = tmp / "others"
        for d in TRAIN.iterdir():
            if d.name != "obama":
                shutil.copytree(d, imp / d.name)
        for p in TEST.iterdir():
            if "obama" not in p.name and p.name != "two_people.jpg":     # two_people.jpg shows obama too
                shutil.copy(p, imp / p.name)
        rep = enroll_me.main(["--folder", str(tmp / "faces"), "--impostors", str(imp), "--db", str(tmp / "db.npz")])
        cal = rep["Tester"]
        assert cal["separable"] and cal["false_accepts_on_impostors"] == 0, cal
        assert cal["genuine_min"] > cal["threshold"] > cal["impostor_max"], cal
        print("calibration:", cal)


def live_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    return at


def test_browser_frames_in_app():
    at = live_app()
    next(b for b in at.button if b.label == "Load 5 sample people").click().run()
    at.radio(key="view").set_value("Live camera").run()
    at.radio(key="flive_source").set_value("Browser camera (also works on the hosted app)").run()
    img = cv2.resize(cv2.imread(str(TEST / "obama_and_biden.jpg")), (640, 457))
    at.session_state["fcam"] = {"session": "s1", "seq": 1, "event": "start"}
    at.run()
    for seq in range(2, 8):
        at.session_state["fcam"] = {"session": "s1", "seq": seq, "jpg": encode_frame(img, 75), "w": 640, "h": 457}
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["fcam_ack"] == seq
    names = sorted(r.name for r in at.session_state["fcam_shown"])
    assert names == [UNKNOWN, "person_2", "person_4"], names   # live screen: biden, obama as person_N
    m = {x.label: x.value for x in at.metric}
    assert m["Faces now"] == "3" and m["Unknown now"] == "1" and m["Recognised now"] == "person_2, person_4", m
    print("browser in app:", m)


def test_no_camera_fallback_and_replay():
    at = live_app()
    at.radio(key="view").set_value("Live camera").run()
    at.radio(key="flive_source").set_value("Browser camera (also works on the hosted app)").run()
    at.session_state["fcam"] = {"session": "s2", "seq": 1, "error": "NoCamera", "message": "No camera was found."}
    at.run()
    next(b for b in at.button if b.label == "Play the sample clip").click().run()
    assert at.radio(key="flive_source").value == "Replay: sample clip as a live feed"
    at.slider(key="flive_secs").set_value(10).run()
    next(b for b in at.button if b.label == "Start").click().run()
    assert not at.exception, at.exception
    rec = at.session_state["flive_rec"]
    assert rec.frames > 50, rec.frames
    print(f"replay: {rec.frames} frames in 10 s, {len(rec.sightings())} tracks")


def test_local_camera():
    if not list_cameras(2):
        print("SKIP test_local_camera: no camera on this machine")
        return
    at = live_app()
    at.radio(key="view").set_value("Live camera").run()
    label = next(o for o in at.radio(key="flive_source").options if o.startswith("Camera 0"))
    at.radio(key="flive_source").set_value(label).run()
    at.slider(key="flive_secs").set_value(10).run()
    next(b for b in at.button if b.label == "Start").click().run()
    assert not at.exception, at.exception
    rec = at.session_state["flive_rec"]
    ms = sorted(t["total_ms"] for t in rec.timings)
    print(f"local camera 0: {rec.frames} frames in 10 s ({rec.frames / 10:.1f} fps), "
          f"median {ms[len(ms) // 2]:.0f} ms/frame, {len(rec.sightings())} face track(s)")
    assert rec.frames > 30
    cap = cv2.VideoCapture(0)
    assert cap.isOpened()                       # released after the run
    cap.release()


def test_live_screen_uses_person_labels_for_samples():
    from face_live import sample_aliases
    aliases = sample_aliases(TRAIN)
    assert sorted(aliases.values()) == [f"person_{i}" for i in range(1, 6)], aliases
    eng = engine_with([d.name for d in TRAIN.iterdir()])
    rec = LiveRecognizer(eng, window=3, aliases=aliases)
    img = cv2.imread(str(TEST / "obama_and_biden.jpg"))
    for i in range(4):
        _, shown, _ = rec.process(np.roll(img, 4 * i, axis=1))
    names = {r.name for r in shown}
    assert {aliases["obama"], aliases["biden"]} <= names, names
    assert not names & set(aliases), names                       # no sample name on the live screen
    assert all(row["name"] in set(aliases.values()) | {UNKNOWN} for row in rec.sightings())
    # the photo demo path (engine.recognize) keeps the original sample names
    assert "obama" in {r.name for r in eng.recognize(img)}


if __name__ == "__main__":
    for t in (test_voting_blocks_single_lucky_frame, test_live_tracks_and_names, test_strangers_stay_unknown,
              test_enroll_me_calibration, test_browser_frames_in_app, test_no_camera_fallback_and_replay,
              test_local_camera, test_live_screen_uses_person_labels_for_samples):
        t()
        print("PASS", t.__name__)
