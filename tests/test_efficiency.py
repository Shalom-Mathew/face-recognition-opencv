"""Vectorised matcher (same answers as the old per-template loop) and track-based recognition
(SFace runs only for new / changed faces and every N frames, labels unchanged).

Run:  venv\\Scripts\\python.exe -m pytest tests  (or)  venv\\Scripts\\python.exe tests\\test_efficiency.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import UNKNOWN, FaceDB, FaceEngine, _l2norm  # noqa: E402
from face_live import LiveRecognizer  # noqa: E402

TRAIN, TEST = ROOT / "sample_data" / "train", ROOT / "sample_data" / "test"


def _old_rank(db, feat, k=3):
    """The matcher before vectorising: a Python loop over every template."""
    sims = db.feats @ _l2norm(feat).reshape(-1)
    best = {}
    for n, s in zip(db.names, sims):
        best[n] = max(best.get(n, -1.0), float(s))
    return sorted(((n, round(s, 4)) for n, s in best.items()), key=lambda t: -t[1])[:k]


def _engine():
    eng = FaceEngine(db=FaceDB(Path("__none__.npz")))
    for d in sorted(TRAIN.iterdir()):
        for p in sorted(d.iterdir()):
            eng.enroll(d.name, cv2.imread(str(p)))
    return eng


def test_vectorised_matcher_matches_old_loop():
    eng = _engine()
    rng = np.random.default_rng(0)
    for _ in range(40):                                      # synthetic templates: many people
        eng.db.add(f"p{rng.integers(0, 15)}", rng.normal(size=128))
    queries = [e[2] for p in sorted(TEST.iterdir()) for e in eng.embed_faces(cv2.imread(str(p)))]
    queries += [rng.normal(size=128) for _ in range(20)]
    for q in queries:
        assert eng.db.rank(q) == _old_rank(eng.db, q), (eng.db.rank(q), _old_rank(eng.db, q))
    q = np.vstack(queries)
    t0 = time.perf_counter()
    for _ in range(50):
        [_old_rank(eng.db, x) for x in q]
    old = (time.perf_counter() - t0) / 50
    t0 = time.perf_counter()
    for _ in range(50):
        eng.db.best_per_person(q)
    new = (time.perf_counter() - t0) / 50
    print(f"  {len(q)} faces x {len(eng.db.names)} templates: loop {old * 1e3:.2f} ms, vectorised {new * 1e3:.2f} ms")
    assert new < old


def _clip():
    """A 'video': each test photo held for 15 frames with a slow pan, 960 px wide."""
    for p in sorted(TEST.iterdir()):
        img = cv2.imread(str(p))
        s = 960 / img.shape[1]
        img = cv2.resize(img, (960, int(img.shape[0] * s)))
        for k in range(15):
            yield p.name, np.roll(img, 2 * k, axis=1)


def _run(recog_every):
    eng = _engine()
    rec = LiveRecognizer(eng, window=5, recog_every=recog_every)
    labels, t0 = {}, time.perf_counter()
    for name, frame in _clip():
        _, shown, _ = rec.process(frame)
        labels[name] = sorted(r.name for r in shown)             # label at the last frame of each photo
    return labels, rec.embedded, rec.frames, time.perf_counter() - t0


def test_tracker_skips_embeddings_without_changing_labels():
    base, emb1, n, t1 = _run(1)
    fast, emb3, _, t3 = _run(3)
    print(f"  every frame: {emb1} SFace runs, {n / t1:.1f} fps | every 3rd: {emb3} SFace runs, {n / t3:.1f} fps")
    assert fast == base, (fast, base)
    assert emb3 <= 0.5 * emb1, (emb3, emb1)
    assert base["obama_and_biden.jpg"] == [UNKNOWN, "biden", "obama"]


def test_swapped_face_in_same_place_is_rechecked():
    """A different person appearing where a tracked face was is embedded again at once."""
    eng = _engine()
    rec = LiveRecognizer(eng, window=1, recog_every=10)
    a = cv2.imread(str(TEST / "obama1.jpg"))
    b = cv2.resize(cv2.imread(str(TEST / "alex_lacamoire1.jpg")), (a.shape[1], a.shape[0]))
    for _ in range(3):
        _, shown, _ = rec.process(a)
    assert [r.name for r in shown] == ["obama"]
    _, shown, _ = rec.process(b)
    assert [r.name for r in shown] == ["alex_lacamoire"], [r.name for r in shown]


if __name__ == "__main__":
    for t in (test_vectorised_matcher_matches_old_loop, test_tracker_skips_embeddings_without_changing_labels,
              test_swapped_face_in_same_place_is_rechecked):
        t()
        print("PASS", t.__name__)
