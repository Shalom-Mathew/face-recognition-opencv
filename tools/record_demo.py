"""Record REAL results from face_engine into docs/ for the static replay site.

    venv\\Scripts\\python.exe tools\\record_demo.py

Writes docs/data.js (window.DEMO = {...}) and small JPEGs under docs/assets/.
Everything comes from running the actual backend on sample_data/ on this machine.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import UNKNOWN, FaceDB, FaceEngine, annotate  # noqa: E402

TRAIN, TEST = ROOT / "sample_data" / "train", ROOT / "sample_data" / "test"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
MAX_W = 900          # replay images are downscaled to keep the site small
Q = 72


def save_jpg(img, name, max_w=MAX_W):
    h, w = img.shape[:2]
    s = min(1.0, max_w / w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ASSETS / name), img, [cv2.IMWRITE_JPEG_QUALITY, Q])
    return f"assets/{name}", s


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for old in ASSETS.glob("*.jpg"):
        old.unlink()
    eng = FaceEngine(db=FaceDB(Path("__unused__.npz")))

    # ---- enroll ---------------------------------------------------------
    gallery = []
    for person in sorted(d for d in TRAIN.iterdir() if d.is_dir()):
        for p in sorted(person.iterdir()):
            assert eng.enroll(person.name, cv2.imread(str(p))), p
            src, _ = save_jpg(eng.last_enrolled_crop, f"crop_{person.name}_{p.stem}.jpg", 112)
            gallery.append({"name": person.name, "crop": src, "file": p.name})
    names = list(eng.db.people())
    idx = {n: [i for i, m in enumerate(eng.db.names) if m == n] for n in names}
    sim_matrix = []
    for a in names:
        row = []
        for b in names:
            s = eng.db.feats[idx[a]] @ eng.db.feats[idx[b]].T
            if a == b:
                s = s[~np.eye(len(idx[a]), dtype=bool)] if len(idx[a]) > 1 else np.array([np.nan])
            row.append(None if np.isnan(s).all() else round(float(np.nanmean(s)), 3))
        sim_matrix.append(row)

    # ---- photos ---------------------------------------------------------
    photos = []
    for p in sorted(TEST.iterdir()):
        img = cv2.imread(str(p))
        eng.recognize(img)                               # warm-up so timings are steady-state
        t0 = time.perf_counter()
        res = eng.recognize(img)
        total = (time.perf_counter() - t0) * 1e3
        tim = {k: round(v, 1) for k, v in eng.last_timings.items() if k.endswith("_ms")}
        raw, s = save_jpg(img, f"photo_{p.stem}.jpg")
        ann, _ = save_jpg(annotate(img, res), f"photo_{p.stem}_annotated.jpg")
        faces = []
        for i, r in enumerate(res):
            crop, _ = save_jpg(r.crop, f"face_{p.stem}_{i}.jpg", 112)
            faces.append({"box": [round(v * s) for v in r.box], "det": round(r.det_score, 3),
                          "candidates": [[n, round(v, 3)] for n, v in eng.db.rank(_feat(eng, r), k=5)],
                          "name": r.name, "sim": r.similarity, "crop": crop})
        photos.append({"file": p.name, "w": img.shape[1], "h": img.shape[0], "src": raw, "annotated": ann,
                       "total_ms": round(total, 1), "timings": tim, "faces": faces})
        print(f"{p.name}: {[f['name'] for f in faces]} in {total:.0f} ms")

    # ---- video (slideshow of the test photos, same as the app's sample clip) --
    fps, every, frames, timeline, lat = 10, 5, [], [], []
    clip = []
    for p in sorted(TEST.iterdir()):
        img = cv2.imread(str(p))
        sc = min(960 / img.shape[1], 540 / img.shape[0])
        r = cv2.resize(img, (int(img.shape[1] * sc), int(img.shape[0] * sc)))
        canvas = np.zeros((540, 960, 3), np.uint8)
        y, x = (540 - r.shape[0]) // 2, (960 - r.shape[1]) // 2
        canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
        clip += [canvas] * 20 + [np.zeros_like(canvas)] * 5
    t0 = time.perf_counter()
    for i, fr in enumerate(clip):
        if i % every:
            continue
        a = time.perf_counter()
        res = eng.recognize(fr)
        lat.append((time.perf_counter() - a) * 1e3)
        for r in res:
            timeline.append({"t": round(i / fps, 2), "frame": i, "name": r.name, "sim": r.similarity})
        if i % 10 == 0:
            src, _ = save_jpg(annotate(fr, res), f"video_{i:03d}.jpg", 480)
            frames.append({"frame": i, "t": round(i / fps, 2), "src": src, "names": [r.name for r in res]})
    wall = time.perf_counter() - t0
    video = {"fps": fps, "every": every, "n_frames": len(clip), "length_s": len(clip) / fps,
             "processing_s": round(wall, 2), "median_ms": round(float(np.median(lat)), 1),
             "timeline": timeline, "frames": frames}

    # ---- benchmark ------------------------------------------------------
    bench_img = cv2.imread(str(TEST / "obama_and_biden.jpg"))
    bench = []
    for side in (480, 640, 960, 1280, 2000):
        eng.max_side = side
        eng.recognize(bench_img)
        ts = []
        for _ in range(10):
            a = time.perf_counter()
            res = eng.recognize(bench_img)
            ts.append((time.perf_counter() - a) * 1e3)
        bench.append({"max_side": side, "median_ms": round(float(np.median(ts)), 1),
                      "faces": len(res), "recognized": sum(r.name != UNKNOWN for r in res)})
    eng.max_side = 1280

    data = {
        "recorded_at": datetime.now().isoformat(timespec="minutes"),
        "machine": f"{platform.system()} laptop, {platform.machine()} CPU only (no GPU) · "
                   f"Python {platform.python_version()} · OpenCV {cv2.__version__}",
        "threshold": eng.match_threshold,
        "people": names, "gallery": gallery, "sim_matrix": sim_matrix,
        "photos": photos, "video": video,
        "benchmark": {"image": "obama_and_biden.jpg", "w": bench_img.shape[1], "h": bench_img.shape[0],
                      "rows": bench},
    }
    (DOCS / "data.js").write_text("// Generated by tools/record_demo.py from a real run. Do not edit.\n"
                                  "window.DEMO = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    size = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file() and "screenshots" not in f.parts)
    print(f"wrote docs/data.js + {len(list(ASSETS.glob('*.jpg')))} images, site size {size / 1e6:.2f} MB")


def _feat(eng, r):
    """Embedding of a recognized face (re-computed from its aligned crop)."""
    return eng.recognizer.feature(r.crop)


if __name__ == "__main__":
    main()
