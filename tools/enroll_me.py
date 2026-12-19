"""Enroll yourself from your own photos and calibrate the Unknown threshold.

    venv\\Scripts\\python tools\\enroll_me.py              # uses private_faces\\owner\\*.jpg

Folder layout: private_faces\\owner\\*.jpg plus an optional private_faces\\owner\\name.txt holding the
name to show on screen (without it the folder name is shown).

1. Enrolls every person folder in private_faces/ (one face embedding per photo; photos with
   no face or several faces use the largest face).
2. Leave-one-out check: each of your photos is recognised against the other photos only.
3. Impostor check: every face in sample_data/ (other people) is compared with you.
4. Picks the match threshold between the two score groups (never below SFace's 0.363) and
   saves it to private_faces/calibration.json; the app uses it as the slider default.

Only embeddings, scores and the threshold are written, all inside private_faces/ (gitignored).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import FaceDB, FaceEngine  # noqa: E402
from face_live import IMG_EXT, PRIVATE_DIR, PRIVATE_DB, calibrate, display_name, save_calibration  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=str(PRIVATE_DIR), help="folder with one sub-folder per person")
    ap.add_argument("--impostors", default=str(ROOT / "sample_data"), help="photos of other people")
    ap.add_argument("--db", default=str(PRIVATE_DB), help="where to store the embeddings")
    ap.add_argument("--no-save", action="store_true", help="dry run: do not write db / calibration")
    a = ap.parse_args(argv)

    folder = Path(a.folder)
    people = sorted(d for d in folder.iterdir() if d.is_dir()) if folder.exists() else []
    if not people:
        sys.exit(f"No person folders in {folder}. Put your photos in {folder / 'owner'} and run again.")
    engine = FaceEngine(db=FaceDB(Path(a.db) if not a.no_save else Path("__none__.npz")))
    impostor_imgs = [cv2.imread(str(p)) for p in sorted(Path(a.impostors).rglob("*")) if p.suffix.lower() in IMG_EXT]
    report = {}
    for person in people:
        name = display_name(person)
        engine.db.remove(name)
        photos = sorted(p for p in person.iterdir() if p.suffix.lower() in IMG_EXT)
        ok, multi = 0, 0
        for p in photos:
            img = cv2.imread(str(p))
            n = len(engine.embed_faces(img)) if img is not None else 0
            multi += n > 1
            if img is not None and engine.enroll(name, img):
                ok += 1
            else:
                print(f"  SKIP (no face found) {p.name}")
        print(f"{name}: enrolled {ok}/{len(photos)} photos" + (f" ({multi} had several faces: largest used)" if multi else ""))
        if ok == 0:
            continue
        cal = calibrate(engine, name, impostor_imgs)
        # what the app would show for every impostor face at this threshold
        false_accepts = 0
        for img in impostor_imgs:
            engine.match_threshold = cal["threshold"]
            false_accepts += sum(r.name == name for r in engine.recognize(img))
        cal["false_accepts_on_impostors"] = false_accepts
        report[name] = cal
        print(f"  own photos vs each other (leave-one-out): min {cal['genuine_min']}, mean {cal['genuine_mean']}")
        print(f"  {cal['impostor_faces']} other faces vs {name}: max {cal['impostor_max']}, mean {cal['impostor_mean']}")
        print(f"  threshold -> {cal['threshold']}  ({'separable' if cal['separable'] else 'NOT separable: add more / clearer photos'}); "
              f"other faces accepted as {name}: {false_accepts}")
    if not a.no_save and report:
        engine.db.save()
        # one threshold for the app: the strictest one any enrolled person needs
        best = max(report.values(), key=lambda c: c["threshold"])
        cal_path = Path(a.db).parent / "calibration.json"
        save_calibration(best, cal_path)
        print(f"Saved embeddings to {a.db} and threshold {best['threshold']} to {cal_path}")
    return report


if __name__ == "__main__":
    main()
