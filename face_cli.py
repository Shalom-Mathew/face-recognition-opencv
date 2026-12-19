"""Command-line front end for face_engine (no webcam or Firebase needed).

  python face_cli.py enroll-dir sample_data/train          # one sub-folder per person
  python face_cli.py enroll --name Alice a.jpg b.jpg
  python face_cli.py list
  python face_cli.py recognize sample_data/test --log faces_log.csv --out output
  python face_cli.py recognize clip.mp4 --every 5 --log faces_log.csv   # video file
  python face_cli.py recognize 0 --every 5                               # webcam index
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from face_engine import DEFAULT_DB, CsvLogger, FaceDB, FaceEngine, annotate

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT)
        else:
            yield p


def cmd_enroll(args, engine):
    n = 0
    for p in _images(args.images):
        ok = engine.enroll(args.name, cv2.imread(str(p)))
        print(f"  {'ok  ' if ok else 'SKIP (no face)'} {args.name:<15} {p}")
        n += ok
    return n


def cmd_enroll_dir(args, engine):
    n = 0
    for person in sorted(d for d in Path(args.folder).iterdir() if d.is_dir()):
        for p in _images([person]):
            ok = engine.enroll(person.name, cv2.imread(str(p)))
            print(f"  {'ok  ' if ok else 'SKIP (no face)'} {person.name:<15} {p}")
            n += ok
    return n


def _report(source, results):
    names = ", ".join(f"{r.name} ({r.similarity:.2f})" for r in results) or "no faces"
    print(f"  {source}: {len(results)} face(s) -> {names}")


def cmd_recognize(args, engine):
    log = CsvLogger(args.log) if args.log else None
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    total = 0
    for src in args.inputs:
        p = Path(src)
        if src.isdigit() or p.suffix.lower() in VID_EXT:
            total += _video(src, engine, log, out, args.every, args.max_frames)
            continue
        for img_path in _images([src]):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  cannot read {img_path}")
                continue
            res = engine.recognize(img)
            total += len(res)
            _report(img_path.name, res)
            if log:
                log.log(str(img_path), res)
            if out:
                cv2.imwrite(str(out / f"{img_path.stem}_annotated.jpg"), annotate(img, res))
    if log:
        log.close()
    print(f"Done: {total} face(s) logged" + (f" to {args.log}" if args.log else ""))


def _video(src, engine, log, out, every, max_frames):
    is_cam = src.isdigit()
    cap = cv2.VideoCapture(int(src) if is_cam else src)
    if is_cam and not cap.isOpened() and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)       # Windows fallback backend
    if not cap.isOpened():
        print(f"  cannot open video {src}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start = datetime.now()
    writer, idx, total, fails = None, 0, 0, 0
    while max_frames <= 0 or idx < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            fails += 1                     # webcams drop frames now and then: retry a while
            if is_cam and fails <= 30:
                continue
            break
        fails = 0
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if idx % every == 0:
            res = engine.recognize(frame)
            total += len(res)
            if res:
                _report(f"{src}#frame{idx}", res)
            if log:
                ts = (start + timedelta(seconds=idx / fps)).isoformat(timespec="milliseconds")
                log.log(src, res, frame=idx, timestamp=ts)
            if out:
                if writer is None:
                    h, w = frame.shape[:2]
                    name = "webcam" if src.isdigit() else Path(src).stem
                    writer = cv2.VideoWriter(str(out / f"{name}_annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (w, h))
                writer.write(annotate(frame, res))
        idx += 1
    cap.release()
    if writer:
        writer.release()
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DEFAULT_DB), help="face database (.npz)")
    ap.add_argument("--threshold", type=float, default=0.363, help="cosine match threshold")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll"); e.add_argument("--name", required=True); e.add_argument("images", nargs="+")
    d = sub.add_parser("enroll-dir"); d.add_argument("folder")
    r = sub.add_parser("forget"); r.add_argument("name")
    sub.add_parser("list")
    g = sub.add_parser("recognize")
    g.add_argument("inputs", nargs="+", help="images, folders, video files or a webcam index")
    g.add_argument("--log", help="append results to this CSV")
    g.add_argument("--out", help="folder for annotated images / video")
    g.add_argument("--every", type=int, default=5, help="video: process every Nth frame")
    g.add_argument("--max-frames", type=int, default=0, help="video: stop after N frames (0 = all)")
    args = ap.parse_args(argv)

    db = FaceDB(args.db)
    if args.cmd == "list":
        print(db.people() or "database is empty")
        return 0
    if args.cmd == "forget":
        print(f"removed {db.remove(args.name)} embedding(s)"); db.save(); return 0
    engine = FaceEngine(db=db, match_threshold=args.threshold)
    if args.cmd in ("enroll", "enroll-dir"):
        n = (cmd_enroll if args.cmd == "enroll" else cmd_enroll_dir)(args, engine)
        db.save()
        print(f"Enrolled {n} face(s). Database: {db.people()}")
    else:
        if not db.names:
            print("Warning: database is empty, every face will be 'Unknown'", file=sys.stderr)
        cmd_recognize(args, engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
