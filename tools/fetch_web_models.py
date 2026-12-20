"""Put the two ONNX models the browser version (web/) needs into web/models/.

    venv\\Scripts\\python.exe tools\\fetch_web_models.py

YuNet (0.2 MB) is copied as is. SFace fp32 (38.7 MB) is split into two parts because
Cloudflare Pages serves at most 25 MiB per file; web/face.js fetches and joins them.
The int8 SFace (9.9 MB, slower in the browser's WebAssembly runtime) is kept as ?rec=int8.
Sources: the official OpenCV Zoo (YuNet: MIT, SFace: Apache-2.0). Files are checked by SHA-256.
web/models/ is gitignored: run this before serving or deploying web/.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import DET_MODEL, MODELS_DIR, REC_MODEL, ensure_models  # noqa: E402

OUT = ROOT / "web" / "models"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
INT8 = "face_recognition_sface_2021dec_int8.onnx"
SHA256 = {
    DET_MODEL: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    INT8: "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a",
}
PART = 20 * 1024 * 1024


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ensure_models()                                   # models/ (YuNet + SFace fp32) from OpenCV Zoo
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / DET_MODEL).write_bytes((MODELS_DIR / DET_MODEL).read_bytes())
    data = (MODELS_DIR / REC_MODEL).read_bytes()
    parts = [data[i:i + PART] for i in range(0, len(data), PART)]
    for i, chunk in enumerate(parts):
        (OUT / f"sface_fp32.part{i}").write_bytes(chunk)
    (OUT / "sface_fp32.json").write_text('{"parts": %d, "bytes": %d, "sha256": "%s"}'
                                         % (len(parts), len(data), hashlib.sha256(data).hexdigest()))
    if not (OUT / INT8).exists():
        urllib.request.urlretrieve(ZOO + INT8, OUT / INT8)
    zoo = "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/"
    for folder, out in (("face_detection_yunet", "LICENSE-yunet.txt"), ("face_recognition_sface", "LICENSE-sface.txt")):
        if not (OUT / out).exists():                      # licence texts ship next to the models
            urllib.request.urlretrieve(f"{zoo}{folder}/LICENSE", OUT / out)
    for name, want in SHA256.items():
        got = sha(OUT / name)
        if got != want:
            sys.exit(f"checksum mismatch for {name}: {got}")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name:45s} {p.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
