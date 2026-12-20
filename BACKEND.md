# Face detection + recognition backend

Pure OpenCV (no dlib): **YuNet** detector + **SFace** 128-d embeddings
(`cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF`, models from the official OpenCV Zoo in `models/`,
auto-downloaded if missing). Match = cosine similarity ≥ 0.363 against enrolled faces, else `Unknown`.

**Hard webcam frames** (bright window behind you, dim room, far or tilted face): when YuNet finds
nothing above the detection threshold, a fallback chain runs: YuNet ≥ 0.6 → contrast-enhanced frame
(CLAHE + gamma) → rotated ±30° → 2× upscale → Haar frontal/profile regions re-checked by YuNet.
`engine.last_timings["detector"]` names the step that fired; the live view prints it with fps and
shows "No face detected - move closer / add light" when nothing is found. `FaceEngine(robust=False)`
gives the old single pass. Enrollment stores one flip-averaged template per photo.
Tests: `tests/test_detection_robust.py`.

| File | Purpose |
|---|---|
| `face_engine.py` | `FaceEngine` (detect / enroll / recognize), `FaceDB` (`known_faces.npz`), `CsvLogger`, `annotate` |
| `face_cli.py` | CLI: `enroll`, `enroll-dir`, `list`, `forget`, `recognize` (images, folders, video files, webcam index) |
| `tests/test_face_engine.py` | End-to-end checks on `sample_data/` |
| `sample_data/` | Public demo photos from the `ageitgey/face_recognition` repo examples (train = 1 folder per person) |
| `app.py` | Streamlit demo UI (theme "Lumen", see THEME.md): enroll, photos, video, webcam snapshot, CSV log, performance/benchmark |
| `app_firebase_legacy.py` | The original Streamlit + webrtc + Firebase app (Haar detection only), kept for reference |
| `tests/test_app.py` | Headless UI test (Streamlit AppTest) clicking through every view |

```powershell
venv\Scripts\python.exe face_cli.py enroll-dir sample_data\train
venv\Scripts\python.exe face_cli.py recognize sample_data\test --log faces_log.csv --out output
venv\Scripts\python.exe face_cli.py recognize clip.mp4 --every 5 --log faces_log.csv --out output
venv\Scripts\python.exe tests\test_face_engine.py
```

CSV columns: `timestamp, source, frame, face_idx, name, similarity, det_score, x, y, w, h`.

## Demo UI
```powershell
venv\Scripts\python.exe -m streamlit run app.py
```
Run it from this folder so `.streamlit/config.toml` (Lumen theme) is picked up. Sidebar: thresholds, **Load samples**. Note: `venv\Scripts\streamlit.exe` is broken because the venv was
created in another folder; use `python -m streamlit`.

## Static replay site
`docs/index.html` replays a recorded run of the engine with no server (works from GitHub Pages or by opening the file). Regenerate its data and images with `venv\Scripts\python.exe tools\record_demo.py`.

## Third-party models and credits
| Model | Source | Licence | Published accuracy |
|---|---|---|---|
| YuNet face detector (`face_detection_yunet_2023mar.onnx`, 0.2 MB) | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT (Copyright (c) 2020 Shiqi Yu) | WIDER Face val AP 0.834 / 0.824 / 0.708 (easy / medium / hard) |
| SFace face recognizer (`face_recognition_sface_2021dec.onnx`, 37 MB) | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache-2.0 | 0.994 in the OpenCV Zoo evaluation |

Both run through OpenCV's own `cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF` (OpenCV 4.12 here) on CPU: no torch, no dlib.
They are downloaded on first use into the gitignored `models/` folder by `face_engine.ensure_models()`.

## Hosting notes
- Uploads are shrunk to 1600 px on arrival (`load_image_bytes`); the upload limit is 15 MB per file.
- The CSV log (`SafeCsvLog`) creates `logs/` itself, falls back to the temp folder and then to memory: logging can never break the page.
- Free hosting (Render: 512 MB RAM, ~0.1 shared CPU, disk wiped on restart): the app idles at ~225 MB and used up to ~384 MB with uploads.
  On the server OpenCV uses 1 thread and the browser camera sends 4 frames/s. Enrollments and logs on a free instance are lost on every restart or sleep, so download the CSV to keep it.

## Browser version (`web/`, for Cloudflare Pages)
Static page that runs YuNet + SFace on the visitor's device with ONNX Runtime Web (loaded from jsDelivr):
detection, alignment, tracking/voting (same rules as `face_live.LiveRecognizer`) and matching. Enrolled faces
(embeddings + a small aligned crop) are kept in the browser's IndexedDB; photos never leave the device and there
is no server code, so there is no server memory or CPU to run out of.
```powershell
venv\Scripts\python.exe tools\fetch_web_models.py      # web/models/ (gitignored): YuNet + SFace fp32 split into 2 parts (<25 MiB each)
venv\Scripts\python.exe -m http.server 8700 --directory web --bind 127.0.0.1   # open http://127.0.0.1:8700
```
SFace fp32 is about 3x faster than the int8 file in WebAssembly (about 70 ms vs 230 ms per face here), so it is
the default; `?rec=int8` loads the 9.9 MB int8 model instead. `web/_headers` caches the models for a year.
Deploy (only with the owner's approval): `npx wrangler@4 pages deploy web --project-name <name> --branch main`
after running the fetch script.
