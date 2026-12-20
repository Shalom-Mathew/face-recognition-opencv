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
