# Face Recognition (OpenCV YuNet + SFace)

Detects every face in a photo, video or webcam frame, recognizes the people you enrolled, labels everyone else as **Unknown**, and logs each sighting to CSV. It runs on CPU with OpenCV alone, so there is no dlib, no cloud service and no GPU to set up.

**Live app:** RENDER_URL · **Recorded replay (no server):** https://face-recognition-demo-12l.pages.dev

![Recognition view](docs/screenshots/ui_lumen_photos.jpg)

## Features

- **Multi-face detection** with YuNet, OpenCV Zoo's small, fast CNN detector.
- **Recognition** with SFace 128-d embeddings and cosine similarity. A face counts as a match at 0.363 or above; anything below is `Unknown`.
- **Local face database** (`known_faces.npz`): enroll from single photos, a folder per person, or a webcam snapshot. You can list and forget people.
- **Photos, folders, video files and webcam** inputs, with an option to check every Nth frame.
- **CSV logging** of every face seen: `timestamp, source, frame, face_idx, name, similarity, det_score, x, y, w, h`.
- **Streamlit demo app** with these views:
  - Enroll: aligned-crop gallery plus a similarity heatmap.
  - Photos: annotated image, per-stage timing, top-3 candidates.
  - Video: live preview and a "who appears when" timeline.
  - Live camera: a camera on this computer (device index picked in the app), your browser camera (frames go to the Python backend and come back annotated, which is how the hosted app runs live), a real-time replay of the sample clip when no camera is found, or a single snapshot. Faces are tracked across frames and a name is shown only when most of the last frames agree (voting window, default 5), so a stranger can't flash a name for one frame. A sightings table (who, first and last seen, frames, best similarity) can be downloaded as CSV.
  - CSV log download.
  - Performance: p50/p95 per stage and a resolution-vs-speed benchmark.

## Quick start

Requires Python 3.11.

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
```

The two ONNX models (about 38 MB) download automatically from the official OpenCV Zoo on first run.

### Demo app

```powershell
venv\Scripts\python -m streamlit run app.py
```

Start it from the project folder so the theme in `.streamlit/config.toml` is picked up. Click **Load samples** in the sidebar to enroll the sample people and try the test photos.

### Recognise yourself live (local only)

1. Put 5–10 photos of yourself in `private_faces\owner\` (different angles and lighting, your face clearly visible). Optionally add `private_faces\owner\name.txt` containing the name to show; otherwise the folder name is shown.
2. Run `venv\Scripts\python tools\enroll_me.py`. It enrolls the photos, checks each photo against the others (leave-one-out) and every face in `sample_data\` (other people) against you, and saves a match threshold that sits between the two groups (never below SFace's 0.363).
3. Start the app, open **④ Live camera** and pick your camera. Your face shows your name; any other face shows Unknown.

`private_faces/` is gitignored, so your photos, embeddings and calibration never reach git, Render or Cloudflare. You can also enroll from the app (① Enroll, with **Keep on this computer** ticked), which stores only embeddings there. The hosted demo uses the sample faces.

### Command line

```powershell
venv\Scripts\python face_cli.py enroll-dir sample_data\train
venv\Scripts\python face_cli.py recognize sample_data\test --log faces_log.csv --out output
venv\Scripts\python face_cli.py recognize clip.mp4 --every 5 --log faces_log.csv --out output
venv\Scripts\python face_cli.py recognize 0          # webcam index 0
venv\Scripts\python face_cli.py list
venv\Scripts\python face_cli.py forget obama
```

## How it works

1. **Detect:** `cv2.FaceDetectorYN` (YuNet) returns boxes and five landmarks for each face.
2. **Align and embed:** `cv2.FaceRecognizerSF` aligns each face from its landmarks and produces a 128-d SFace feature.
3. **Match:** cosine similarity against every enrolled embedding. The best score at or above the threshold wins; otherwise the face is `Unknown`.
4. **Log and annotate:** one CSV row per face. Recognized faces get a solid violet box and Unknown faces a dashed coral box, both labeled.

| File | Purpose |
|---|---|
| `face_engine.py` | `FaceEngine` (detect, enroll, recognize), `FaceDB`, `CsvLogger`, `annotate` |
| `face_cli.py` | Command-line interface |
| `app.py` | Streamlit demo app (theme notes in `THEME.md`) |
| `app_firebase_legacy.py` | The original Streamlit + Firebase prototype (Haar detection only), kept for reference |
| `tests/` | Engine tests and a headless UI test |
| `sample_data/` | Public demo photos: `train/` has one folder per person, `test/` has photos to recognize |

## Results

Measured on a laptop CPU:

- 9 training photos of 5 people were enrolled. On 6 test photos, all 10 faces were labeled correctly, including two-person photos. An unenrolled child in the background was correctly marked `Unknown` (similarity 0.22). Similarities for known faces ranged from 0.69 to 0.95.
- Open-set check: with one person left out of the database, she comes back `Unknown` while the person beside her is still recognized.
- Live, laptop webcam (640×480): about 24 fps at 25 ms per frame for detection, embedding, matching and tracking. Browser camera through the local server: about 8–9 fps round trip.
- Calibration check (sample person standing in for you): own photos scored at least 0.744 against each other, the 11 other faces at most 0.277. The threshold went to 0.51 and none of the other faces were accepted.
- Speed: a 2000×1428 photo takes 46 ms with detection capped at 480 px (about 22 photos/s) and 116 ms at 1280 px. A 15-second video is processed in 2.5 s, 5.9× real time.

## Tests

```powershell
venv\Scripts\python tests\test_face_engine.py
venv\Scripts\python tests\test_app.py
venv\Scripts\python tests\test_face_live.py
```

The 5 engine tests cover recognition, the open-set case, video, and unusual inputs such as gray or BGRA images and empty frames. The UI test clicks through every view of the app. The 7 live tests cover tracking and naming over frames, strangers staying Unknown with one person enrolled, the voting rule, the enroll-me calibration, browser-camera frames through the app, the no-camera fallback with replay, and a 10 s run on camera 0 when there is one (skipped otherwise).

## Tech

Python 3.11 · OpenCV 4.12 (YuNet, SFace) · NumPy · pandas · Streamlit 1.50

## Credits

- YuNet and SFace models: [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- Sample photos: the examples folder of [ageitgey/face_recognition](https://github.com/ageitgey/face_recognition) (MIT).

## Deployment

- **Live app on Render:** `render.yaml` is a Blueprint for one free web service (`face-recognition-demo`). It installs from requirements.txt and starts Streamlit on Render's port. No secrets are needed.
- **Static replay on Cloudflare Pages:** `docs/` is a self-contained replay of a recorded run with real outputs, and `wrangler.toml` points Pages at it.

## License

MIT, see [LICENSE](LICENSE).
