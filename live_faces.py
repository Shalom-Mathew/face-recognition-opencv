"""Live camera view of the face recognition demo (imported by app.py).

Sources, all through the same LiveRecognizer (YuNet + SFace + tracking + voting):
  * a camera on this computer (cv2.VideoCapture, device index picked in the UI)
  * the viewer's browser camera: frames go to this backend and come back annotated,
    which is how the hosted app (no camera on the server) runs live
  * a real-time replay of the sample clip when no camera is found
  * a single snapshot (the original st.camera_input flow)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from browser_camera import browser_camera, decode_frame, encode_frame
from face_engine import UNKNOWN
from face_live import LiveRecognizer, camera_frames, list_cameras, sample_aliases

ss = st.session_state
ON_SERVER = bool(os.environ.get("RENDER"))      # Render sets RENDER=true; its servers have no camera
BROWSER = "Browser camera (also works on the hosted app)"
REPLAY = "Replay: sample clip as a live feed"
SNAPSHOT = "Single snapshot"
SHOW_W = 640


@st.cache_data(ttl=600, show_spinner="Looking for cameras on this computer…")
def probe_cameras(nonce: int) -> list[dict]:
    return [] if ON_SERVER else list_cameras(4)


def _jpg(img) -> bytes:
    h, w = img.shape[:2]
    if w > SHOW_W:
        img = cv2.resize(img, (SHOW_W, int(h * SHOW_W / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _stats(rec: LiveRecognizer, shown, elapsed: float | None) -> dict:
    tim = pd.DataFrame(rec.timings[-100:]) if rec.timings else None
    seen = rec.sightings()
    return {
        "Faces now": len(shown),
        "Recognised now": ", ".join(sorted({r.name for r in shown if r.name != UNKNOWN})) or "–",
        "Unknown now": sum(r.name == UNKNOWN for r in shown),
        "Frame rate": f"{rec.frames / elapsed:.1f} fps" if elapsed else "–",
        "Latency p50": f"{tim.total_ms.median():.0f} ms" if tim is not None else "–",
        "Tracks": len(seen),
    }


def _metrics(box, s: dict):
    with box.container():
        for c, (k, v) in zip(st.columns(len(s)), s.items()):
            c.metric(k, v)


def _summary(rec: LiveRecognizer, label: str):
    seen = pd.DataFrame(rec.sightings())
    st.markdown(f"**Who was seen · {label}**")
    if seen.empty:
        st.caption("No faces yet.")
        return
    st.dataframe(seen, hide_index=True, width="stretch")
    st.download_button("Download sightings CSV", seen.to_csv(index=False).encode(), "face_sightings_live.csv",
                       "text/csv")
    st.caption("A name is shown only when most of the last frames of that face matched the person above the "
               "threshold; otherwise the face stays Unknown. closest_enrolled / best_similarity show how close an "
               "Unknown face came to anyone enrolled. On this live screen the five sample people are shown as "
               "person_1 to person_5; the photo demo keeps their names.")


_ALIASES = sample_aliases(Path(__file__).resolve().parent / "sample_data" / "train")


def _new_recognizer(engine, window: int) -> LiveRecognizer:
    return LiveRecognizer(engine, window=window, aliases=_ALIASES)


# ------------------------------------------------------- camera / replay loop ----
def _run(engine, source, label: str, seconds: int, window: int, realtime: bool):
    rec = _new_recognizer(engine, window)
    ss.flive_rec, ss.flive_label = rec, label
    feed, mbox = st.empty(), st.empty()
    t0, last_ui = time.perf_counter(), 0.0
    try:
        for frame in camera_frames(source, realtime=realtime):
            out, shown, _ = rec.process(frame)
            el = time.perf_counter() - t0
            feed.image(_jpg(out), channels="BGR", caption=f"{label} · {el:.0f}/{seconds} s", width="stretch")
            if el - last_ui > 0.5:
                last_ui = el
                _metrics(mbox, _stats(rec, shown, el))
            if el > seconds:
                break
    except IOError as e:
        st.error(f"Could not open {label}: {e}")
        return
    st.rerun()


def _capture_section(engine, source, label: str, window: int, realtime: bool):
    c = st.columns([1, 1, 3], vertical_alignment="bottom")
    seconds = c[2].slider("Stop automatically after (s)", 10, 600, 60, 10, key="flive_secs")
    start = c[0].button("Start", type="primary", width="stretch", key="flive_start")
    c[1].button("Stop", width="stretch", key="flive_stop",      # a click interrupts the running loop
                help="Stops a running capture. The bottom strip of the video shows the detector and fps; "
                     "a banner appears when no face is found.")
    if start:
        ss.pop("flive_rec", None)
        _run(engine, source, label, seconds, window, realtime)
    rec = ss.get("flive_rec")
    if rec is not None:
        st.success(f"Run finished: {rec.frames} frames analysed.")
        _summary(rec, ss.get("flive_label", label))
    else:
        st.info(f"Press **Start** to recognise faces on {label}. Enrolled people get their name (violet box), "
                "everyone else is Unknown (coral dashed box).")


# ------------------------------------------------------------ browser camera ----
def _use_replay():
    ss.flive_source, ss.fcam_error = REPLAY, None


@st.fragment
def _browser_section(engine, window: int):
    msg = ss.get("fcam")
    if msg and msg.get("seq") != ss.get("fcam_seq"):
        ss.fcam_seq = msg["seq"]
        if msg.get("session") != ss.get("fcam_session"):
            ss.fcam_session, ss.fcam_rec, ss.fcam_out, ss.fcam_ack = msg.get("session"), _new_recognizer(engine, window), None, None
            ss.fcam_t0, ss.fcam_error, ss.fcam_shown = time.perf_counter(), None, []
        if msg.get("jpg"):
            out, shown, _ = ss.fcam_rec.process(decode_frame(msg["jpg"]))
            names = sorted({r.name for r in shown})
            ss.fcam_out, ss.fcam_ack, ss.fcam_shown = encode_frame(out), msg["seq"], shown
            ss.fcam_caption = ", ".join(names) if names else "no face"
        elif msg.get("error"):
            ss.fcam_error = msg

    browser_camera(key="fcam", session=ss.get("fcam_session"), ack=ss.get("fcam_ack"),
                   annotated=ss.get("fcam_out"), caption=ss.get("fcam_caption", ""), max_fps=4 if ON_SERVER else 10)
    err = ss.get("fcam_error")
    if err:
        if err["error"] in ("NoCamera", "Unsupported"):
            st.warning(f"{err['message']} You can watch the sample clip as a live feed instead.")
            st.button("Play the sample clip", type="primary", on_click=_use_replay)
        else:
            st.warning(err["message"])
    rec = ss.get("fcam_rec")
    if rec is not None and rec.frames:
        _metrics(st, _stats(rec, ss.get("fcam_shown", []), time.perf_counter() - ss.fcam_t0))
        _summary(rec, "browser camera")
    st.caption("Frames are captured in your browser, analysed by this app's Python backend (YuNet + SFace), "
               "and sent back annotated. Nothing is stored except the sightings table of this session.")


# ------------------------------------------------------------------- page ----
def live_view(engine, sample_clip_path, run_recognition, show_result, enroll):
    cams = probe_cameras(ss.get("fcam_nonce", 0))
    local = {f"Camera {c['index']} on this computer ({c['width']}×{c['height']})": c["index"] for c in cams}
    options = list(local) + [BROWSER, REPLAY, SNAPSHOT]
    if ss.get("flive_source") not in options:
        ss.flive_source = options[0]
    top = st.columns([4, 1])
    src = top[0].radio("Camera source", options, key="flive_source", horizontal=True)
    if top[1].button("Rescan cameras", width="stretch", disabled=ON_SERVER):
        ss.fcam_nonce = ss.get("fcam_nonce", 0) + 1
        st.rerun()
    if not local:
        st.caption("No camera found on " + ("the server (hosted app)" if ON_SERVER else "this computer") +
                   ". Use the browser camera, or the replay of the sample clip.")
    with st.expander("Smoothing"):
        window = st.slider("Voting window (frames)", 1, 15, 5, key="flive_window",
                           help="A face shows a name only when most of its last N frames matched that person. "
                                "1 = no smoothing (raw per-frame result).")

    if src in local:
        _capture_section(engine, local[src], f"camera {local[src]}", window, realtime=False)
    elif src == BROWSER:
        _browser_section(engine, window)
    elif src == REPLAY:
        _capture_section(engine, str(sample_clip_path()), "the sample clip (real-time replay)", window, realtime=True)
    else:
        st.caption("Takes one snapshot in the browser and runs it through the backend.")
        shot = st.camera_input("Snapshot") if st.toggle("Turn on camera") else None
        if shot is not None:
            img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            res, tim = run_recognition(img, "webcam")
            show_result(img, res, tim, "webcam snapshot")
            with st.form("snap_enroll", border=False):
                nm = st.text_input("Not recognised? Enroll the largest face as:", max_chars=40)
                go = st.form_submit_button("Enroll from snapshot")
            if go:
                if not nm.strip():
                    st.error("Type a name first.")
                elif enroll(nm.strip(), img):
                    st.success(f"Enrolled this snapshot as {nm.strip()}.")
                else:
                    st.error("No face found in the snapshot. Move closer or add light in front of you, then retake it.")
