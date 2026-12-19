"""Browser camera for Streamlit: frames come from the viewer's own camera (getUserMedia),
go to the Python backend, and the annotated result is shown back in the page.

This is how the hosted app (a server with no camera) still gives a live demo. The
frontend is a single HTML file with no build step (frontend/index.html).

    val = st.session_state.get("cam")            # latest message from the browser
    ... process val["jpg"] ...
    browser_camera(key="cam", session=val["session"], ack=val["seq"], annotated=data_url)

Messages from the browser: {"session", "seq", "jpg", "w", "h"} for a frame,
{"session", "seq", "event": "start" | "stop"} and {"session", "seq", "error", "message"}.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import streamlit.components.v1 as components

_component = components.declare_component("browser_camera", path=str(Path(__file__).parent / "frontend"))


def browser_camera(key: str, session: str | None = None, ack: int | None = None, annotated: str | None = None,
                   caption: str = "", max_fps: float = 8, width: int = 640, quality: float = 0.75):
    """Render the camera widget. Returns the latest message from the browser (or None)."""
    return _component(key=key, session=session, ack=ack, annotated=annotated, caption=caption,
                      max_fps=max_fps, width=width, quality=quality, default=None)


def decode_frame(data_url: str) -> np.ndarray:
    """'data:image/jpeg;base64,...' -> BGR image."""
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("browser sent an unreadable frame")
    return img


def encode_frame(img: np.ndarray, quality: int = 80) -> str:
    """BGR image -> JPEG data URL for the browser."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
