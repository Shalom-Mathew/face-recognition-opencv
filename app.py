"""Streamlit demo: multi-face detection + recognition with CSV logging (pure OpenCV).

    venv\\Scripts\\streamlit.exe run app.py
"""
from __future__ import annotations

import io
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from face_engine import CSV_FIELDS, UNKNOWN, FaceDB, SafeCsvLog, FaceEngine, annotate, load_image_bytes
from face_live import (MAX_ENROLL_PHOTOS, PRIVATE_DIR, enroll_folder, enroll_photos, load_calibration,
                       load_private_db, save_private)

ON_SERVER = bool(os.environ.get("RENDER"))   # hosted app: no private faces, no local camera
if ON_SERVER:
    cv2.setNumThreads(1)       # free hosting gives ~0.1 shared CPU: one OpenCV thread per request is enough

ROOT = Path(__file__).resolve().parent
TRAIN, TEST = ROOT / "sample_data" / "train", ROOT / "sample_data" / "test"
LOG_PATH = ROOT / "logs" / "faces_log.csv"
STAGES = ["detect_ms", "embed_ms", "match_ms"]

st.set_page_config(page_title="Face recognition · OpenCV", page_icon=":material/face:", layout="wide")

def apply_theme():
    """Theme "Lumen": tokens live in .streamlit/config.toml, documented in THEME.md.
    CSS here only adds what config can't: a hero header and accent-tinted metric cards."""
    st.markdown("""<style>
    [data-testid='stHeader'] {background: transparent;}
    .block-container {padding-top: 2.2rem;}
    /* hero: darker end of the violet ramp so white text stays >= 4.5:1 everywhere */
    .lumen-hero {padding: .85rem 1.2rem; border-radius: 14px; margin-bottom: .4rem;
                 background: linear-gradient(135deg, #4429B0 0%, #6D4AFF 100%); color: #FFFFFF;}
    .lumen-hero h1 {color: #FFFFFF; margin: 0; padding: 0; font-size: 1.6rem; line-height: 1.25;}
    .lumen-hero p {margin: .2rem 0 0 0; font-size: .95rem;}
    @media (max-width: 640px) { .lumen-hero h1 {font-size: 1.25rem;} .lumen-hero p {font-size: .85rem;} }
    /* visible keyboard focus on every control */
    button:focus-visible, [role='radio']:focus-visible, [role='tab']:focus-visible, input:focus-visible,
    [data-baseweb='select']:focus-within, a:focus-visible {outline: 3px solid #4429B0 !important; outline-offset: 2px;}
    .lumen-step {color: #4E4866; font-size: .9rem; margin: -.4rem 0 .6rem 0;}
    [data-testid='stMetric'] {background: #FFFFFF; border: 1px solid #E2DEEE; border-radius: 12px;
                              padding: .6rem .8rem;}
    [data-testid='stMetricValue'] {color: #4429B0;}
    </style>""", unsafe_allow_html=True)


apply_theme()



# ---------------------------------------------------------------- state ----
@st.cache_resource(show_spinner="Loading YuNet + SFace models…")
def load_engine() -> FaceEngine:
    return FaceEngine(db=FaceDB(ROOT / "demo_faces.npz"))


@st.cache_resource
def load_log() -> SafeCsvLog:
    """One shared CSV log for all sessions; falls back to temp / memory, never raises."""
    return SafeCsvLog(LOG_PATH)


engine = load_engine()
LOG = load_log()
ss = st.session_state
ss.setdefault("db", FaceDB(Path(tempfile.gettempdir()) / "face_demo_session.npz"))
ss.setdefault("gallery", {})          # name -> list of aligned 112x112 crops
ss.setdefault("log", [])              # dict rows (CSV_FIELDS + latency_ms)
ss.setdefault("perf", [])             # per-image timings
engine.db = ss.db
if not ON_SERVER and "private_loaded" not in ss:     # your own enrolled faces (local only, gitignored)
    ss.private_loaded = False
    priv = load_private_db()
    if priv is not None and priv.names:
        for n, f in zip(priv.names, priv.feats):
            ss.db.add(n, f)
        ss.private_loaded = sorted(priv.people())
CAL = None if ON_SERVER else load_calibration()


def decode(file) -> np.ndarray | None:
    """Uploaded photo -> BGR, scaled to <= 1600 px on arrival (memory-safe for phone photos)."""
    return load_image_bytes(file.getvalue())


def enroll(name: str, img: np.ndarray) -> bool:
    ok = engine.enroll(name, img)
    if ok:
        ss.gallery.setdefault(name, []).append(engine.last_enrolled_crop)
    return ok


def run_recognition(img: np.ndarray, source: str, frame: int = 0, ts: str | None = None):
    t0 = time.perf_counter()
    res = engine.recognize(img)
    total = (time.perf_counter() - t0) * 1e3
    tim = dict(engine.last_timings, total_ms=total, source=source, frame=frame,
               pixels=img.shape[0] * img.shape[1])
    ss.perf.append(tim)
    ts = ts or datetime.now().isoformat(timespec="seconds")
    for i, r in enumerate(res):
        x, y, w, h = r.box
        ss.log.append(dict(timestamp=ts, source=source, frame=frame, face_idx=i, name=r.name,
                           similarity=r.similarity, det_score=round(r.det_score, 4),
                           x=x, y=y, w=w, h=h, latency_ms=round(total, 1)))
    if res:
        LOG.log(source, res, frame=frame, timestamp=ts)
    return res, tim


def timing_chart(tim: dict):
    df = pd.DataFrame({"stage": ["detect (YuNet)", "embed (SFace)", "match (cosine)"],
                       "ms": [tim[s] for s in STAGES]})
    base = alt.Chart(df).encode(y=alt.Y("stage:N", title=None, sort=None, axis=alt.Axis(labelOverlap=False, labelLimit=140)),
                                x=alt.X("ms:Q", title="milliseconds per stage"))
    return (base.mark_bar(color="#6D4AFF", cornerRadiusEnd=4)
            + base.mark_text(align="left", dx=4).encode(text=alt.Text("ms:Q", format=".1f"))
            ).encode(tooltip=["stage", alt.Tooltip("ms:Q", format=".1f")]).properties(height=130, padding={"right": 30})


def face_table(res) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(res):
        rows.append({"#": i, "name": r.name, "similarity": r.similarity,
                     "detector score": round(r.det_score, 3),
                     "runner-ups": ", ".join(f"{n} {s:.2f}" for n, s in (r.candidates or [])[1:]),
                     "box (x,y,w,h)": str(r.box)})
    return pd.DataFrame(rows)


def show_result(img, res, tim, caption):
    known = sum(r.name != UNKNOWN for r in res)
    m = st.columns(4)
    m[0].metric("Faces", len(res))
    m[1].metric("Recognized", known)
    m[2].metric("Unknown", len(res) - known)
    m[3].metric("Latency", f"{tim['total_ms']:.0f} ms")
    c1, c2 = st.columns([3, 2])
    c1.image(annotate(img, res), channels="BGR", caption=caption, width="stretch")
    c1.caption("Violet solid box = recognized · coral dashed box = Unknown")
    with c2:
        st.altair_chart(timing_chart(tim), use_container_width=True)
        if res:
            st.dataframe(face_table(res), hide_index=True, width="stretch")
            crops = [r.crop for r in res if r.crop is not None]
            st.image([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops], width=72,
                     caption=[r.name for r in res])
        else:
            st.info("No faces found.")


# -------------------------------------------------------------- sidebar ----
def _load_samples():
    for d in sorted(TRAIN.iterdir()):
        if d.name in ss.db.people():           # already loaded
            continue
        for p in sorted(d.iterdir()):
            enroll(d.name, cv2.imread(str(p)))


def _clear_db():
    ss.db.names, ss.db.feats = [], np.zeros((0, 128), np.float32)
    ss.gallery = {}
    ss.pop("enroll_report", None)


with st.sidebar:
    st.subheader("Face database")
    people = ss.db.people()
    st.write(f"**{len(people)}** people · **{len(ss.db.names)}** embeddings")
    if people:
        st.caption(", ".join(f"{k} ({v})" for k, v in people.items()))
    if st.button("Load 5 sample people", width="stretch", help="Enroll 5 people from sample_data/train"):
        with st.spinner("Enrolling sample people…"):
            _load_samples()
        st.rerun()
    if not ON_SERVER:
        if ss.get("private_loaded"):
            st.caption(f"Private faces loaded: {', '.join(ss.private_loaded)} (from private_faces/, this computer only)")
        if PRIVATE_DIR.exists() and any(d.is_dir() for d in PRIVATE_DIR.iterdir()):
            if st.button("Enroll photos in private_faces/", width="stretch",
                         help="One sub-folder per person, e.g. private_faces/owner/*.jpg (name.txt inside = name shown). Stays on this computer."):
                with st.spinner("Enrolling…"):
                    rep_ = enroll_folder(engine)
                    save_private(ss.db, list(rep_))
                st.toast(", ".join(f"{n}: {a}/{b} photos" for n, (a, b) in rep_.items()))
                ss.private_loaded = sorted(rep_)
    with st.popover("Clear database…", width="stretch", disabled=not ss.db.names):
        st.write("Remove every enrolled face from this session? Faces saved on this computer stay saved.")
        if st.button("Yes, clear", type="primary", width="stretch"):
            _clear_db()
            st.rerun()
    st.divider()
    with st.expander("Detection & matching settings"):
        det_t = st.slider("Detection confidence", 0.3, 0.99, 0.80, 0.01,
                          help="YuNet score threshold: lower finds smaller / blurrier faces, more false positives. "
                               "When nothing passes it, a fallback chain (low light, tilt, small faces) still runs")
        match_t = st.slider("Match threshold (cosine)", 0.20, 0.80, float(CAL["threshold"]) if CAL else 0.363, 0.001,
                            help="SFace authors recommend 0.363. Higher = stricter, more 'Unknown'. "
                                 "Calibrated from your own photos when tools/enroll_me.py has been run")
        if CAL:
            st.caption(f"Calibrated for {CAL['person']}: own photos ≥ {CAL['genuine_min']}, "
                       f"other faces ≤ {CAL['impostor_max']} → {CAL['threshold']}")
    engine.set_thresholds(det_t, match_t)
    st.divider()
    if ss.perf:
        perf = pd.DataFrame(ss.perf)
        st.subheader("Session")
        st.write(f"{len(perf)} frames/images · {len(ss.log)} faces logged")
        st.write(f"median latency **{perf.total_ms.median():.0f} ms**")
    st.caption("Pipeline: YuNet detector → 5-point alignment → SFace 128-d embedding → "
               "cosine similarity vs enrolled faces. Pure OpenCV 4.12 on CPU, no cloud.")

st.markdown("<div class='lumen-hero'><h1>Face detection &amp; recognition</h1>"
            "<p>Enroll a face, then recognise it in photos, video or a live camera. Runs on CPU with OpenCV.</p></div>",
            unsafe_allow_html=True)

VIEWS = ["Enroll", "Photos", "Video", "Live camera", "CSV log", "Performance"]
if ss.get("view") not in VIEWS:
    ss.view = VIEWS[0]
view = st.radio("Section", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
if not ss.db.names and view != VIEWS[0]:
    st.info("Nobody is enrolled yet, so every face will be Unknown. Add yourself in **Enroll**, "
            "or use **Load 5 sample people** in the sidebar.")

# --------------------------------------------------------------- enroll ----
def _render_report(rep):
    ok = sum(r["ok"] for r in rep["rows"])
    n = len(rep["rows"])
    if ok == n:
        st.success(f"Enrolled {ok} of {n} photo(s) for {rep['name']}.")
    elif ok:
        st.warning(f"Enrolled {ok} of {n} photo(s) for {rep['name']}. The others were skipped:")
    else:
        st.error(f"No photo could be enrolled for {rep['name']}.")
    for r in rep["rows"]:
        if not r["ok"]:
            st.markdown(f"- **{r['file']}**: {r['message']}")
    if rep.get("saved"):
        st.caption("Saved on this computer (private_faces/, never uploaded).")


if view == VIEWS[0]:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Add a person")
        st.markdown("<p class='lumen-step'>Type a name, add 1 to %d clear photos of that person, then press Enroll.</p>"
                    % MAX_ENROLL_PHOTOS, unsafe_allow_html=True)
        with st.form("enroll_form", clear_on_submit=True, border=False):
            name = st.text_input("Name", placeholder="e.g. your name", max_chars=40)
            files = st.file_uploader(f"Photos (JPG, PNG or WEBP, up to {MAX_ENROLL_PHOTOS})",
                                     type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                     key="enroll_up",
                                     help="Front-facing, well lit, one person per photo works best. "
                                          "Large phone photos are fine: they are scaled down on arrival.")
            keep = (not ON_SERVER) and st.checkbox(
                "Keep on this computer", value=True,
                help="Saves the face embeddings (not the photos) to private_faces/private_db.npz, which is gitignored "
                     "and never deployed, so you are recognised next time the app starts.")
            submitted = st.form_submit_button("Enroll", type="primary", width="stretch")
        if submitted:
            nm = (name or "").strip()
            if not nm:
                st.error("Type a name first.")
            elif not files:
                st.error("Add at least one photo. If you had added photos and the app reconnected, "
                         "the upload was lost: please add the photos again.")
            else:
                photos = [(f.name, f.getvalue()) for f in files]
                with st.status(f"Enrolling {len(photos)} photo(s) for {nm}…", expanded=True) as box:
                    bar = st.progress(0.0)

                    def _progress(i, n, row):
                        bar.progress(i / n, text=f"Photo {i} of {n}: {row['message']}")
                        if row["ok"]:
                            ss.gallery.setdefault(nm, []).append(engine.last_enrolled_crop)
                    rows = enroll_photos(engine, nm, photos, _progress)
                    ok = sum(r["ok"] for r in rows)
                    box.update(label=f"Enrolled {ok} of {len(rows)} photo(s) for {nm}",
                               state="complete" if ok else "error", expanded=False)
                saved = False
                if ok and keep:
                    save_private(ss.db, [nm])
                    saved = True
                ss.enroll_report = {"name": nm, "rows": rows, "saved": saved}
                st.rerun()                     # refresh the sidebar count and the gallery
        if ss.get("enroll_report"):
            _render_report(ss.enroll_report)
    with c2:
        st.subheader("Enrolled faces")
        st.caption("The aligned 112×112 crops the recognizer actually sees.")
        if not ss.gallery:
            st.info("No faces enrolled yet. Add a person with the form, or press **Load 5 sample people** "
                    "in the sidebar to try the app with 5 ready-made people.")
        for person, crops in ss.gallery.items():
            st.image([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops], width=80,
                     caption=[person] * len(crops))
        if len(ss.db.people()) >= 2:
            st.subheader("How separable are they?")
            names = list(ss.db.people())
            f = ss.db.feats
            idx = {n: [i for i, m in enumerate(ss.db.names) if m == n] for n in names}
            rows = []
            for a in names:
                for b in names:
                    sims = f[idx[a]] @ f[idx[b]].T
                    if a == b:
                        if len(idx[a]) < 2:
                            continue                   # one photo: no same-person pair to compare
                        sims = sims[~np.eye(len(idx[a]), dtype=bool)]
                    rows.append({"a": a, "b": b, "sim": float(np.mean(sims))})
            hm = pd.DataFrame(rows)
            base = alt.Chart(hm).encode(x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None))
            st.altair_chart(
                base.mark_rect().encode(color=alt.Color("sim:Q", scale=alt.Scale(scheme="purples", domain=[-0.1, 1]),
                                                        title="cosine"), tooltip=["a", "b", alt.Tooltip("sim", format=".2f")])
                + base.mark_text(fontSize=12).encode(text=alt.Text("sim:Q", format=".2f"),
                                                     color=alt.condition("datum.sim > 0.5", alt.value("black"),
                                                                         alt.value("white"))),
                use_container_width=True)
            st.caption(f"Mean cosine similarity between enrolled embeddings. Diagonal = same person "
                       f"(different photos), off-diagonal = different people. Match threshold is {match_t:.3f}.")

# --------------------------------------------------------------- photos ----
if view == VIEWS[1]:
    src = st.radio("Source", ["Sample test photos", "Upload"], horizontal=True)
    if src == "Upload":
        ups = st.file_uploader("Photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        items = []
        for u in ups or []:
            img = decode(u)
            if img is None:
                st.error(f"{u.name} could not be read as an image.")
            else:
                items.append((u.name, img))
    else:
        picks = st.multiselect("Photos", sorted(p.name for p in TEST.iterdir()),
                               default=["obama_and_biden.jpg", "kit_with_rose.jpg"])
        items = [(p, cv2.imread(str(TEST / p))) for p in picks]
    if items and st.button("Run recognition", type="primary"):
        t0 = time.perf_counter()
        outs = [(n, img, *run_recognition(img, n)) for n, img in items]
        wall = time.perf_counter() - t0
        nf = sum(len(o[2]) for o in outs)
        st.success(f"{len(outs)} photo(s), {nf} face(s) in {wall * 1e3:.0f} ms "
                   f"→ {len(outs) / wall:.1f} photos/s, {nf / wall:.1f} faces/s")
        for n, img, res, tim in outs:
            show_result(img, res, tim, f"{n} · {img.shape[1]}×{img.shape[0]}")
            st.divider()

# ---------------------------------------------------------------- video ----
def sample_clip(path: Path) -> Path:
    """Slideshow clip from the test photos, with blank gaps (10 fps)."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 540))
    for p in sorted(TEST.iterdir()):
        img = cv2.imread(str(p))
        s = min(960 / img.shape[1], 540 / img.shape[0])
        r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        canvas = np.zeros((540, 960, 3), np.uint8)
        y, x = (540 - r.shape[0]) // 2, (960 - r.shape[1]) // 2
        canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
        for _ in range(20):
            w.write(canvas)
        for _ in range(5):
            w.write(np.zeros_like(canvas))
    w.release()
    return path


if view == VIEWS[2]:
    vs = st.radio("Video", ["Sample clip (slideshow of test photos)", "Upload"], horizontal=True)
    vpath = None
    if vs == "Upload":
        up = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm"])
        if up:
            vpath = Path(tempfile.gettempdir()) / f"face_demo_{up.name}"
            vpath.write_bytes(up.getvalue())
    else:
        vpath = Path(tempfile.gettempdir()) / "face_demo_sample.avi"
        if not vpath.exists():
            sample_clip(vpath)
    every = st.slider("Process every Nth frame", 1, 15, 5,
                      help="Skipping frames trades temporal resolution for speed")
    if vpath and st.button("Process video", type="primary"):
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        bar, live, stats = st.progress(0.0), st.empty(), st.empty()
        rows, lat, idx, t0 = [], [], 0, time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                res, tim = run_recognition(frame, vpath.name, idx, f"t={idx / fps:.2f}s")
                lat.append(tim["total_ms"])
                rows += [{"t": idx / fps, "frame": idx, "name": r.name, "similarity": r.similarity} for r in res]
                if len(lat) % 3 == 1:
                    live.image(annotate(frame, res), channels="BGR", width=640)
                    el = time.perf_counter() - t0
                    stats.caption(f"frame {idx}/{n} · {len(lat) / el:.1f} processed fps · "
                                  f"{np.median(lat):.0f} ms/frame")
            idx += 1
            bar.progress(min(idx / n, 1.0))
        cap.release()
        wall = time.perf_counter() - t0
        m = st.columns(4)
        m[0].metric("Video length", f"{idx / fps:.1f} s")
        m[1].metric("Processing time", f"{wall:.1f} s", f"{(idx / fps) / wall:.1f}× real time")
        m[2].metric("Frames analysed", f"{len(lat)} / {idx}")
        m[3].metric("Median latency", f"{np.median(lat):.0f} ms" if lat else "–")
        if rows:
            df = pd.DataFrame(rows)
            st.subheader("Who appears when")
            st.altair_chart(alt.Chart(df).mark_tick(thickness=4, size=22).encode(
                x=alt.X("t:Q", title="video time (s)"), y=alt.Y("name:N", title=None),
                tooltip=["name", "frame", alt.Tooltip("t", format=".2f"), "similarity"]),
                use_container_width=True)
            summ = df.groupby("name").agg(first_seen_s=("t", "min"), last_seen_s=("t", "max"),
                                          detections=("t", "size"), mean_similarity=("similarity", "mean"))
            st.dataframe(summ.round(2), width="stretch")
        else:
            st.info("No faces found in the video.")

# ---------------------------------------------------------- live camera ----
def sample_clip_path() -> Path:
    vpath = Path(tempfile.gettempdir()) / "face_demo_sample.avi"
    if not vpath.exists():
        sample_clip(vpath)
    return vpath


if view == VIEWS[3]:
    from live_faces import live_view
    live_view(engine, sample_clip_path, run_recognition, show_result, enroll)

# ------------------------------------------------------------------ log ----
if view == VIEWS[4]:
    st.subheader("Recognition log (this session)")
    if ss.log:
        log = pd.DataFrame(ss.log)
        c = st.columns(4)
        c[0].metric("Faces logged", len(log))
        c[1].metric("Recognized", int((log.name != UNKNOWN).sum()))
        c[2].metric("Unknown", int((log.name == UNKNOWN).sum()))
        c[3].metric("Distinct people", log.loc[log.name != UNKNOWN, "name"].nunique())
        st.dataframe(log, hide_index=True, width="stretch", height=360)
        st.download_button("Download CSV", log.to_csv(index=False).encode(), "faces_log.csv", "text/csv")
    else:
        st.info("Nothing logged yet.")
    st.caption(f"Every face is also appended to {LOG.where} "
               f"(columns: {', '.join(CSV_FIELDS)})."
               + (" On the hosted app that disk is temporary and is cleared on restart: download the CSV "
                  "to keep it." if ON_SERVER else ""))

# ---------------------------------------------------------- performance ----
if view == VIEWS[5]:
    st.subheader("Where the time goes")
    if ss.perf:
        perf = pd.DataFrame(ss.perf)
        agg = perf[STAGES + ["total_ms"]].describe(percentiles=[0.5, 0.95]).T[["count", "50%", "95%", "max"]]
        st.dataframe(agg.rename(columns={"50%": "p50 ms", "95%": "p95 ms", "max": "max ms"}).round(1),
                     width="stretch")
        st.altair_chart(alt.Chart(perf.reset_index()).mark_point(filled=True).encode(
            x=alt.X("faces:Q", title="faces in image"), y=alt.Y("total_ms:Q", title="latency (ms)"),
            tooltip=["source", "faces", alt.Tooltip("total_ms", format=".1f")]),
            use_container_width=True)
        st.caption("Detection cost depends on image size; embedding cost grows with the number of faces.")
    st.subheader("Benchmark: input resolution vs speed")
    st.caption("Runs the same photo 10× at each detector resolution cap (CPU).")
    if st.button("Run benchmark"):
        img = cv2.imread(str(TEST / "obama_and_biden.jpg"))
        out, keep = [], engine.max_side
        for side in (480, 640, 960, 1280, 2000):
            engine.max_side = side
            engine.recognize(img)                      # warm-up
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                res = engine.recognize(img)
                ts.append((time.perf_counter() - t0) * 1e3)
            out.append({"max side px": side, "median ms": np.median(ts), "photos/s": 1e3 / np.median(ts),
                        "faces found": len(res), "recognized": sum(r.name != UNKNOWN for r in res)})
        engine.max_side = keep
        bdf = pd.DataFrame(out)
        st.dataframe(bdf.round(1), hide_index=True, width="stretch")
        st.altair_chart(alt.Chart(bdf).mark_line(point=True).encode(
            x=alt.X("max side px:Q"), y=alt.Y("median ms:Q"),
            tooltip=list(bdf.columns)), use_container_width=True)
        st.caption(f"Source photo is {img.shape[1]}×{img.shape[0]}. The app uses a 1280 px cap by default.")
