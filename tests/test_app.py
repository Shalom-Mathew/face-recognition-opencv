"""Headless UI test of app.py with Streamlit's AppTest (clicks every main button).

Run:  venv\\Scripts\\python.exe tests\\test_app.py
"""
import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    btn(at, "Load 5 sample people").click().run()
    assert not at.exception, at.exception
    assert any("5** people" in m.value or "5 people" in m.value for m in at.sidebar.markdown), \
        [m.value for m in at.sidebar.markdown]

    at.radio(key="view").set_value("Photos").run()
    btn(at, "Run recognition").click().run()
    assert not at.exception, at.exception
    ok = [s.value for s in at.success]
    assert any("5 face(s)" in v for v in ok), ok          # obama_and_biden (3) + kit_with_rose (2)
    names = set()
    for df in at.dataframe:
        if "name" in df.value.columns:
            names |= set(df.value["name"])
    assert {"obama", "biden", "kit_harington", "rose_leslie", "Unknown"} <= names, names

    at.radio(key="view").set_value("Video").run()
    btn(at, "Process video").click().run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Frames analysed"] == "30 / 150", metrics     # 6 photos x 25 frames, every 5th
    summ = [df.value for df in at.dataframe if "first_seen_s" in df.value.columns][0]
    assert set(summ.index) >= {"obama", "biden", "kit_harington", "rose_leslie", "alex_lacamoire"}, summ

    at.radio(key="view").set_value("Performance").run()
    btn(at, "Run benchmark").click().run()
    assert not at.exception, at.exception
    bench = [df.value for df in at.dataframe if "max side px" in df.value.columns][0]
    assert len(bench) == 5 and (bench["recognized"] >= 2).all(), bench
    print(bench.round(1).to_string(index=False))
    at.radio(key="view").set_value("CSV log").run()
    log_metrics = {m.label: m.value for m in at.metric}
    print("CSV log metrics:", {k: log_metrics[k] for k in ("Faces logged", "Recognized", "Unknown")})


if __name__ == "__main__":
    test_app_flow()
    print("PASS test_app_flow")
