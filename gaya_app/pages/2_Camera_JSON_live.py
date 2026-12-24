"""
2_Camera_JSON_live.py
=====================
Streamlit page that computes driver fatigue LIVE from a camera input JSON file
using Tal's standalone camera-only model (`calculate_driver_fatigue`) and feeds
the computed result directly into Gaya's music-decision engine.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import fatigue_music as fm
import live_fatigue_bridge as bridge

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

st.set_page_config(page_title="Camera JSON (live calculation)", page_icon="📷", layout="wide")
st.title("Camera JSON - Live fatigue calculation")
st.caption(
    "Takes ONLY a camera input JSON, computes the driver's 5-level fatigue live "
    "using the pre-trained DROZY camera model (`calculate_driver_fatigue`), and "
    "selects the matching music intervention."
)

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("Camera input")
    source = st.radio(
        "Data source",
        ["Sample camera input (Drozy example)", "Upload my own camera JSON"],
    )
    if source.startswith("Sample"):
        cam_src = SAMPLE_DIR / "sample_camera_input.json"
    else:
        cam_src = st.file_uploader("Camera input JSON", type="json")

    st.header("Drive")
    minute = st.slider(
        "Minute of the drive",
        80,
        140,
        fm.DEFAULT_DRIVE_MINUTE,
        5,
        help="The paper covers minutes 80-140. The best tempo depends on how long "
             "the driver has been driving.",
    )
    resolution_label = st.radio(
        "Data resolution",
        ["Period averages (Tables 2-3)", "5-minute values (read from Figures 3-7)"],
        help="Tables are exact. The 5-minute values were read off the graphs, so "
             "they are estimates.",
    )
resolution = "curve" if resolution_label.startswith("5-minute") else "period"

# ---------------------------------------------------------------- loading --
if cam_src is None:
    st.info("Upload a camera input JSON in the sidebar, or switch to the sample file.")
    st.stop()

try:
    camera = fm.validate_camera_input(fm.load_json(cam_src))
    app_output = bridge.run_fatigue_on_camera(camera)
    result = fm.process_app_output(app_output, minute, resolution)
except ValueError as err:
    st.error(f"Could not process the camera input JSON: {err}")
    st.stop()

recs = result["recommendations"]
st.subheader(f"Driver: {result['driver_id'] or 'unknown'} - minute {minute} of the drive")

# --------------------------------------------------------------- overview --
overview = pd.DataFrame(
    [
        {
            "window": r["window_id"],
            "fatigue level": bridge.LEVEL_NAMES[r["fatigue_level"]],
            "score": r["fatigue_score"],
            "confidence": r["confidence_score"],
            "action": bridge.ACTION_NAMES[r["action"]],
            "music": (
                f"{bridge.TEMPO_NAMES[r['condition']]} ({r['bpm']} BPM)"
                if r["condition"]
                else "-"
            ),
        }
        for r in recs
    ]
)
st.dataframe(overview, hide_index=True, width="stretch")

# ----------------------------------------------------------- one window ---
st.divider()
ids = [r["window_id"] for r in recs]
chosen = st.selectbox(
    "Window to inspect",
    ids,
    format_func=lambda i: f"{i} - {bridge.LEVEL_NAMES[recs[ids.index(i)]['fatigue_level']]}",
)
rec = recs[ids.index(chosen)]
cam_window = fm.find_camera_window(camera, chosen)

bridge.render_window_decision(
    rec=rec,
    eye_metrics=cam_window["eye_metrics"],
    driver_profile=camera["driver_profile"],
    minute=minute,
    resolution=resolution,
    audio_key_prefix=f"cam_json_{chosen}",
)

# -------------------------------------------------------------- downloads --
dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "Download computed fatigue output (JSON)",
        data=json.dumps(app_output, indent=2, ensure_ascii=False),
        file_name="computed_app_output.json",
        mime="application/json",
    )
with dl2:
    st.download_button(
        "Download music recommendations (JSON)",
        data=json.dumps(result, indent=2, ensure_ascii=False),
        file_name="music_recommendation.json",
        mime="application/json",
    )
