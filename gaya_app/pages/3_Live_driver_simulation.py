"""
3_Live_driver_simulation.py
===========================
Interactive simulator that runs Tal's camera-only fatigue model
(`calculate_driver_fatigue`) and Gaya's music-decision engine live as the user
adjusts the driver's first-minute calibration baseline and current eye metrics.
"""

import json

import streamlit as st

import fatigue_music as fm
import live_fatigue_bridge as bridge

PRESETS = {
    "Alert driver": {
        "baseline_eye_opening_mm": 9.8,
        "baseline_blink_dur_s": 0.28,
        "percent_closed": 0.02,
        "mean_eye_opening_ratio": 0.92,
        "mean_blink_dur_s": 0.27,
        "mean_closure_dur_s": 0.095,
        "mean_closed_dur_s": 0.020,
        "n_microsleeps": 0,
    },
    "Medium fatigue": {
        "baseline_eye_opening_mm": 9.8,
        "baseline_blink_dur_s": 0.28,
        "percent_closed": 0.07,
        "mean_eye_opening_ratio": 0.85,
        "mean_blink_dur_s": 0.36,
        "mean_closure_dur_s": 0.115,
        "mean_closed_dur_s": 0.065,
        "n_microsleeps": 3,
    },
    "Sleep / micro-sleeps": {
        "baseline_eye_opening_mm": 9.8,
        "baseline_blink_dur_s": 0.28,
        "percent_closed": 0.16,
        "mean_eye_opening_ratio": 0.74,
        "mean_blink_dur_s": 0.54,
        "mean_closure_dur_s": 0.145,
        "mean_closed_dur_s": 0.150,
        "n_microsleeps": 11,
    },
}


def _apply_preset(preset_name: str) -> None:
    """Copy a preset's values into Streamlit session state for the sliders."""
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"sim_{key}"] = val


st.set_page_config(page_title="Live driver simulation", page_icon="🎛️", layout="wide")
st.title("Live driver simulation")
st.caption(
    "Adjust the driver's first-minute calibration baseline and current 60-second "
    "camera eye measurements to see the live fatigue level and music decision update."
)

# Initialize slider state once with the Alert driver preset.
if "sim_percent_closed" not in st.session_state:
    _apply_preset("Alert driver")

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("Alert", on_click=_apply_preset, args=("Alert driver",), width="stretch")
    p2.button("Medium", on_click=_apply_preset, args=("Medium fatigue",), width="stretch")
    p3.button("Sleep", on_click=_apply_preset, args=("Sleep / micro-sleeps",), width="stretch")

    st.header("Driver baseline (first minute)")
    base_blink = st.slider(
        "Baseline blink duration [s]",
        min_value=0.15,
        max_value=0.50,
        step=0.01,
        key="sim_baseline_blink_dur_s",
        help="Measured during the first 60 seconds of alert driving and saved per driver.",
    )
    base_opening = st.slider(
        "Baseline eye opening [mm]",
        min_value=6.0,
        max_value=14.0,
        step=0.1,
        key="sim_baseline_eye_opening_mm",
    )

    st.header("Current camera metrics (60 s)")
    percent_closed = st.slider(
        "Fraction of window eyes closed",
        min_value=0.00,
        max_value=0.40,
        step=0.01,
        key="sim_percent_closed",
        help="Mild threshold >= 0.06, severe >= 0.10.",
    )
    mean_eye_opening_ratio = st.slider(
        "Mean eye opening ratio",
        min_value=0.50,
        max_value=1.00,
        step=0.01,
        key="sim_mean_eye_opening_ratio",
        help="Mild threshold <= 0.86, severe <= 0.82.",
    )
    mean_blink_dur_s = st.slider(
        "Mean blink duration [s]",
        min_value=0.15,
        max_value=0.80,
        step=0.01,
        key="sim_mean_blink_dur_s",
        help="Mild threshold >= 0.35 s, severe >= 0.45 s.",
    )
    mean_closure_dur_s = st.slider(
        "Mean eyelid closure duration [s]",
        min_value=0.05,
        max_value=0.25,
        step=0.005,
        key="sim_mean_closure_dur_s",
        help="Mild threshold >= 0.11 s, severe >= 0.125 s.",
    )
    mean_closed_dur_s = st.slider(
        "Mean closed-eye duration [s]",
        min_value=0.00,
        max_value=0.30,
        step=0.005,
        key="sim_mean_closed_dur_s",
        help="Mild threshold >= 0.045 s, severe >= 0.095 s.",
    )
    n_microsleeps = st.slider(
        "Micro-sleeps (blinks >= 0.5 s)",
        min_value=0,
        max_value=20,
        step=1,
        key="sim_n_microsleeps",
        help="Mild threshold >= 3, severe >= 6.",
    )

    st.header("Drive")
    minute = st.slider(
        "Minute of the drive",
        80,
        140,
        fm.DEFAULT_DRIVE_MINUTE,
        5,
        key="sim_drive_minute",
    )
    resolution_label = st.radio(
        "Data resolution",
        ["Period averages (Tables 2-3)", "5-minute values (read from Figures 3-7)"],
        key="sim_resolution",
    )
resolution = "curve" if resolution_label.startswith("5-minute") else "period"

# ----------------------------------------------------------- live compute --
driver_profile = {
    "baseline_eye_opening_mm": float(base_opening),
    "baseline_blink_dur_s": float(base_blink),
}
eye_metrics = {
    "percent_closed": float(percent_closed),
    "mean_eye_opening_ratio": float(mean_eye_opening_ratio),
    "mean_blink_dur_s": float(mean_blink_dur_s),
    "mean_closure_dur_s": float(mean_closure_dur_s),
    "mean_closed_dur_s": float(mean_closed_dur_s),
    "n_microsleeps": int(n_microsleeps),
}

camera_data, app_output, music_result = bridge.run_live_snapshot(
    eye_metrics=eye_metrics,
    driver_profile=driver_profile,
    drive_minute=minute,
    resolution=resolution,
)
rec = music_result["recommendations"][0]

st.subheader(
    f"Current driver status: {bridge.LEVEL_NAMES[rec['fatigue_level']]} "
    f"(minute {minute} of the drive)"
)

bridge.render_window_decision(
    rec=rec,
    eye_metrics=eye_metrics,
    driver_profile=driver_profile,
    minute=minute,
    resolution=resolution,
    audio_key_prefix="live_sim",
)

# -------------------------------------------------------------- JSON view --
with st.expander("Live JSON payloads (camera input & app output)"):
    j1, j2 = st.columns(2)
    with j1:
        st.markdown("**Camera input JSON**")
        st.json(camera_data)
    with j2:
        st.markdown("**Computed app output JSON**")
        st.json(app_output)

dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "Download live app output (JSON)",
        data=json.dumps(app_output, indent=2, ensure_ascii=False),
        file_name="live_app_output.json",
        mime="application/json",
    )
with dl2:
    st.download_button(
        "Download live music recommendation (JSON)",
        data=json.dumps(music_result, indent=2, ensure_ascii=False),
        file_name="live_music_recommendation.json",
        mime="application/json",
    )
