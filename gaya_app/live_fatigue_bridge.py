"""
live_fatigue_bridge.py
======================
Connects Tal's standalone camera-only fatigue algorithm
(`tal_drozy_analysis/app_fatigue_algorithm.py`) to Gaya's music-decision app
(`gaya_app/fatigue_music.py`).

Data flow
---------
    camera input (JSON or live sliders)
        --(calculate_driver_fatigue)--> app output contract
        --(fatigue_music.process_app_output)--> music recommendation + UI
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow importing `tal_drozy_analysis` from the sibling folder in the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fatigue_music as fm
import paper_data as pdata
from audio import make_click_track
from tal_drozy_analysis.app_fatigue_algorithm import (
    EYE_THRESHOLDS,
    FATIGUE_5LEVEL_SCALE,
    calculate_driver_fatigue,
)

LEVEL_NAMES = {
    "awake": "Awake",
    "low_fatigue": "Low fatigue",
    "medium_fatigue": "Medium fatigue",
    "high_fatigue": "High fatigue",
    "sleep": "Sleep",
}
TEMPO_NAMES = {"slow": "Slow tempo", "medium": "Medium tempo", "fast": "Fast tempo"}
ACTION_NAMES = {
    "play_music": "Play music",
    "play_music_and_suggest_break": "Play music and suggest a break",
    "stop_and_rest": "Stop and rest",
}
EYE_METRIC_LABELS = {
    "percent_closed": "Fraction of window with eyes mostly closed",
    "mean_eye_opening_ratio": "Mean eye opening (relative to baseline)",
    "mean_blink_dur_s": "Mean blink duration [s]",
    "blink_dur_ratio": "Blink duration vs driver baseline [x]",
    "mean_closure_dur_s": "Mean eyelid closure duration [s]",
    "mean_closed_dur_s": "Mean closed-eye duration [s]",
    "n_microsleeps": "Micro-sleeps (blinks >= 0.5 s)",
}


def run_fatigue_on_camera(camera_data: dict) -> dict:
    """Compute a contract-valid `app_output` live from a `camera_input` dict."""
    fm.validate_camera_input(camera_data)
    profile = camera_data["driver_profile"]

    results = []
    for window in camera_data["windows"]:
        decision = calculate_driver_fatigue(window["eye_metrics"], profile)
        results.append(
            {
                "window_id": window["window_id"],
                "window_duration_s": window.get("window_duration_s", 60.0),
                **decision,
            }
        )

    app_output = {
        "driver_id": camera_data.get("driver_id", "live_driver"),
        "fatigue_scale": list(FATIGUE_5LEVEL_SCALE),
        "results": results,
    }
    return fm.validate_app_output(app_output)


def run_live_snapshot(
    eye_metrics: dict,
    driver_profile: dict,
    drive_minute: float,
    resolution: str = "period",
    driver_id: str = "live_driver",
    window_id: str = "live_now",
) -> tuple[dict, dict, dict]:
    """Run the full pipeline (camera -> fatigue -> music) on one live snapshot."""
    camera_data = {
        "driver_id": driver_id,
        "driver_profile": dict(driver_profile),
        "windows": [
            {
                "window_id": window_id,
                "window_duration_s": 60.0,
                "eye_metrics": dict(eye_metrics),
            }
        ],
    }
    app_output = run_fatigue_on_camera(camera_data)
    music_result = fm.process_app_output(app_output, drive_minute, resolution)
    return camera_data, app_output, music_result


def build_threshold_table(eye_metrics: dict, driver_profile: dict) -> pd.DataFrame:
    """Compare all 7 live eye metrics against the DROZY mild/severe thresholds."""
    full_metrics = dict(eye_metrics)
    full_metrics["blink_dur_ratio"] = fm.blink_duration_ratio(eye_metrics, driver_profile)

    rows = []
    for key, rule in EYE_THRESHOLDS.items():
        val = float(full_metrics[key])
        if rule["direction"] == "high":
            status = (
                "Severe" if val >= rule["severe"]
                else "Mild" if val >= rule["mild"]
                else "OK"
            )
            mild_str = f">= {rule['mild']:g}"
            severe_str = f">= {rule['severe']:g}"
        else:
            status = (
                "Severe" if val <= rule["severe"]
                else "Mild" if val <= rule["mild"]
                else "OK"
            )
            mild_str = f"<= {rule['mild']:g}"
            severe_str = f"<= {rule['severe']:g}"

        rows.append(
            {
                "Metric": EYE_METRIC_LABELS[key],
                "Value": f"{val:.3g}",
                "Mild": mild_str,
                "Severe": severe_str,
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


def render_window_decision(
    rec: dict,
    eye_metrics: dict,
    driver_profile: dict,
    minute: float,
    resolution: str,
    audio_key_prefix: str,
) -> None:
    """Render the 3-column fatigue + camera + music view, paper effect, and audio."""
    level = rec["fatigue_level"]
    col1, col2, col3 = st.columns([1.0, 1.3, 1.1])

    with col1:
        st.markdown("**1. Live fatigue result**")
        show = {
            "awake": st.success,
            "low_fatigue": st.success,
            "medium_fatigue": st.warning,
            "high_fatigue": st.error,
            "sleep": st.error,
        }[level]
        show(f"**{LEVEL_NAMES[level]}**")
        st.progress(float(rec["fatigue_score"]), text=f"Fatigue score {rec['fatigue_score']:.2f}")
        st.progress(float(rec["confidence_score"]), text=f"Confidence {rec['confidence_score']:.2f}")
        if rec["triggered_rules"]:
            st.markdown("Triggered rules:")
            st.markdown("\n".join(f"- `{rule}`" for rule in rec["triggered_rules"]))
        else:
            st.markdown("Triggered rules: none")
        r_low, r_high = fm.PAPER_R_RANGE[level]
        r_range = (
            f"R < {r_high}" if r_low is None
            else f"R >= {r_low}" if r_high is None
            else f"{r_low} <= R < {r_high}"
        )
        st.caption(
            f"Same level in the paper's Table 4 ('{fm.PAPER_LABEL[level]}'): {r_range} (EEG)."
        )

    with col2:
        st.markdown("**2. Camera metrics vs DROZY thresholds**")
        st.dataframe(
            build_threshold_table(eye_metrics, driver_profile),
            hide_index=True,
            width="stretch",
        )
        ratio = fm.blink_duration_ratio(eye_metrics, driver_profile)
        st.caption(
            f"Driver baseline: eye opening {driver_profile['baseline_eye_opening_mm']:g} mm, "
            f"blink {driver_profile['baseline_blink_dur_s']:g} s. "
            f"Current blink duration is {ratio:.2f}x the baseline."
        )

    with col3:
        st.markdown("**3. Music decision**")
        if rec["action"] == "stop_and_rest":
            st.error(f"**{ACTION_NAMES[rec['action']]}**")
        elif rec["action"] == "play_music_and_suggest_break":
            st.warning(f"**{ACTION_NAMES[rec['action']]}**")
        else:
            st.success(f"**{ACTION_NAMES[rec['action']]}**")
        if rec["condition"]:
            st.metric("Tempo", TEMPO_NAMES[rec["condition"]], f"{rec['bpm']} BPM", delta_color="off")
        st.write(rec["reason"])
        for note in rec["notes"]:
            st.caption(f"- {note}")

    if rec["expected_effect"]:
        st.divider()
        st.markdown(
            f"**What the paper reports for this tempo at minute {minute}** "
            "(population means of EEG measures, not a prediction for this driver)"
        )
        eff = rec["expected_effect"]
        effect_table = pd.DataFrame(
            [
                {
                    "measure": "Fatigue index R (lower = better)",
                    "no music": eff["R"]["no_music"],
                    "with this tempo": eff["R"]["with_music"],
                    "change": eff["R"]["change"],
                    "level without -> with": f"{eff['R']['level_no_music']} -> {eff['R']['level_with_music']}",
                },
                {
                    "measure": "Attention SMR [uV] (higher = better)",
                    "no music": eff["SMR"]["no_music"],
                    "with this tempo": eff["SMR"]["with_music"],
                    "change": eff["SMR"]["change"],
                    "level without -> with": f"{eff['SMR']['level_no_music']} -> {eff['SMR']['level_with_music']}",
                },
            ]
        )
        st.dataframe(effect_table, hide_index=True, width="stretch")
        if resolution == "curve":
            st.caption("These values are estimated from the figures, not taken from a table.")

    st.divider()
    st.subheader("Music")
    if rec["action"] == "stop_and_rest":
        st.error("No music is played. The driver should stop and rest.")
    else:
        bpm = st.slider(
            "Tempo (BPM)",
            30,
            160,
            rec["bpm"],
            key=f"{audio_key_prefix}_bpm_{rec['condition']}_{rec['bpm']}",
        )
        st.audio(make_click_track(bpm, seconds=30), format="audio/wav")
        st.caption(
            f"The paper used remixes at {pdata.TEMPO_ACTUAL_BPM[rec['condition']]} BPM for this "
            "tempo. We do not have the recordings, so this plays a metronome at the chosen BPM "
            "(it reproduces tempo only)."
        )
