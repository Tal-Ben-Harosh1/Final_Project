"""
app.py - Driver app: reads the fatigue result (Drozy JSON contract) and chooses
the music for the driver.

Run with:
    pip install -r requirements.txt
    streamlit run app.py

The second page in the sidebar ("Paper explorer") shows the data and analysis
of Li, Chen & Zhang (2019) that the music decision is based on.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import fatigue_music as fm
import paper_data as pdata
from audio import make_click_track

SAMPLE_DIR = Path(__file__).parent / "sample_data"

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
    "mean_closure_dur_s": "Mean eyelid closure duration [s]",
    "mean_closed_dur_s": "Mean closed-eye duration [s]",
    "n_microsleeps": "Micro-sleeps (blinks >= 0.5 s)",
}

st.set_page_config(page_title="Driver fatigue and music", page_icon="🚗", layout="wide")
st.title("Driver fatigue and music")
st.caption(
    "Reads the driver's fatigue result (Drozy JSON contract) and chooses the music "
    "using the findings of Li, Chen & Zhang (2019)."
)

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("Input")
    source = st.radio("Data source", ["Sample files (Drozy example)", "Upload my own JSON files"])
    if source.startswith("Sample"):
        app_src = SAMPLE_DIR / "sample_app_output.json"
        cam_src = SAMPLE_DIR / "sample_camera_input.json"
    else:
        app_src = st.file_uploader("App output JSON (fatigue result)", type="json")
        cam_src = st.file_uploader("Camera input JSON (optional)", type="json")

    st.header("Drive")
    minute = st.slider(
        "Minute of the drive", 80, 140, fm.DEFAULT_DRIVE_MINUTE, 5,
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
if app_src is None:
    st.info("Upload the app output JSON in the sidebar, or switch to the sample files.")
    st.stop()

try:
    app_output = fm.validate_app_output(fm.load_json(app_src))
    camera = fm.validate_camera_input(fm.load_json(cam_src)) if cam_src is not None else None
    result = fm.process_app_output(app_output, minute, resolution)
except ValueError as err:
    st.error(f"Could not read the input files: {err}")
    st.stop()

recs = result["recommendations"]
st.subheader(f"Driver: {result['driver_id'] or 'unknown'} - minute {minute} of the drive")

# --------------------------------------------------------------- overview --
overview = pd.DataFrame(
    [
        {
            "window": r["window_id"],
            "fatigue level": LEVEL_NAMES[r["fatigue_level"]],
            "score": r["fatigue_score"],
            "confidence": r["confidence_score"],
            "action": ACTION_NAMES[r["action"]],
            "music": (f"{TEMPO_NAMES[r['condition']]} ({r['bpm']} BPM)" if r["condition"] else "-"),
        }
        for r in recs
    ]
)
st.dataframe(overview, hide_index=True, width="stretch")

# ----------------------------------------------------------- one window ---
st.divider()
ids = [r["window_id"] for r in recs]
chosen = st.selectbox(
    "Window to inspect", ids,
    format_func=lambda i: f"{i} - {LEVEL_NAMES[recs[ids.index(i)]['fatigue_level']]}",
)
rec = recs[ids.index(chosen)]
level = rec["fatigue_level"]
cam_window = fm.find_camera_window(camera, chosen)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**1. Fatigue result**")
    show = {"awake": st.success, "low_fatigue": st.success, "medium_fatigue": st.warning,
            "high_fatigue": st.error, "sleep": st.error}[level]
    show(f"**{LEVEL_NAMES[level]}**")
    st.progress(float(rec["fatigue_score"]), text=f"Fatigue score {rec['fatigue_score']:.2f}")
    st.progress(float(rec["confidence_score"]), text=f"Confidence {rec['confidence_score']:.2f}")
    if rec["triggered_rules"]:
        st.markdown("Triggered rules:")
        st.markdown("\n".join(f"- `{rule}`" for rule in rec["triggered_rules"]))
    else:
        st.markdown("Triggered rules: none")
    r_low, r_high = fm.PAPER_R_RANGE[level]
    r_range = (f"R < {r_high}" if r_low is None
               else f"R >= {r_low}" if r_high is None else f"{r_low} <= R < {r_high}")
    st.caption(f"Same level in the paper's Table 4 ('{fm.PAPER_LABEL[level]}'): {r_range} (EEG).")

with col2:
    st.markdown("**2. Camera metrics**")
    if cam_window is None:
        st.info("No camera input for this window.")
    else:
        metrics = cam_window["eye_metrics"]
        table = pd.DataFrame(
            {"metric": [EYE_METRIC_LABELS[k] for k in fm.EYE_METRIC_KEYS],
             "value": [f"{metrics[k]:g}" for k in fm.EYE_METRIC_KEYS]}
        )
        st.dataframe(table, hide_index=True, width="stretch")
        profile = camera["driver_profile"]
        ratio = fm.blink_duration_ratio(metrics, profile)
        st.caption(
            f"Baseline: eye opening {profile['baseline_eye_opening_mm']} mm, blink "
            f"{profile['baseline_blink_dur_s']} s. Blink duration is {ratio:.2f}x the baseline."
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

# ------------------------------------------------------------ paper effect --
if rec["expected_effect"]:
    st.divider()
    st.markdown(f"**What the paper reports for this tempo at minute {minute}** "
                "(population means of EEG measures, not a prediction for this driver)")
    eff = rec["expected_effect"]
    effect_table = pd.DataFrame(
        [
            {"measure": "Fatigue index R (lower = better)",
             "no music": eff["R"]["no_music"], "with this tempo": eff["R"]["with_music"],
             "change": eff["R"]["change"],
             "level without -> with": f"{eff['R']['level_no_music']} -> {eff['R']['level_with_music']}"},
            {"measure": "Attention SMR [uV] (higher = better)",
             "no music": eff["SMR"]["no_music"], "with this tempo": eff["SMR"]["with_music"],
             "change": eff["SMR"]["change"],
             "level without -> with": f"{eff['SMR']['level_no_music']} -> {eff['SMR']['level_with_music']}"},
        ]
    )
    st.dataframe(effect_table, hide_index=True, width="stretch")
    if resolution == "curve":
        st.caption("These values are estimated from the figures, not taken from a table.")

# ------------------------------------------------------------------ audio --
st.divider()
st.subheader("Music")
if rec["action"] == "stop_and_rest":
    st.error("No music is played. The driver should stop and rest.")
else:
    bpm = st.slider("Tempo (BPM)", 30, 160, rec["bpm"])
    st.audio(make_click_track(bpm, seconds=30), format="audio/wav")
    st.caption(
        f"The paper used remixes at {pdata.TEMPO_ACTUAL_BPM[rec['condition']]} BPM for this "
        "tempo. We do not have the recordings, so this plays a metronome at the chosen BPM "
        "(it reproduces tempo only)."
    )

st.download_button(
    "Download the music recommendations (JSON)",
    data=json.dumps(result, indent=2, ensure_ascii=False),
    file_name="music_recommendation.json",
    mime="application/json",
)

# ----------------------------------------------------------------- notes ---
with st.expander("How the music is chosen"):
    st.markdown(
        "- **Awake / low fatigue:** balanced choice. The tempo with the best combined "
        "rank for fatigue (R) and attention (SMR) in the paper, at this minute of the drive.\n"
        "- **Medium / high fatigue:** the driver is already tired, so the tempo with the "
        "lowest fatigue index R. High fatigue also suggests a break.\n"
        "- **Sleep:** no music. Stop and rest (safety rule, not from the paper).\n"
        "- A confidence below 0.5 is flagged but does not change the decision, "
        "and a sleep result always means stop."
    )
with st.expander("Limitations"):
    st.markdown(
        "- The fatigue level comes from the camera-based fatigue model, but the paper "
        "measured fatigue with EEG. The two scales share the same level names, but they "
        "are different measurements.\n"
        "- The paper's results are population means from 16 drivers aged 20-35 and one "
        "musical piece, in a driving simulator. They are not a prediction for one driver.\n"
        "- The paper only covers minutes 80-140 of a drive, with music starting at minute 80.\n"
        "- The metronome plays the tempo only, not the original music.\n"
        "- The rules that map fatigue levels to a tempo are our design, based on the "
        "paper's means. The safety rules (break, stop) are not from the paper."
    )
