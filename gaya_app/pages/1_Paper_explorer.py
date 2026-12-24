"""
app.py - Streamlit interface for the music-tempo / driving-fatigue project.

Run with:
    pip install streamlit pandas numpy
    streamlit run app.py

Data and classification logic come from paper_data.py (Li et al., 2019).
"""

import pandas as pd
import streamlit as st

import paper_data as pdata
from audio import make_click_track

LABELS = {
    "none": "No music",
    "slow": "Slow tempo",
    "medium": "Medium tempo",
    "fast": "Fast tempo",
}

st.set_page_config(page_title="Music tempo & driving", page_icon="🚗", layout="wide")
st.title("Music tempo and long-distance driving")
st.caption(
    "Based on Li, Chen & Zhang (2019), i-Perception 10(4). "
    "Values are the paper's reported means; 16 drivers, one musical piece."
)

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("Settings")
    minute = st.slider(
        "Minute of the drive", min_value=80, max_value=140, value=110, step=5,
        help="The paper covers minutes 80-140 (music started at minute 80).",
    )
    condition = st.radio(
        "Music condition", pdata.CONDITIONS, index=2, format_func=LABELS.get
    )
    resolution_label = st.radio(
        "Data resolution",
        ["Period averages (Tables 2-3)", "5-minute values (read from Figures 3-7)"],
        help="Tables are exact. The 5-minute values were read off the graphs, "
             "so they are estimates.",
    )
resolution = "curve" if resolution_label.startswith("5-minute") else "period"

period = pdata.period_for_minute(minute)
st.subheader(
    f"Minute {minute} - period {period} "
    f"({pdata.PERIODS[period][0]}-{pdata.PERIODS[period][1]} min)"
)

# ---------------------------------------------------------- selected stats --
r_val = pdata.value_at("R", condition, minute, resolution)
smr_val = pdata.value_at("SMR", condition, minute, resolution)
sac_val = pdata.value_at("saccade", condition, minute, resolution)
if resolution == "curve":
    st.caption("Showing estimated 5-minute values read from the paper's figures.")

c1, c2, c3 = st.columns(3)
c1.metric(
    "Fatigue index R (lower = better)",
    f"{r_val:.2f}",
    f"{pdata.delta_at('R', condition, minute, resolution):+.2f} vs no music",
    delta_color="inverse",
)
c1.write(f"Level: **{pdata.classify_fatigue(r_val)}**")
c2.metric(
    "Attention SMR [uV] (higher = better)",
    f"{smr_val:.2f}",
    f"{pdata.delta_at('SMR', condition, minute, resolution):+.2f} vs no music",
)
c2.write(f"Level: **{pdata.classify_attention(smr_val)}**")
c3.metric(
    "Saccade speed [deg/s] (higher = better)",
    f"{sac_val:.2f}",
    f"{pdata.delta_at('saccade', condition, minute, resolution):+.2f} vs no music",
)

# ----------------------------------------------------------------- charts --
st.divider()
left, right = st.columns(2)

with left:
    st.markdown(f"**Fatigue index R by condition** (minute {minute})")
    st.bar_chart(
        pd.Series({c: pdata.value_at("R", c, minute, resolution) for c in pdata.CONDITIONS})
    )

with right:
    st.markdown(f"**Attention SMR by condition** (minute {minute})")
    st.bar_chart(
        pd.Series({c: pdata.value_at("SMR", c, minute, resolution) for c in pdata.CONDITIONS})
    )

st.markdown("**Change over the drive** (5-minute values, selected metric)")
metric = st.selectbox(
    "Metric", list(pdata.METRICS), format_func=lambda m: f"{m} - {pdata.METRICS[m][0]}"
)
curve_df = pdata.get_curve_dataframe()
trend = (
    curve_df[curve_df.metric == metric]
    .pivot(index="bin", columns="condition", values="value")
    .reindex(pdata.CURVE_LABELS)[list(pdata.CONDITIONS)]
)
st.line_chart(trend)
st.caption(
    "Curves are estimated by reading Figures 3-7 (about +-1-2% of the axis range). "
    "Their period means match the paper's tables within a small tolerance "
    "(checked in paper_data.run_sanity_checks)."
)

# ---------------------------------------------------------- recommendation --
st.divider()
st.subheader("Which tempo is best at this point of the drive?")
ranking = pd.DataFrame(pdata.recommend_tempo(minute, resolution=resolution))
ranking["condition"] = ranking["condition"].map(LABELS)
st.dataframe(
    ranking[
        ["condition", "fatigue_rank", "attention_rank", "score",
         "fatigue_level", "attention_level"]
    ],
    hide_index=True,
    width="stretch",
)
best = ranking.iloc[0]["condition"]
st.success(f"Best combined rank at minute {minute}: **{best}**")
st.caption(
    "Score = average of the fatigue rank (R) and the attention rank (SMR); "
    "1 is best. Derived from the paper's means only."
)

# ------------------------------------------------------------------- music --
st.divider()
st.subheader("Play the tempo")
if condition == "none":
    st.info("The 'No music' condition has no audio.")
else:
    default_bpm = int(round(pdata.TEMPO_ACTUAL_BPM[condition]))
    bpm = st.slider("Tempo (BPM)", 30, 160, default_bpm)
    st.audio(make_click_track(bpm, seconds=30), format="audio/wav")
    st.caption(
        f"The paper used remixes at {pdata.TEMPO_ACTUAL_BPM[condition]} BPM for "
        f"this condition. We do not have the recordings, so this plays a "
        f"metronome at the chosen BPM - it reproduces tempo only."
    )

# ---------------------------------------------------------------- simulate --
with st.expander("Simulate 16 synthetic drivers (not real data)"):
    sim_metric = st.selectbox("Simulated metric", ["R", "SMR", "saccade"], key="sim")
    seed = st.number_input("Random seed", value=0, step=1)
    sim = pdata.simulate_subjects(sim_metric, condition, period, seed=int(seed))
    st.bar_chart(pd.Series(sim, name=sim_metric))
    st.caption(
        "Samples drawn from Normal(mean, SD) of the paper's summary statistics. "
        "Normality is an assumption; the paper reports no raw data."
    )

# ------------------------------------------------------------- limitations --
with st.expander("Limitations"):
    st.markdown(
        "- 16 drivers aged 20-35; one musical piece (a Chinese classical piece).\n"
        "- Music was played only after 80 minutes of silent driving.\n"
        "- Only means and SDs are available, so tests cannot be re-run.\n"
        "- In Table 3 the no-music horizontal and vertical search values are an "
        "exact mirror of each other, which is suspicious (the figures do agree "
        "with the means).\n"
        "- The 5-minute values are estimated by reading graphs, not taken from a table.\n"
        "- The metronome here reproduces tempo only, not the original music."
    )
