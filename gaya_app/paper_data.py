"""
paper_data.py
=============
Data and helper functions based on:

    Li, R., Chen, Y. V., & Zhang, L. (2019). Effect of music tempo on
    long-distance driving: Which tempo is the most effective at reducing
    fatigue? i-Perception, 10(4), 1-19. doi:10.1177/2041669519861982

The paper reports only means and standard deviations (no raw per-subject data),
so everything here is built from Tables 2-5 of the paper.

Usage (from another file in the same folder):

    import paper_data as pdata

    pdata.get_mean("R", "medium", 2)            # 1.25
    pdata.classify_fatigue(1.19)                 # "low fatigue"
    df = pdata.get_dataframe()                   # pandas DataFrame
    pdata.recommend_tempo(driving_minutes=120)   # ranking of tempos

Run this file directly to execute the sanity checks:

    python paper_data.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------

N_SUBJECTS = 16  # 8 males, 8 females, ages 20-35

CONDITIONS = ("none", "slow", "medium", "fast")

# Tempo ranges defined in the paper (BPM) and the actual remixes used (Table 1)
TEMPO_RANGE_BPM = {
    "slow": (40, 70),
    "medium": (85, 110),
    "fast": (120, None),  # > 120
}
TEMPO_ACTUAL_BPM = {"slow": 42.6, "medium": 91.7, "fast": 122.1}

# Period 1 = minutes 80-110, Period 2 = minutes 110-140 of the drive.
# The first 80 minutes were always driven without music.
PERIODS = {1: (80, 110), 2: (110, 140)}

# Metrics: name -> (description, direction)
# direction: "lower_is_better" or "higher_is_better" (regarding fatigue/attention)
METRICS = {
    "R": ("EEG fatigue index (alpha+theta)/beta", "lower_is_better"),
    "saccade": ("Mean saccade speed [deg/s]", "higher_is_better"),
    "SMR": ("Sensorimotor rhythm amplitude [uV] (attention)", "higher_is_better"),
    # For the visual search ranges, the paper argues that a *smaller change*
    # over time means more stable attention, so there is no simple direction.
    "h_search": ("Horizontal visual search range", "stability"),
    "v_search": ("Vertical visual search range", "stability"),
}


@dataclass(frozen=True)
class Stat:
    """Mean and standard deviation as reported in the paper."""

    mean: float
    sd: float | None = None  # None where the paper does not report an SD


# ---------------------------------------------------------------------------
# Data: DATA[metric][condition][period] -> Stat
# Sources: Table 2 (R, saccade) and Table 3 (SMR, visual search).
# ---------------------------------------------------------------------------

DATA: dict[str, dict[str, dict[int, Stat]]] = {
    "R": {
        "none":   {1: Stat(1.18, 0.02), 2: Stat(1.28, 0.04)},
        "slow":   {1: Stat(1.14, 0.03), 2: Stat(1.33, 0.05)},
        "medium": {1: Stat(1.09, 0.04), 2: Stat(1.25, 0.03)},
        "fast":   {1: Stat(1.05, 0.03), 2: Stat(1.19, 0.03)},
    },
    "saccade": {
        "none":   {1: Stat(38.12, 1.60), 2: Stat(31.27, 2.90)},
        "slow":   {1: Stat(39.75, 1.33), 2: Stat(27.87, 4.86)},
        "medium": {1: Stat(42.93, 1.75), 2: Stat(34.23, 4.62)},
        "fast":   {1: Stat(46.53, 3.24), 2: Stat(44.02, 2.62)},
    },
    "SMR": {
        "none":   {1: Stat(12.88, 2.29), 2: Stat(9.47, 0.69)},
        "slow":   {1: Stat(16.25, 0.63), 2: Stat(8.82, 2.60)},
        "medium": {1: Stat(15.50, 1.05), 2: Stat(11.05, 1.46)},
        "fast":   {1: Stat(12.32, 3.39), 2: Stat(8.00, 0.56)},
    },
    # NOTE: In Table 3, the "no music" row has horizontal and vertical values
    # that are an exact mirror of each other (18.8 +-2.12 / 29.18 +-3.50),
    # including the SDs. This is suspicious, but Figures 6-7 (read in CURVES
    # below) agree with these means, so the means are probably correct.
    "h_search": {
        "none":   {1: Stat(18.80, 2.12), 2: Stat(29.18, 3.50)},
        "slow":   {1: Stat(16.89, 1.62), 2: Stat(31.45, 5.67)},
        "medium": {1: Stat(16.50, 0.49), 2: Stat(22.18, 3.60)},
        "fast":   {1: Stat(26.33, 2.33), 2: Stat(34.25, 2.45)},
    },
    "v_search": {
        "none":   {1: Stat(29.18, 3.50), 2: Stat(18.80, 2.12)},
        "slow":   {1: Stat(30.65, 3.27), 2: Stat(16.58, 3.95)},
        "medium": {1: Stat(31.73, 1.09), 2: Stat(24.42, 2.72)},
        "fast":   {1: Stat(24.25, 2.45), 2: Stat(16.36, 2.28)},
    },
}

# ---------------------------------------------------------------------------
# 5-minute curves (Figures 3-7) - ESTIMATED BY READING THE FIGURES
# ---------------------------------------------------------------------------
# The paper gives these curves only as graphs. The values below were read off
# the figures (precision roughly +-1-2% of each axis range), NOT taken from a
# table. As a validation, the mean of the six 5-minute values inside each
# period is compared with the period means of Tables 2-3 in run_sanity_checks.
#
# 13 bins: 75-80, 80-85, ..., 135-140 minutes. Music starts at minute 80
# (bin 75-80 is before the music, a 5-minute recording warm-up).

CURVE_START = 75
CURVE_STEP = 5
CURVE_LABELS = [
    f"{CURVE_START + i * CURVE_STEP}-{CURVE_START + (i + 1) * CURVE_STEP}"
    for i in range(13)
]

CURVES: dict[str, dict[str, list[float]]] = {
    # Figure 3 - R value
    "R": {
        "none":   [1.12, 1.17, 1.23, 1.19, 1.20, 1.19, 1.20, 1.19, 1.23, 1.27, 1.29, 1.26, 1.32],
        "slow":   [1.08, 1.10, 1.11, 1.13, 1.13, 1.15, 1.18, 1.24, 1.31, 1.34, 1.35, 1.35, 1.37],
        "medium": [1.11, 1.06, 1.05, 1.09, 1.11, 1.09, 1.17, 1.26, 1.22, 1.23, 1.30, 1.28, 1.27],
        "fast":   [1.14, 1.05, 1.02, 1.05, 1.02, 1.00, 1.05, 1.15, 1.14, 1.17, 1.22, 1.22, 1.21],
    },
    # Figure 4 - mean saccade speed
    "saccade": {
        "none":   [40.0, 39.9, 39.5, 39.0, 38.0, 36.6, 36.3, 35.3, 33.5, 32.7, 31.0, 28.5, 27.7],
        "slow":   [40.5, 40.4, 40.5, 41.4, 40.0, 39.0, 37.5, 35.0, 31.5, 29.0, 26.2, 24.3, 22.1],
        "medium": [39.7, 40.3, 42.2, 44.4, 45.1, 42.9, 42.1, 39.9, 38.1, 36.0, 32.8, 29.6, 28.6],
        "fast":   [40.3, 41.5, 44.2, 46.1, 49.5, 50.0, 48.0, 47.1, 46.2, 45.0, 44.1, 41.9, 40.1],
    },
    # Figure 5 - SMR amplitude
    "SMR": {
        "none":   [16.8, 16.1, 15.1, 12.4, 12.0, 11.4, 10.1, 10.6, 10.0, 9.3, 9.1, 8.8, 9.0],
        "slow":   [16.7, 16.5, 16.8, 16.5, 15.4, 16.8, 15.5, 13.0, 11.1, 8.8, 7.6, 6.8, 6.5],
        "medium": [16.9, 14.9, 16.8, 15.9, 15.9, 14.9, 13.9, 13.1, 12.4, 11.5, 10.0, 9.6, 9.8],
        "fast":   [17.2, 17.0, 15.0, 13.2, 11.2, 9.2, 8.2, 8.4, 8.0, 7.8, 7.0, 7.8, 7.0],
    },
    # Figure 6 - horizontal search range
    "h_search": {
        "none":   [15.6, 16.0, 17.2, 18.1, 19.2, 20.7, 21.9, 24.5, 27.1, 28.1, 31.2, 32.6, 32.3],
        "slow":   [15.6, 15.9, 16.2, 15.7, 16.4, 17.2, 19.5, 23.6, 26.5, 29.9, 34.3, 36.1, 36.8],
        "medium": [17.0, 17.0, 17.3, 15.6, 16.1, 15.9, 17.2, 17.4, 19.0, 20.6, 23.1, 25.1, 27.0],
        "fast":   [15.6, 22.8, 24.4, 26.4, 27.6, 28.4, 29.0, 31.3, 32.4, 34.1, 35.5, 36.8, 37.2],
    },
    # Figure 7 - vertical search range
    "v_search": {
        "none":   [34.5, 33.2, 32.5, 31.4, 28.8, 26.8, 24.3, 21.8, 20.5, 19.3, 18.6, 17.6, 16.4],
        "slow":   [34.4, 34.1, 33.2, 32.8, 31.1, 28.3, 25.4, 22.9, 19.4, 16.5, 15.3, 13.2, 12.1],
        "medium": [32.7, 32.0, 33.1, 32.6, 32.0, 31.3, 30.2, 28.9, 26.8, 25.1, 24.0, 22.3, 20.9],
        "fast":   [33.9, 27.5, 27.0, 25.5, 23.8, 22.6, 21.4, 19.2, 18.6, 17.4, 15.8, 14.1, 12.8],
    },
}

# Bin indices that belong to each period: period 1 = bins 80-85..105-110,
# period 2 = bins 110-115..135-140.
CURVE_PERIOD_BINS = {1: range(1, 7), 2: range(7, 13)}


# ---------------------------------------------------------------------------
# Classification thresholds (Table 4 - fatigue by R, Table 5 - attention by SMR)
# ---------------------------------------------------------------------------

# (upper bound exclusive, label)
_FATIGUE_BINS = [
    (1.15, "conscious"),
    (1.25, "low fatigue"),
    (1.35, "middle fatigue"),
    (1.45, "high fatigue"),
]
_FATIGUE_LAST = "sleep"

_ATTENTION_BINS = [
    (10.0, "inattention"),
    (15.0, "low attention"),
    (20.0, "middle attention"),
]
_ATTENTION_LAST = "high attention"


def classify_fatigue(r_value: float) -> str:
    """Return the fatigue level for an EEG R value (Table 4 of the paper).

    R < 1.15 conscious; 1.15 <= R < 1.25 low; 1.25 <= R < 1.35 middle;
    1.35 <= R < 1.45 high; R >= 1.45 sleep.
    """
    for upper, label in _FATIGUE_BINS:
        if r_value < upper:
            return label
    return _FATIGUE_LAST


def classify_attention(smr: float) -> str:
    """Return the attention level for an SMR amplitude in uV (Table 5).

    SMR < 10 inattention; 10 <= SMR < 15 low; 15 <= SMR < 20 middle;
    SMR >= 20 high.
    """
    for upper, label in _ATTENTION_BINS:
        if smr < upper:
            return label
    return _ATTENTION_LAST


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

def _check(metric: str, condition: str, period: int) -> None:
    if metric not in DATA:
        raise KeyError(f"Unknown metric {metric!r}. Options: {list(DATA)}")
    if condition not in CONDITIONS:
        raise KeyError(f"Unknown condition {condition!r}. Options: {CONDITIONS}")
    if period not in PERIODS:
        raise KeyError(f"Unknown period {period!r}. Options: {list(PERIODS)}")


def get_stat(metric: str, condition: str, period: int) -> Stat:
    """Return the Stat (mean, sd) for a metric/condition/period."""
    _check(metric, condition, period)
    return DATA[metric][condition][period]


def get_mean(metric: str, condition: str, period: int) -> float:
    """Return the reported mean."""
    return get_stat(metric, condition, period).mean


def get_sd(metric: str, condition: str, period: int) -> float | None:
    """Return the reported standard deviation."""
    return get_stat(metric, condition, period).sd


def period_for_minute(minute: float) -> int | None:
    """Map a minute of the drive to a period (1 or 2); None if outside 80-140."""
    for p, (start, end) in PERIODS.items():
        if start <= minute < end or (p == 2 and minute == end):
            return p
    return None


def curve_bin_index(minute: float) -> int:
    """Index (0-12) of the 5-minute bin that contains `minute` (75-140)."""
    if minute < CURVE_START or minute > CURVE_START + 13 * CURVE_STEP:  # 75-140
        raise ValueError("The curves cover minutes 75-140 only.")
    return min(int((minute - CURVE_START) // CURVE_STEP), 12)


def curve_value(metric: str, condition: str, minute: float) -> float:
    """Estimated value (read from Figures 3-7) of a metric at a given minute."""
    _check(metric, condition, 1)
    return CURVES[metric][condition][curve_bin_index(minute)]


def curve_period_mean(metric: str, condition: str, period: int) -> float:
    """Mean of the 5-minute curve values that fall inside a period."""
    _check(metric, condition, period)
    values = [CURVES[metric][condition][i] for i in CURVE_PERIOD_BINS[period]]
    return sum(values) / len(values)


def value_at(
    metric: str, condition: str, minute: float, resolution: str = "period"
) -> float:
    """Value of a metric at a given minute.

    resolution="period": the period mean from Tables 2-3 (exact, from the paper).
    resolution="curve":  the 5-minute value read from Figures 3-7 (estimated).
    """
    if resolution == "curve":
        return curve_value(metric, condition, minute)
    period = period_for_minute(minute)
    if period is None:
        raise ValueError("The paper only covers minutes 80-140 of the drive.")
    return get_mean(metric, condition, period)


def delta_at(
    metric: str, condition: str, minute: float, resolution: str = "period"
) -> float:
    """value_at(condition) - value_at(no music), same minute and resolution."""
    return value_at(metric, condition, minute, resolution) - value_at(
        metric, "none", minute, resolution
    )


def get_curve_dataframe():
    """Return the estimated 5-minute curves as a long pandas DataFrame.

    Columns: metric, condition, bin, minute_start, value.
    """
    import pandas as pd

    rows = []
    for metric, by_cond in CURVES.items():
        for cond, values in by_cond.items():
            for i, v in enumerate(values):
                rows.append(
                    {
                        "metric": metric,
                        "condition": cond,
                        "bin": CURVE_LABELS[i],
                        "minute_start": CURVE_START + i * CURVE_STEP,
                        "value": v,
                    }
                )
    return pd.DataFrame(rows)


def get_dataframe():
    """Return all the data as a long-format pandas DataFrame.

    Columns: metric, condition, period, minutes, mean, sd.
    """
    import pandas as pd

    rows = []
    for metric, by_cond in DATA.items():
        for cond, by_period in by_cond.items():
            for period, stat in by_period.items():
                rows.append(
                    {
                        "metric": metric,
                        "condition": cond,
                        "period": period,
                        "minutes": f"{PERIODS[period][0]}-{PERIODS[period][1]}",
                        "mean": stat.mean,
                        "sd": stat.sd,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def difference_from_baseline(metric: str, condition: str, period: int) -> float:
    """Mean(condition) - Mean(no music) for the given period."""
    return get_mean(metric, condition, period) - get_mean(metric, "none", period)


def cohens_d(metric: str, cond_a: str, cond_b: str, period: int) -> float:
    """Cohen's d between two conditions, using the pooled reported SDs.

    Assumes equal group sizes (16 each). This is an approximation: the paper
    uses a within-subject design, so d is only a rough effect-size indicator.
    """
    a = get_stat(metric, cond_a, period)
    b = get_stat(metric, cond_b, period)
    pooled = ((a.sd ** 2 + b.sd ** 2) / 2) ** 0.5
    return (a.mean - b.mean) / pooled


def simulate_subjects(
    metric: str,
    condition: str,
    period: int,
    n: int = N_SUBJECTS,
    seed: int | None = None,
) -> list[float]:
    """Draw n synthetic 'subjects' from Normal(mean, sd) of the reported stats.

    IMPORTANT: this is a simulation based on summary statistics, NOT real data.
    Normality is an assumption that the paper does not verify.
    """
    stat = get_stat(metric, condition, period)
    rng = random.Random(seed)
    return [rng.gauss(stat.mean, stat.sd) for _ in range(n)]


def recommend_tempo(driving_minutes: float, resolution: str = "period") -> list[dict]:
    """Rank the music conditions for a given point in the drive.

    Each condition gets a rank (1 = best) for fatigue (R) and for attention
    (SMR) in the relevant period. The combined score is the average rank.
    The ranking is derived directly from the paper's means, so it is only as
    reliable as the paper (16 subjects, one musical piece).

    resolution="period" uses the period means of the tables (exact);
    resolution="curve" uses the 5-minute values read from the figures
    (estimated, finer in time).

    Returns a list of dicts sorted from best to worst.
    """
    period = period_for_minute(driving_minutes)
    if period is None:
        raise ValueError("The paper only covers minutes 80-140 of the drive.")

    def value(metric: str, c: str) -> float:
        return value_at(metric, c, driving_minutes, resolution)

    fatigue_order = sorted(CONDITIONS, key=lambda c: value("R", c))
    attention_order = sorted(CONDITIONS, key=lambda c: value("SMR", c), reverse=True)

    results = []
    for c in CONDITIONS:
        f_rank = fatigue_order.index(c) + 1
        a_rank = attention_order.index(c) + 1
        results.append(
            {
                "condition": c,
                "period": period,
                "fatigue_rank": f_rank,
                "attention_rank": a_rank,
                "score": (f_rank + a_rank) / 2,
                "fatigue_level": classify_fatigue(value("R", c)),
                "attention_level": classify_attention(value("SMR", c)),
            }
        )
    return sorted(results, key=lambda d: (d["score"], d["attention_rank"]))


# ---------------------------------------------------------------------------
# Sanity checks - compare the data/functions with claims made in the paper
# ---------------------------------------------------------------------------

def run_sanity_checks(verbose: bool = True) -> bool:
    """Verify the encoded data against statements made in the paper's text.

    Returns True if every check passes.
    """
    checks: list[tuple[str, bool]] = []

    def add(description: str, condition: bool) -> None:
        checks.append((description, bool(condition)))

    m = get_mean

    # --- Structure ---
    for metric in DATA:
        for cond in CONDITIONS:
            for p in PERIODS:
                add(f"{metric}/{cond}/P{p} exists", DATA[metric][cond].get(p) is not None)

    # --- Classification thresholds (Tables 4, 5) ---
    add("R=1.149 conscious", classify_fatigue(1.149) == "conscious")
    add("R=1.15 low fatigue (boundary)", classify_fatigue(1.15) == "low fatigue")
    add("R=1.25 middle fatigue (boundary)", classify_fatigue(1.25) == "middle fatigue")
    add("R=1.45 sleep (boundary)", classify_fatigue(1.45) == "sleep")
    add("SMR=9.9 inattention", classify_attention(9.9) == "inattention")
    add("SMR=15 middle attention (boundary)", classify_attention(15) == "middle attention")
    add("SMR=20 high attention (boundary)", classify_attention(20) == "high attention")

    # --- Claims from the Results / Discussion text ---
    add("Paper: fast-tempo R within 1.00-1.25 in both periods",
        all(1.00 <= m("R", "fast", p) < 1.25 for p in (1, 2)))
    add("Period 1: all music R values < no-music R",
        all(m("R", c, 1) < m("R", "none", 1) for c in ("slow", "medium", "fast")))
    add("Period 2: slow R > no-music R (slow-tempo worsens fatigue)",
        m("R", "slow", 2) > m("R", "none", 2))
    add("Period 2: fast R < no-music R",
        m("R", "fast", 2) < m("R", "none", 2))
    add("Period 1: all music saccade speeds > no music",
        all(m("saccade", c, 1) > m("saccade", "none", 1) for c in ("slow", "medium", "fast")))
    add("Period 2: slow saccade < no music; medium and fast > no music",
        m("saccade", "slow", 2) < m("saccade", "none", 2)
        and m("saccade", "medium", 2) > m("saccade", "none", 2)
        and m("saccade", "fast", 2) > m("saccade", "none", 2))
    add("Fast has the highest saccade speed in both periods",
        all(max(CONDITIONS, key=lambda c: m("saccade", c, p)) == "fast" for p in (1, 2)))
    add("Period 1: slow and medium SMR > no music; fast SMR is not higher",
        m("SMR", "slow", 1) > m("SMR", "none", 1)
        and m("SMR", "medium", 1) > m("SMR", "none", 1)
        and m("SMR", "fast", 1) <= m("SMR", "none", 1))
    add("Period 2: medium SMR highest of all conditions",
        max(CONDITIONS, key=lambda c: m("SMR", c, 2)) == "medium")
    add("Period 2: slow and fast SMR < no music",
        m("SMR", "slow", 2) < m("SMR", "none", 2)
        and m("SMR", "fast", 2) < m("SMR", "none", 2))
    add("SMR declines from period 1 to 2 in every condition",
        all(m("SMR", c, 2) < m("SMR", c, 1) for c in CONDITIONS))
    add("Medium has the smallest horizontal-search change over time",
        min(CONDITIONS, key=lambda c: m("h_search", c, 2) - m("h_search", c, 1)) == "medium")
    add("recommend_tempo(100) ranks a music condition above no music",
        recommend_tempo(100)[0]["condition"] != "none")
    add("recommend_tempo(130) ranks medium first (paper's main conclusion)",
        recommend_tempo(130)[0]["condition"] == "medium")

    # --- Validation of the curves read from the figures ---
    add("Every curve has 13 values (75-140 min, 5-min bins)",
        all(len(v) == 13 for by_c in CURVES.values() for v in by_c.values()))
    tolerance = {"R": 0.03, "saccade": 0.5, "SMR": 0.5, "h_search": 0.5, "v_search": 0.5}
    for metric, tol in tolerance.items():
        worst = max(
            abs(curve_period_mean(metric, c, p) - get_mean(metric, c, p))
            for c in CONDITIONS for p in PERIODS
        )
        add(f"Curve period means match Table means for {metric} "
            f"(max deviation {worst:.3f}, tolerance {tol})", worst <= tol)
    add("Fast-tempo saccade speed peaks at 100-105 min (Figure 4)",
        CURVES["saccade"]["fast"].index(max(CURVES["saccade"]["fast"])) == 5)
    add("Medium tempo ends with the highest SMR at 130-135 min (Figure 5)",
        max(CONDITIONS, key=lambda c: curve_value("SMR", c, 132)) == "medium")
    add("recommend_tempo(125, resolution='curve') ranks medium first",
        recommend_tempo(125, resolution="curve")[0]["condition"] == "medium")

    # --- Known suspicious item in the paper's Table 3 ---
    mirror = (
        m("h_search", "none", 1) == m("v_search", "none", 2)
        and m("h_search", "none", 2) == m("v_search", "none", 1)
        and get_sd("h_search", "none", 1) == get_sd("v_search", "none", 2)
        and get_sd("h_search", "none", 2) == get_sd("v_search", "none", 1)
    )
    add("(Known issue) no-music horizontal/vertical search stats are an exact "
        "mirror in Table 3 - suspicious, but Figures 6-7 agree with the means",
        mirror)

    all_ok = all(ok for _, ok in checks)
    if verbose:
        for description, ok in checks:
            print(("PASS  " if ok else "FAIL  ") + description)
        print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} checks passed")
    return all_ok


if __name__ == "__main__":
    ok = run_sanity_checks()

    print("\nRecommendation example (minute 125):")
    for row in recommend_tempo(125):
        print(row)

    try:
        print("\nDataFrame head:")
        print(get_dataframe().head(8))
    except ImportError:
        print("\n(pandas is not installed - run: pip install pandas)")

    raise SystemExit(0 if ok else 1)
