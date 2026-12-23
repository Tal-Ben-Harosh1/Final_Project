"""
Standalone Driving Reaction-Time Fatigue Predictor (AdVitam Exp4)

Calibrated on RT_median_Overall from the AdVitam Exp4 dataset (Meteier et al., 2023),
including all available City and Country PVT probes (skipna=True).
Zero external dependencies (Python standard library only). No CSV files required.

Quick usage:
    from rt_fatigue_predictor import predict_rt_fatigue, get_simulation_params

    result = predict_rt_fatigue(1.46)
    params = get_simulation_params()
"""

from __future__ import annotations

import math

# Verified calibration constants exported from the Exp4 analysis notebook
BEST_FEATURE = "RT_median_Overall"
MODEL_AUC = 0.639
MODEL_P_VALUE = 0.0294

# Group summary statistics (seconds) for the Driver Simulation Module
SIMULATION_PARAMS = {
    "alert": {"label": 0, "median_s": 1.399, "mean_s": 1.337, "std_s": 0.289},
    "drowsy": {"label": 1, "median_s": 1.516, "mean_s": 1.461, "std_s": 0.349},
}

# Verified empirical 5-level quintile cutoffs (20%, 40%, 60%, 80%) in seconds
LEVEL_CUTOFFS = (1.099, 1.369, 1.507, 1.664)

# Outer tail anchors used only for smooth linear scaling within Level 1 and Level 5
_LOWER_ANCHOR_S = 0.500  # approximate fast-response floor in simulator PVT
_UPPER_ANCHOR_S = 2.160  # ~2 SD above drowsy mean (1.461 + 2 * 0.349 ≈ 2.159)

LEVEL_LABELS = {
    1: "Very Alert",
    2: "Alert",
    3: "Mild Fatigue",
    4: "Fatigued",
    5: "Severely Fatigued",
}


def _interpolate_score(rt_seconds: float) -> float:
    """Map RT (seconds) monotonically onto [0.0, 1.0] across verified quintile cutoffs."""
    l1, l2, l3, l4 = LEVEL_CUTOFFS

    if rt_seconds <= _LOWER_ANCHOR_S:
        return 0.0
    if rt_seconds <= l1:
        return 0.2 * (rt_seconds - _LOWER_ANCHOR_S) / (l1 - _LOWER_ANCHOR_S)
    if rt_seconds <= l2:
        return 0.2 + 0.2 * (rt_seconds - l1) / (l2 - l1)
    if rt_seconds <= l3:
        return 0.4 + 0.2 * (rt_seconds - l2) / (l3 - l2)
    if rt_seconds <= l4:
        return 0.6 + 0.2 * (rt_seconds - l3) / (l4 - l3)
    if rt_seconds <= _UPPER_ANCHOR_S:
        return 0.8 + 0.2 * (rt_seconds - l4) / (_UPPER_ANCHOR_S - l4)
    return 1.0


def predict_rt_fatigue(rt_seconds: float) -> dict:
    """
    Predict driver fatigue from a median driving reaction time (seconds),
    returning the unified schema aligned with the Eye-Tracking Module.

    Returns:
        dict with keys:
            - fatigue_score (float in [0.0, 1.0] or None if invalid)
            - fatigue_level (int in 1..5 or None if invalid)
            - confidence (float in [0.0, 1.0])
            - explanation (dict)
    """
    if rt_seconds is None or not isinstance(rt_seconds, (int, float)) or math.isnan(rt_seconds) or rt_seconds < 0:
        return {
            "fatigue_score": None,
            "fatigue_level": None,
            "confidence": 0.0,
            "explanation": {"error": "Invalid or missing reaction time value"},
        }

    rt_val = float(rt_seconds)
    score = _interpolate_score(rt_val)

    # Assign 5-level fatigue category using exact verified cutoffs
    l1, l2, l3, l4 = LEVEL_CUTOFFS
    if rt_val <= l1:
        level = 1
    elif rt_val <= l2:
        level = 2
    elif rt_val <= l3:
        level = 3
    elif rt_val <= l4:
        level = 4
    else:
        level = 5

    # Confidence combines empirical feature reliability (AUC) & distance from level boundary
    pos_in_bin = (score % 0.2) / 0.2 if score < 1.0 else 1.0
    boundary_margin = 1.0 - 2.0 * abs(pos_in_bin - 0.5)
    confidence = MODEL_AUC * (0.5 + 0.5 * boundary_margin)
    confidence = round(max(0.0, min(1.0, confidence)), 3)

    alert_med = SIMULATION_PARAMS["alert"]["median_s"]
    drowsy_med = SIMULATION_PARAMS["drowsy"]["median_s"]

    explanation = {
        "feature": BEST_FEATURE,
        "measured_rt_s": round(rt_val, 3),
        "alert_median_s": alert_med,
        "drowsy_median_s": drowsy_med,
        "empirical_percentile": round(score * 100, 1),
        "level_label": LEVEL_LABELS[level],
        "level_boundaries_s": {
            "L1_max": l1,
            "L2_max": l2,
            "L3_max": l3,
            "L4_max": l4,
        },
        "model_auc": MODEL_AUC,
        "p_value": MODEL_P_VALUE,
        "boundary_margin": round(boundary_margin, 3),
        "reasoning": (
            f"Measured RT ({rt_val:.3f}s) maps to ~{score * 100:.1f}th percentile "
            f"of Exp4 {BEST_FEATURE} (Alert median={alert_med:.3f}s, "
            f"Drowsy median={drowsy_med:.3f}s) -> Level {level} ({LEVEL_LABELS[level]}). "
            f"Confidence is capped by single-feature ROC-AUC ({MODEL_AUC:.3f}) and adjusted "
            f"for distance from the nearest level boundary."
        ),
    }

    return {
        "fatigue_score": round(score, 3),
        "fatigue_level": level,
        "confidence": confidence,
        "explanation": explanation,
    }


def get_simulation_params() -> dict:
    """Return Alert and Drowsy summary statistics (seconds) for the Driver Simulation Module."""
    return {k: dict(v) for k, v in SIMULATION_PARAMS.items()}


if __name__ == "__main__":
    print("=== SIMULATION PARAMS ===")
    print(get_simulation_params())
    print("\n=== SMOKE TEST ===")
    for sample_rt in (0.95, 1.15, 1.46, 1.58, 1.85):
        print(f"\nInput RT = {sample_rt}s ->")
        print(predict_rt_fatigue(sample_rt))