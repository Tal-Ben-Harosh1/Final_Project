"""Standalone Camera-Only Fatigue Algorithm (Ready to Drop Into the Driving App).

=============================================================================
HOW THIS FILE WORKS INSIDE THE DRIVING APP
=============================================================================
* This module is 100% standalone — it does NOT need the DROZY dataset.
* It loads the pre-trained camera-only model (``models/camera_fatigue_model.joblib``)
  and applies our DROZY-validated eye thresholds.
* First-minute calibration (saved per driver):
  During the first 60 seconds of a driver's first trip (configurable to longer
  if needed), the app records the driver's alert ``baseline_eye_opening`` and
  ``baseline_blink_dur_s`` and saves them to the driver's profile for future trips.
* At runtime inside the app, whenever the camera computes a window's eye metrics,
  pass them into ``calculate_driver_fatigue(camera_metrics, driver_profile)`` to
  receive ONLY the fatigue decision (no raw camera numbers are echoed back):
      - ``fatigue_level``: awake | low_fatigue | medium_fatigue | high_fatigue | sleep
      - ``fatigue_score``: 0.0 (fully awake) -> 1.0 (sleep)
      - ``confidence_score``: 0.0 -> 1.0
      - ``triggered_rules``: list of crossed eye-threshold rule names
=============================================================================
"""

from pathlib import Path
import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "camera_fatigue_model.joblib"

# Exact feature order expected by the pre-trained model
FEATURE_ORDER = [
    "percent_closed",
    "mean_eye_opening_ratio",
    "mean_blink_dur_s",
    "blink_dur_ratio",
    "mean_closure_dur_s",
    "mean_closed_dur_s",
    "n_microsleeps",
]

# Data-driven eye thresholds derived from DROZY (3,064 windows)
EYE_THRESHOLDS = {
    "percent_closed": {"mild": 0.06, "severe": 0.10, "direction": "high"},
    "mean_eye_opening_ratio": {"mild": 0.86, "severe": 0.82, "direction": "low"},
    "mean_blink_dur_s": {"mild": 0.35, "severe": 0.45, "direction": "high"},
    "blink_dur_ratio": {"mild": 1.15, "severe": 1.40, "direction": "high"},
    "mean_closure_dur_s": {"mild": 0.11, "severe": 0.125, "direction": "high"},
    "mean_closed_dur_s": {"mild": 0.045, "severe": 0.095, "direction": "high"},
    "n_microsleeps": {"mild": 3.0, "severe": 6.0, "direction": "high"},
}

DEFAULT_BLINK_BASELINE_S = 0.30
FATIGUE_5LEVEL_SCALE = ["awake", "low_fatigue", "medium_fatigue", "high_fatigue", "sleep"]

_CACHED_MODEL = None


def load_pretrained_model(model_path=MODEL_PATH):
    """Load the pre-trained camera-only Random Forest pipeline (cached in memory)."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = joblib.load(model_path)
    return _CACHED_MODEL


def map_score_to_5levels(fatigue_score):
    """Map continuous fatigue score [0, 1] onto Li et al. (2019) 5 fatigue levels."""
    score = round(float(fatigue_score), 3)
    if score < 0.20:
        return "awake"
    if score < 0.40:
        return "low_fatigue"
    if score < 0.60:
        return "medium_fatigue"
    if score < 0.80:
        return "high_fatigue"
    return "sleep"


def check_triggered_rules(metrics):
    """Return clean names of crossed threshold rules (without raw camera values)."""
    rules = []
    for name, rule in EYE_THRESHOLDS.items():
        val = float(metrics[name])
        if rule["direction"] == "high":
            if val >= rule["severe"]:
                rules.append(f"{name}_severe")
            elif val >= rule["mild"]:
                rules.append(f"{name}_mild")
        else:
            if val <= rule["severe"]:
                rules.append(f"{name}_severe")
            elif val <= rule["mild"]:
                rules.append(f"{name}_mild")
    return rules


def calculate_driver_fatigue(camera_metrics, driver_profile=None, model=None):
    """Compute 5-level fatigue inside the app from live camera eye measurements.

    Parameters
    ----------
    camera_metrics : dict
        Live measurements provided by the camera inside the app for one window:
        - ``percent_closed``: fraction of window with eye opening <= 40% of normal (0-1)
        - ``mean_eye_opening_ratio``: average normalized eye opening (0-1)
        - ``mean_blink_dur_s``: average blink duration (seconds)
        - ``mean_closure_dur_s``: average eyelid closing duration (seconds)
        - ``mean_closed_dur_s``: average closed-eye trough duration (seconds)
        - ``n_microsleeps``: count of blinks >= 0.5 s in the window
    driver_profile : dict, optional
        Saved personal baseline from the driver's first-minute calibration:
        ``{"baseline_blink_dur_s": <float>}``. Falls back to 0.30 s if omitted.

    Returns
    -------
    dict
        Clean app decision payload (contains NO raw camera measurement numbers):
        ``{"fatigue_level": str, "fatigue_score": float,
           "confidence_score": float, "triggered_rules": list[str]}``
    """
    if model is None:
        model = load_pretrained_model()

    base_blink = (
        float(driver_profile["baseline_blink_dur_s"])
        if driver_profile and "baseline_blink_dur_s" in driver_profile
        else DEFAULT_BLINK_BASELINE_S
    )

    # Combine live camera metrics with the driver's personal blink ratio
    full_metrics = dict(camera_metrics)
    full_metrics["blink_dur_ratio"] = float(full_metrics["mean_blink_dur_s"]) / max(base_blink, 1e-6)

    x_row = np.array([[float(full_metrics[col]) for col in FEATURE_ORDER]], dtype=float)
    probs = model.predict_proba(x_row)[0]

    # Smooth 0-1 fatigue score: 0.0*P(alert) + 0.5*P(mild) + 1.0*P(severe)
    fatigue_score = round(float(0.5 * probs[1] + 1.0 * probs[2]), 3)
    confidence_score = round(float(np.max(probs)), 3)

    return {
        "fatigue_level": map_score_to_5levels(fatigue_score),
        "fatigue_score": fatigue_score,
        "confidence_score": confidence_score,
        "triggered_rules": check_triggered_rules(full_metrics),
    }


# ---------------------------------------------------------------------------
# Example integration inside the driving app (replace placeholders at runtime)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Inside the app, these values come live from the camera & saved driver profile:
    example_driver_profile = {"baseline_blink_dur_s": None}  # Set from first-minute calibration
    example_camera_metrics = {
        "percent_closed": None,          # float (0.0 - 1.0)
        "mean_eye_opening_ratio": None,  # float (0.0 - 1.0)
        "mean_blink_dur_s": None,        # float (seconds)
        "mean_closure_dur_s": None,      # float (seconds)
        "mean_closed_dur_s": None,       # float (seconds)
        "n_microsleeps": None,           # int (count >= 0.5 s)
    }
    print("Standalone fatigue algorithm ready.")
    print("Model file:", MODEL_PATH, "| Exists:", MODEL_PATH.exists())
    print("Expected camera_metrics keys:", list(example_camera_metrics.keys()))
    print("Output fatigue scale:", FATIGUE_5LEVEL_SCALE)
