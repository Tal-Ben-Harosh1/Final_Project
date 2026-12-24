"""
fatigue_music.py
================
Adapter between the Drozy driving-app JSON contract and the music logic of
paper_data.py (based on Li, Chen & Zhang, 2019).

Data flow
---------
    camera input JSON --(fatigue model, NOT part of this module)--> app output JSON
    app output JSON   --(THIS MODULE)--> music recommendation JSON

This module does not estimate fatigue from camera numbers. It takes the fatigue
level that the fatigue model already produced (`output_to_app` in the contract)
and decides what to do with the music. The camera JSON is used only for display
(eye metrics shown next to the fatigue result).

The five fatigue levels of the contract have the same names as the paper's
Table 4 scale (conscious / low / middle / high fatigue / sleep), see PAPER_LABEL.
Important caveat: the contract measures fatigue from eye metrics (camera) while
the paper measures it from EEG (the R index). The scales share names, but they
are not the same measurement.

Command line (prints the recommendation JSON):
    python fatigue_music.py sample_data/sample_app_output.json 125
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import paper_data as pdata

# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------

FATIGUE_SCALE = ("awake", "low_fatigue", "medium_fatigue", "high_fatigue", "sleep")

# Same five levels as the paper's Table 4 (see paper_data.classify_fatigue).
PAPER_LABEL = {
    "awake": "conscious",
    "low_fatigue": "low fatigue",
    "medium_fatigue": "middle fatigue",
    "high_fatigue": "high fatigue",
    "sleep": "sleep",
}

# R-index range of each level in the paper (Table 4); None = open end.
PAPER_R_RANGE = {
    "awake": (None, 1.15),
    "low_fatigue": (1.15, 1.25),
    "medium_fatigue": (1.25, 1.35),
    "high_fatigue": (1.35, 1.45),
    "sleep": (1.45, None),
}

EYE_METRIC_KEYS = (
    "percent_closed",
    "mean_eye_opening_ratio",
    "mean_blink_dur_s",
    "mean_closure_dur_s",
    "mean_closed_dur_s",
    "n_microsleeps",
)

# ---------------------------------------------------------------------------
# Music decision constants
# ---------------------------------------------------------------------------

MUSIC_CONDITIONS = ("slow", "medium", "fast")

# What to optimise for at each fatigue level:
#   "balanced" - best combined fatigue + attention rank (paper_data.recommend_tempo)
#   "fatigue"  - the driver is already tired: lowest fatigue index R
#   None       - no music decision (the driver must stop)
PRIORITY = {
    "awake": "balanced",
    "low_fatigue": "balanced",
    "medium_fatigue": "fatigue",
    "high_fatigue": "fatigue",
    "sleep": None,
}

LOW_CONFIDENCE = 0.5          # below this the fatigue estimate is flagged as uncertain
DEFAULT_DRIVE_MINUTE = 125    # long drive (period 2), where the tempos differ most
MIN_MINUTE, MAX_MINUTE = 80, 140  # the range covered by the paper


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def load_json(source) -> dict:
    """Load JSON from a path, an open file / Streamlit upload, or a dict.

    Raises:
        ValueError: if the content is not valid JSON.
    """
    if isinstance(source, dict):
        return source
    try:
        if isinstance(source, (str, Path)):
            with open(source, encoding="utf-8") as f:
                return json.load(f)
        if hasattr(source, "seek"):
            source.seek(0)  # an uploaded file may already have been read
        return json.load(source)
    except json.JSONDecodeError as err:
        raise ValueError(f"not valid JSON ({err})") from err


def _require(container, key: str, context: str):
    if not isinstance(container, dict) or key not in container:
        raise ValueError(f"{context}: missing key '{key}'")
    return container[key]


def _check_number(value, name: str, context: str, low: float = 0.0, high: float | None = None):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= low
    if ok and high is not None:
        ok = value <= high
    if not ok:
        rng = f"between {low} and {high}" if high is not None else f">= {low}"
        raise ValueError(f"{context}: '{name}' must be a number {rng}, got {value!r}")


def validate_app_output(data: dict) -> dict:
    """Check the fatigue result against the contract (`output_to_app`).

    Extra keys (driver_id, window_id, window_duration_s ...) are allowed.
    Returns the same dict if valid.

    Raises:
        ValueError: with a message that says exactly what is wrong.
    """
    results = _require(data, "results", "app output")
    if not isinstance(results, list) or not results:
        raise ValueError("app output: 'results' must be a non-empty list")
    for i, window in enumerate(results):
        ctx = f"results[{i}]"
        level = _require(window, "fatigue_level", ctx)
        if level not in FATIGUE_SCALE:
            raise ValueError(f"{ctx}: unknown fatigue_level {level!r}; expected one of {FATIGUE_SCALE}")
        _check_number(_require(window, "fatigue_score", ctx), "fatigue_score", ctx, 0.0, 1.0)
        _check_number(_require(window, "confidence_score", ctx), "confidence_score", ctx, 0.0, 1.0)
        rules = _require(window, "triggered_rules", ctx)
        if not isinstance(rules, list) or not all(isinstance(r, str) for r in rules):
            raise ValueError(f"{ctx}: 'triggered_rules' must be a list of strings")
    return data


def validate_camera_input(data: dict) -> dict:
    """Check the camera input against the contract (`input_from_camera_inside_app`)."""
    profile = _require(data, "driver_profile", "camera input")
    for key in ("baseline_eye_opening_mm", "baseline_blink_dur_s"):
        _check_number(_require(profile, key, "driver_profile"), key, "driver_profile", low=1e-9)
    windows = _require(data, "windows", "camera input")
    if not isinstance(windows, list) or not windows:
        raise ValueError("camera input: 'windows' must be a non-empty list")
    for i, window in enumerate(windows):
        ctx = f"windows[{i}]"
        _require(window, "window_id", ctx)
        metrics = _require(window, "eye_metrics", ctx)
        for key in EYE_METRIC_KEYS:
            value = _require(metrics, key, f"{ctx}.eye_metrics")
            high = 1.0 if key in ("percent_closed", "mean_eye_opening_ratio") else None
            _check_number(value, key, f"{ctx}.eye_metrics", 0.0, high)
        if int(metrics["n_microsleeps"]) != metrics["n_microsleeps"]:
            raise ValueError(f"{ctx}.eye_metrics: 'n_microsleeps' must be a whole number")
    return data


def find_camera_window(camera: dict | None, window_id: str) -> dict | None:
    """Return the camera window with this id, or None."""
    if not camera:
        return None
    for window in camera["windows"]:
        if window["window_id"] == window_id:
            return window
    return None


def blink_duration_ratio(eye_metrics: dict, profile: dict) -> float:
    """Mean blink duration relative to the driver's alert baseline (1.0 = same)."""
    return eye_metrics["mean_blink_dur_s"] / profile["baseline_blink_dur_s"]


# ---------------------------------------------------------------------------
# Music decision
# ---------------------------------------------------------------------------

def _check_minute(drive_minute: float) -> None:
    if not MIN_MINUTE <= drive_minute <= MAX_MINUTE:
        raise ValueError(
            f"drive_minute must be between {MIN_MINUTE} and {MAX_MINUTE} "
            f"(the range covered by the paper), got {drive_minute}"
        )


def _pick_condition(priority: str, minute: float, resolution: str) -> str:
    """Choose the music condition from the paper's data."""
    if priority == "fatigue":
        # lowest fatigue index R; ties broken by the highest saccade speed
        return min(
            MUSIC_CONDITIONS,
            key=lambda c: (
                pdata.value_at("R", c, minute, resolution),
                -pdata.value_at("saccade", c, minute, resolution),
            ),
        )
    # balanced: best combined fatigue/attention rank, music conditions only
    ranking = [r for r in pdata.recommend_tempo(minute, resolution=resolution)
               if r["condition"] != "none"]
    return ranking[0]["condition"]


def expected_effect(condition: str, drive_minute: float, resolution: str = "period") -> dict:
    """What the paper reports for this tempo versus no music at this minute.

    These are population means of EEG-based measures (R, SMR), not a
    prediction for the individual driver.
    """
    out = {}
    for metric in ("R", "SMR"):
        base = pdata.value_at(metric, "none", drive_minute, resolution)
        with_music = pdata.value_at(metric, condition, drive_minute, resolution)
        out[metric] = {
            "no_music": round(base, 2),
            "with_music": round(with_music, 2),
            "change": round(with_music - base, 2),
        }
    out["R"]["level_no_music"] = pdata.classify_fatigue(out["R"]["no_music"])
    out["R"]["level_with_music"] = pdata.classify_fatigue(out["R"]["with_music"])
    out["SMR"]["level_no_music"] = pdata.classify_attention(out["SMR"]["no_music"])
    out["SMR"]["level_with_music"] = pdata.classify_attention(out["SMR"]["with_music"])
    return out


def recommend_music(
    fatigue_level: str,
    confidence_score: float = 1.0,
    drive_minute: float = DEFAULT_DRIVE_MINUTE,
    resolution: str = "period",
) -> dict:
    """Decide what to do with the music for one fatigue result.

    Rules (each one is justified by the paper's data, except the safety rules):
      - awake / low_fatigue : balanced choice (best fatigue + attention rank).
      - medium / high fatigue: the driver is already tired, so pick the tempo
        with the lowest fatigue index R. High fatigue also suggests a break.
      - sleep: no music. Stop and rest (safety rule, not from the paper).

    Returns a dict with: action, condition, bpm, priority, reason, notes,
    low_confidence, expected_effect.

    Raises:
        ValueError: for an unknown fatigue level or a minute outside 80-140.
    """
    if fatigue_level not in FATIGUE_SCALE:
        raise ValueError(f"unknown fatigue_level {fatigue_level!r}; expected one of {FATIGUE_SCALE}")
    _check_minute(drive_minute)

    low_confidence = confidence_score < LOW_CONFIDENCE
    notes: list[str] = []
    if low_confidence:
        notes.append(
            f"Low confidence ({confidence_score:.2f}): the fatigue estimate is uncertain."
        )

    if fatigue_level == "sleep":
        return {
            "action": "stop_and_rest",
            "condition": None,
            "bpm": None,
            "priority": None,
            "reason": (
                "The driver appears to be asleep or having micro-sleeps. Music is "
                "not an adequate response: stop at the next safe place and rest."
            ),
            "notes": notes,
            "low_confidence": low_confidence,
            "expected_effect": None,
        }

    priority = PRIORITY[fatigue_level]
    condition = _pick_condition(priority, drive_minute, resolution)

    if priority == "fatigue":
        reason = (
            f"The driver is already fatigued, so the goal is to reduce fatigue. "
            f"At minute {drive_minute:g} the '{condition}' tempo gave the lowest "
            f"fatigue index R in the paper."
        )
    else:
        reason = (
            f"The driver is alert enough to prioritise sustained attention. At minute "
            f"{drive_minute:g} the '{condition}' tempo has the best combined "
            f"fatigue and attention rank among the music tempos in the paper."
        )

    if condition == "fast":
        notes.append(
            "In the paper the fast tempo had the lowest attention (SMR) of all "
            "conditions. Do not rely on it for long without a break."
        )
    if condition == "slow":
        notes.append(
            "In the paper the benefit of the slow tempo is temporary: after about "
            "110 minutes it made fatigue worse. Re-evaluate later in the drive."
        )

    action = "play_music"
    if fatigue_level == "high_fatigue":
        action = "play_music_and_suggest_break"
        notes.append(
            "Music alone is not a treatment for high fatigue: take a break at the "
            "next safe place (safety rule, not from the paper)."
        )

    return {
        "action": action,
        "condition": condition,
        "bpm": int(round(pdata.TEMPO_ACTUAL_BPM[condition])),
        "priority": priority,
        "reason": reason,
        "notes": notes,
        "low_confidence": low_confidence,
        "expected_effect": expected_effect(condition, drive_minute, resolution),
    }


def process_app_output(
    app_output: dict,
    drive_minute: float = DEFAULT_DRIVE_MINUTE,
    resolution: str = "period",
) -> dict:
    """Turn the fatigue result of every window into a music recommendation.

    Returns a JSON-ready dict:
        {driver_id, drive_minute, resolution, recommendations: [{window_id,
         fatigue_level, fatigue_score, confidence_score, triggered_rules,
         <fields of recommend_music>}, ...]}
    """
    validate_app_output(app_output)
    _check_minute(drive_minute)
    recommendations = []
    for i, window in enumerate(app_output["results"]):
        rec = recommend_music(
            window["fatigue_level"], window["confidence_score"], drive_minute, resolution
        )
        recommendations.append(
            {
                "window_id": window.get("window_id", f"window_{i}"),
                "fatigue_level": window["fatigue_level"],
                "fatigue_score": window["fatigue_score"],
                "confidence_score": window["confidence_score"],
                "triggered_rules": window["triggered_rules"],
                **rec,
            }
        )
    return {
        "driver_id": app_output.get("driver_id"),
        "drive_minute": drive_minute,
        "resolution": resolution,
        "recommendations": recommendations,
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python fatigue_music.py APP_OUTPUT.json [DRIVE_MINUTE]")
        return 2
    minute = float(argv[2]) if len(argv) > 2 else DEFAULT_DRIVE_MINUTE
    result = process_app_output(load_json(argv[1]), minute)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
