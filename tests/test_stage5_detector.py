"""Unit and sanity tests for Stage 5 (camera-only driver fatigue detector).

Run from the repository root:
    python -m pytest -v
"""

import numpy as np

from tal_drozy_analysis import driver_fatigue_detector as det


def test_first_minute_calibration_measures_open_eye_and_blink_baseline():
    """First-minute calibration must recover open-eye height and median blink duration."""
    fps = 30.0
    # 60 seconds open at 10.0 mm with 10 normal blinks (~0.27 s each)
    eye_series = np.full(int(60 * fps), 10.0)
    for sec in range(5, 55, 5):
        i = int(sec * fps)
        eye_series[i : i + 3] = np.linspace(10.0, 2.0, 3)
        eye_series[i + 3 : i + 5] = 2.0
        eye_series[i + 5 : i + 8] = np.linspace(2.0, 10.0, 3)

    profile = det.calibrate_driver_baseline(eye_series, fps=fps, calibration_window_s=60.0)
    assert np.isclose(profile["baseline_eye_opening"], 10.0, atol=0.1)
    assert 0.15 <= profile["baseline_blink_dur_s"] <= 0.40
    assert profile["calibration_window_s"] == 60.0


def test_detector_separates_alert_vs_severe_snapshots_on_5level_scale():
    """Camera-only detector must rate alert snapshot low and severe snapshot high."""
    detector = det.DriverFatigueDetector().fit()
    profile = {"baseline_eye_opening": 10.0, "baseline_blink_dur_s": 0.28}

    alert_out = detector.predict_from_metrics(
        {
            "percent_closed": 0.01, "mean_eye_opening_ratio": 0.93, "mean_blink_dur_s": 0.27,
            "mean_closure_dur_s": 0.095, "mean_closed_dur_s": 0.02, "n_microsleeps": 0,
        },
        driver_profile=profile,
    )
    severe_out = detector.predict_from_metrics(
        {
            "percent_closed": 0.18, "mean_eye_opening_ratio": 0.72, "mean_blink_dur_s": 0.56,
            "mean_closure_dur_s": 0.15, "mean_closed_dur_s": 0.16, "n_microsleeps": 12,
        },
        driver_profile=profile,
    )

    assert alert_out["fatigue_level"] in ("awake", "low_fatigue")
    assert severe_out["fatigue_level"] in ("high_fatigue", "sleep")
    assert severe_out["fatigue_score"] > alert_out["fatigue_score"] + 0.4
    assert len(alert_out["triggered_thresholds"]) == 0
    assert len(severe_out["triggered_thresholds"]) >= 4


def test_end_to_end_predict_from_raw_series():
    """predict_from_series must accept a raw camera array + saved driver profile."""
    detector = det.DriverFatigueDetector().fit()
    fps = 30.0
    raw_window = np.full(int(60 * fps), 9.5)
    profile = det.calibrate_driver_baseline(raw_window, fps=fps, calibration_window_s=60.0)

    out = detector.predict_from_series(raw_window, driver_profile=profile, fps=fps)
    assert out["fatigue_level"] in det.FATIGUE_5LEVEL_NAMES
    assert 0.0 <= out["fatigue_score"] <= 1.0
    assert 0.0 <= out["confidence_score"] <= 1.0


def test_camera_input_and_app_output_json_contract():
    """Verify example camera JSON runs cleanly through run_on_camera_json."""
    examples_dir = det.config.REPO_ROOT / "tal_drozy_analysis" / "examples"
    in_path = examples_dir / "sample_camera_input.json"
    out = det.run_on_camera_json(in_path)
    assert out["driver_id"] == "driver_001"
    assert len(out["results"]) == 3
    assert out["results"][0]["fatigue_level"] == "awake"
    assert out["results"][2]["fatigue_level"] == "sleep"


def test_standalone_app_algorithm_runs_from_pretrained_model():
    """app_fatigue_algorithm must run directly from the saved .joblib model without DROZY."""
    from tal_drozy_analysis import app_fatigue_algorithm as app_alg

    profile = {"baseline_blink_dur_s": 0.28}
    alert_res = app_alg.calculate_driver_fatigue(
        {
            "percent_closed": 0.02, "mean_eye_opening_ratio": 0.92, "mean_blink_dur_s": 0.27,
            "mean_closure_dur_s": 0.095, "mean_closed_dur_s": 0.02, "n_microsleeps": 0,
        },
        driver_profile=profile,
    )
    sleep_res = app_alg.calculate_driver_fatigue(
        {
            "percent_closed": 0.16, "mean_eye_opening_ratio": 0.74, "mean_blink_dur_s": 0.54,
            "mean_closure_dur_s": 0.145, "mean_closed_dur_s": 0.15, "n_microsleeps": 11,
        },
        driver_profile=profile,
    )

    assert set(alert_res.keys()) == {"fatigue_level", "fatigue_score", "confidence_score", "triggered_rules"}
    assert alert_res["fatigue_level"] == "awake"
    assert alert_res["triggered_rules"] == []
    assert sleep_res["fatigue_level"] == "sleep"
    assert "percent_closed_severe" in sleep_res["triggered_rules"]
