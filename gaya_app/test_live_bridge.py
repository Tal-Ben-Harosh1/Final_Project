"""
Tests for live_fatigue_bridge.py (camera -> fatigue model -> music decision).

Run with:
    python test_live_bridge.py
"""

from pathlib import Path

import fatigue_music as fm
import live_fatigue_bridge as bridge

SAMPLES = Path(__file__).parent / "sample_data"


def test_camera_json_reproduces_sample_levels():
    camera = fm.load_json(SAMPLES / "sample_camera_input.json")
    expected = fm.load_json(SAMPLES / "sample_app_output.json")

    computed = bridge.run_fatigue_on_camera(camera)
    fm.validate_app_output(computed)

    got_levels = [r["fatigue_level"] for r in computed["results"]]
    exp_levels = [r["fatigue_level"] for r in expected["results"]]
    assert got_levels == exp_levels, f"Expected {exp_levels}, got {got_levels}"

    music = fm.process_app_output(computed, drive_minute=125)
    assert len(music["recommendations"]) == 3
    assert music["recommendations"][0]["action"] == "play_music"
    assert music["recommendations"][2]["action"] == "stop_and_rest"


def test_live_snapshot_alert_vs_sleep():
    profile = {"baseline_eye_opening_mm": 9.8, "baseline_blink_dur_s": 0.28}

    alert_metrics = {
        "percent_closed": 0.02,
        "mean_eye_opening_ratio": 0.92,
        "mean_blink_dur_s": 0.27,
        "mean_closure_dur_s": 0.095,
        "mean_closed_dur_s": 0.02,
        "n_microsleeps": 0,
    }
    _, app_out_a, music_a = bridge.run_live_snapshot(alert_metrics, profile, drive_minute=125)
    assert app_out_a["results"][0]["fatigue_level"] in ("awake", "low_fatigue")
    assert music_a["recommendations"][0]["action"] == "play_music"

    sleep_metrics = {
        "percent_closed": 0.18,
        "mean_eye_opening_ratio": 0.72,
        "mean_blink_dur_s": 0.56,
        "mean_closure_dur_s": 0.15,
        "mean_closed_dur_s": 0.16,
        "n_microsleeps": 12,
    }
    _, app_out_s, music_s = bridge.run_live_snapshot(sleep_metrics, profile, drive_minute=125)
    assert app_out_s["results"][0]["fatigue_level"] == "sleep"
    assert music_s["recommendations"][0]["action"] == "stop_and_rest"


def test_threshold_table_has_all_seven_metrics():
    profile = {"baseline_eye_opening_mm": 9.8, "baseline_blink_dur_s": 0.28}
    metrics = {
        "percent_closed": 0.07,
        "mean_eye_opening_ratio": 0.85,
        "mean_blink_dur_s": 0.36,
        "mean_closure_dur_s": 0.115,
        "mean_closed_dur_s": 0.065,
        "n_microsleeps": 3,
    }
    df = bridge.build_threshold_table(metrics, profile)
    assert len(df) == 7
    assert set(df["Status"]).issubset({"OK", "Mild", "Severe"})


if __name__ == "__main__":
    test_camera_json_reproduces_sample_levels()
    test_live_snapshot_alert_vs_sleep()
    test_threshold_table_has_all_seven_metrics()
    print("All 3 live bridge tests passed.")
