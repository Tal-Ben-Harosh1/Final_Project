"""
Tests for fatigue_music.py.

Run with:   python test_fatigue_music.py
(or `pytest` if installed - the functions are plain test_* functions)
"""

import copy
from pathlib import Path

import fatigue_music as fm
import paper_data as pdata

SAMPLES = Path(__file__).parent / "sample_data"


def _app_output():
    return fm.load_json(SAMPLES / "sample_app_output.json")


def _camera():
    return fm.load_json(SAMPLES / "sample_camera_input.json")


def _raises(exc, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except exc:
        return True
    return False


# --- loading and validation -------------------------------------------------

def test_sample_files_are_valid():
    fm.validate_app_output(_app_output())
    fm.validate_camera_input(_camera())


def test_window_ids_match_between_camera_and_output():
    ids_out = [w["window_id"] for w in _app_output()["results"]]
    ids_cam = [w["window_id"] for w in _camera()["windows"]]
    assert ids_out == ids_cam


def test_invalid_level_rejected():
    data = copy.deepcopy(_app_output())
    data["results"][0]["fatigue_level"] = "very_tired"
    assert _raises(ValueError, fm.validate_app_output, data)


def test_score_out_of_range_rejected():
    data = copy.deepcopy(_app_output())
    data["results"][1]["fatigue_score"] = 1.5
    assert _raises(ValueError, fm.validate_app_output, data)


def test_missing_key_rejected():
    data = copy.deepcopy(_app_output())
    del data["results"][0]["triggered_rules"]
    assert _raises(ValueError, fm.validate_app_output, data)
    assert _raises(ValueError, fm.validate_app_output, {})


def test_camera_ratio_out_of_range_rejected():
    data = copy.deepcopy(_camera())
    data["windows"][0]["eye_metrics"]["percent_closed"] = 1.4
    assert _raises(ValueError, fm.validate_camera_input, data)


def test_bad_json_text_rejected(tmp_path=None):
    bad = Path(__file__).parent / "_bad_tmp.json"
    bad.write_text("{not json", encoding="utf-8")
    try:
        assert _raises(ValueError, fm.load_json, bad)
    finally:
        bad.unlink()


# --- scale consistency with the paper ---------------------------------------

def test_levels_match_paper_table4():
    """The midpoint of each level's R range is classified as that level."""
    for level, (low, high) in fm.PAPER_R_RANGE.items():
        mid = (low + high) / 2 if low is not None and high is not None else (
            high - 0.05 if low is None else low + 0.05)
        assert pdata.classify_fatigue(mid) == fm.PAPER_LABEL[level], level


# --- music decision ----------------------------------------------------------

def test_awake_gets_medium_in_long_drive():
    rec = fm.recommend_music("awake", 0.9, 125)
    assert rec["condition"] == "medium" and rec["bpm"] == 92
    assert rec["action"] == "play_music"


def test_medium_fatigue_gets_fast():
    rec = fm.recommend_music("medium_fatigue", 0.9, 125)
    assert rec["condition"] == "fast" and rec["bpm"] == 122
    assert any("attention" in n for n in rec["notes"])


def test_high_fatigue_suggests_break():
    rec = fm.recommend_music("high_fatigue", 0.9, 125)
    assert rec["action"] == "play_music_and_suggest_break"
    assert rec["condition"] == "fast"


def test_sleep_means_stop_no_music():
    rec = fm.recommend_music("sleep", 0.99, 125)
    assert rec["action"] == "stop_and_rest"
    assert rec["condition"] is None and rec["bpm"] is None
    assert rec["expected_effect"] is None


def test_sleep_with_low_confidence_still_stops():
    assert fm.recommend_music("sleep", 0.1, 125)["action"] == "stop_and_rest"


def test_low_confidence_is_flagged():
    rec = fm.recommend_music("medium_fatigue", 0.438, 125)
    assert rec["low_confidence"] is True
    assert any("Low confidence" in n for n in rec["notes"])


def test_expected_effect_matches_paper_table():
    eff = fm.expected_effect("fast", 125)
    assert eff["R"]["with_music"] == 1.19 and eff["R"]["no_music"] == 1.28
    assert eff["R"]["level_no_music"] == "middle fatigue"
    assert eff["R"]["level_with_music"] == "low fatigue"
    assert eff["SMR"]["change"] < 0  # fast tempo lowers attention


def test_early_drive_balanced_choice_is_a_music_condition():
    rec = fm.recommend_music("awake", 0.9, 90)
    assert rec["condition"] in fm.MUSIC_CONDITIONS


def test_minute_outside_paper_range_rejected():
    assert _raises(ValueError, fm.recommend_music, "awake", 0.9, 60)
    assert _raises(ValueError, fm.recommend_music, "awake", 0.9, 200)


def test_unknown_level_rejected():
    assert _raises(ValueError, fm.recommend_music, "dizzy", 0.9, 125)


def test_curve_resolution_also_works():
    rec = fm.recommend_music("medium_fatigue", 0.9, 125, resolution="curve")
    assert rec["condition"] in fm.MUSIC_CONDITIONS


# --- full pipeline on the sample files --------------------------------------

def test_process_sample_output():
    result = fm.process_app_output(_app_output(), 125)
    recs = result["recommendations"]
    assert [r["window_id"] for r in recs] == [
        "snapshot_alert", "snapshot_medium_fatigue", "snapshot_sleep"]
    assert [r["action"] for r in recs] == ["play_music", "play_music", "stop_and_rest"]
    assert [r["condition"] for r in recs] == ["medium", "fast", None]


def test_blink_ratio_grows_with_fatigue():
    cam = _camera()
    ratios = [fm.blink_duration_ratio(w["eye_metrics"], cam["driver_profile"])
              for w in cam["windows"]]
    assert ratios == sorted(ratios)


def run_all() -> bool:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print("PASS ", name)
        except Exception as err:  # noqa: BLE001 - report every failure
            failed += 1
            print("FAIL ", name, "->", repr(err))
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
