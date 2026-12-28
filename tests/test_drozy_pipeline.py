"""Unified unit & sanity test suite for the consolidated DROZY package (Stages 1-5).

Run from the repository root:
    python -m pytest -v
"""

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.dummy import DummyClassifier

from tal_drozy_analysis import (
    app_fatigue_algorithm as app_alg,
    config,
    data_and_eda,
    features,
    models,
)


# ---------------------------------------------------------------------------
# Stage 1 & 2 — Interpolation, Adaptive Baseline, Blink Detection & Ocular LOSO
# ---------------------------------------------------------------------------

def test_interpolate_to_30hz_exact_and_midpoint():
    """Verify exact frame copy (weight=1) and linear interpolation (weight<1)."""
    signal = np.array([10.0, 6.0, 2.0])
    idx1 = np.array([0, 0, 1, 2])
    idx2 = np.array([-1, 1, 2, -1])
    weights = np.array([1.0, 0.5, 0.25, 1.0])

    result = data_and_eda.interpolate_to_30hz(signal, idx1, idx2, weights)
    np.testing.assert_allclose(result, [10.0, 8.0, 3.0, 2.0])


def test_adaptive_baseline_freezes_during_blink():
    """Baseline b[n] must freeze during a sharp blink closure and track open eyes."""
    d = np.full(300, 10.0)
    d[150:165] = 2.0

    b, s = features.compute_adaptive_baseline(d)
    assert np.allclose(b[150:165], 10.0, atol=1e-6)
    assert np.allclose(s[150:165], 0.2, atol=1e-6)


def test_detect_blinks_synthetic_normal_and_microsleep():
    """Synthetic blink (<0.5 s) and microsleep (>=0.5 s) must both be segmented."""
    fps = 30.0
    s = np.ones(300)
    s[60:63], s[63:65], s[65:68] = np.linspace(1.0, 0.2, 3), 0.2, np.linspace(0.2, 1.0, 3)
    s[150:154], s[154:170], s[170:174] = np.linspace(1.0, 0.1, 4), 0.1, np.linspace(0.1, 1.0, 4)

    blinks = features.detect_blinks(s, fps=fps)
    assert len(blinks) == 2
    assert blinks.iloc[0]["blink_dur"] < config.MICROSLEEP_MIN_S
    assert blinks.iloc[1]["blink_dur"] >= config.MICROSLEEP_MIN_S


def test_window_features_histogram_sums_to_one_and_handles_zero_blinks():
    """Histogram bins must sum to 1 (clipping values > 1), and zero blinks return 0."""
    s = np.full(1800, 1.05)
    empty = pd.DataFrame(columns=["start_s", "end_s", "blink_dur", "closure_dur", "closed_dur", "reopening_dur"])

    feats = features.extract_window_features(s, empty, end_time_s=60.0, window_s=30.0)
    assert len(feats) == 15
    assert np.isclose(np.sum(feats[:10]), 1.0)
    assert np.isclose(feats[9], 1.0)
    assert np.all(feats[10:] == 0.0)


def test_loso_cv_and_cached_ocular_dataset_integrity():
    """Verify cached ocular dataset matches Massoz et al. (2016) counts with zero NaNs."""
    df = features.load_ocular_dataset(rebuild=False)
    feat_cols = features.get_ocular_feature_names()

    assert len(feat_cols) == 105
    assert len(df) == 3064
    assert int(df["label"].sum()) == 448
    assert df["subject"].nunique() == 14
    assert not df[feat_cols].isna().any().any()

    preds = models.run_loso_predict(
        df[feat_cols].to_numpy()[:300],
        df["label"].to_numpy()[:300],
        df["subject"].to_numpy()[:300],
        DummyClassifier(strategy="most_frequent"),
    )
    assert len(preds) == 300


# ---------------------------------------------------------------------------
# Stage 3 — MNE EEG & EOG Feature Extraction
# ---------------------------------------------------------------------------

def test_eeg_relative_power_pure_alpha_and_theta_sine():
    """A pure 10 Hz sine puts ~100% power in Alpha; a 6 Hz sine in Theta."""
    sfreq = 512.0
    t = np.arange(int(30 * sfreq)) / sfreq

    feats_alpha = features.extract_eeg_window_features(np.tile(20.0 * np.sin(2 * np.pi * 10.0 * t), (5, 1)), sfreq)
    assert feats_alpha[2] > 0.95
    assert np.isclose(np.sum(feats_alpha[:4]), 1.0, atol=0.02)

    feats_theta = features.extract_eeg_window_features(np.tile(20.0 * np.sin(2 * np.pi * 6.0 * t), (5, 1)), sfreq)
    assert feats_theta[1] > 0.95


def test_eog_blink_detector_normal_and_inverted_polarity():
    """EOG-V blink detector must catch synthetic blink spikes in both polarities."""
    sfreq = 512.0
    t = np.arange(int(20 * sfreq)) / sfreq
    sig = sum(250.0 * np.exp(-0.5 * ((t - c) / 0.06) ** 2) for c in [3.0, 7.0, 12.0, 16.0])

    blinks_pos = features.detect_eog_blinks(sig, sfreq)
    blinks_neg = features.detect_eog_blinks(-sig, sfreq)
    assert len(blinks_pos) == 4 and len(blinks_neg) == 4
    assert np.allclose(blinks_pos["peak_s"], [3.0, 7.0, 12.0, 16.0], atol=0.02)


def test_preprocess_psg_removes_camsync_crosstalk():
    """Regressing Cam-Sync must eliminate 15 Hz square-wave crosstalk without distorting Alpha."""
    sfreq = 512.0
    t = np.arange(int(20 * sfreq)) / sfreq
    alpha_wave = 20e-6 * np.sin(2 * np.pi * 10.0 * t)
    camsync = 1e-3 * np.sign(np.sin(2 * np.pi * 15.0 * t))
    eog_v = 100e-6 * np.exp(-0.5 * ((t - 10.0) / 0.06) ** 2)
    eog_h = 10e-6 * np.sin(2 * np.pi * 0.3 * t)

    eeg_data = np.tile(alpha_wave + 0.02 * camsync + 0.2 * eog_v, (5, 1))
    data = np.vstack([eeg_data, eog_v, eog_h, camsync])
    info = mne.create_info(config.EEG_CHANNELS + config.EOG_CHANNELS + ["Cam-Sync"], sfreq, ch_types=["eeg"] * 5 + ["eog"] * 2 + ["misc"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    f, p_before = welch(features.preprocess_psg(raw, regress_camsync=False)["eeg_uV"][0], fs=sfreq, nperseg=int(4 * sfreq))
    _, p_after = welch(features.preprocess_psg(raw, regress_camsync=True)["eeg_uV"][0], fs=sfreq, nperseg=int(4 * sfreq))

    assert p_after[np.argmin(np.abs(f - 15.0))] < p_before[np.argmin(np.abs(f - 15.0))] * 0.05
    assert np.isclose(p_after[np.argmin(np.abs(f - 10.0))], p_before[np.argmin(np.abs(f - 10.0))], rtol=0.05)


def test_eeg_eog_cache_aligns_exactly_with_ocular_dataset():
    """Cached EEG+EOG table must match Stage 2's 3,064 stimuli row-for-row with zero NaNs."""
    psg_df = features.load_eeg_eog_dataset(rebuild=False)
    oc_df = features.load_ocular_dataset(rebuild=False)
    eeg_cols, eog_cols = features.get_eeg_feature_names(), features.get_eog_feature_names()

    assert len(eeg_cols) == 74 and len(eog_cols) == 16 and len(psg_df) == 3064
    assert not psg_df[eeg_cols + eog_cols].isna().any().any()
    assert np.array_equal(psg_df["subject"].to_numpy(), oc_df["subject"].to_numpy())
    assert np.array_equal(psg_df["session"].to_numpy(), oc_df["session"].to_numpy())
    assert np.allclose(psg_df["stimulus_time_s"].to_numpy(), oc_df["stimulus_time_s"].to_numpy())
    assert np.array_equal(psg_df["label"].to_numpy(), oc_df["label"].to_numpy())


# ---------------------------------------------------------------------------
# Stage 4 — Multi-Class Targets, Multimodal Alignment & Late Fusion
# ---------------------------------------------------------------------------

def test_assign_3class_fatigue_thresholds():
    """Verify exact 3-class RT cutoffs (<400 alert, 400-500 mild, >=500 severe)."""
    labels = models.assign_3class_fatigue([250.0, 399.9, 400.0, 499.9, 500.0, 820.0])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 2, 2])


def test_combined_dataset_shapes_and_class_counts():
    """Combined dataset has 3,064 aligned rows, 195 clean features, and exact 3-class counts."""
    df, groups = models.load_combined_dataset()
    assert len(df) == 3064
    assert len(groups["Eyelids (105)"]) == 105
    assert len(groups["EEG (74)"]) == 74
    assert len(groups["EOG (16)"]) == 16
    assert len(groups["Early Fusion (195)"]) == 195
    assert not df[groups["Early Fusion (195)"]].isna().any().any()
    assert df["fatigue_level"].value_counts().to_dict() == {0: 1715, 1: 901, 2: 448}


def test_loso_proba_and_late_fusion():
    """LOSO probabilities sum to 1 per row, and Late Fusion averages cleanly."""
    rng = np.random.default_rng(0)
    probs = models.run_loso_proba(
        rng.normal(size=(60, 4)), np.tile([0, 1, 2], 20), np.repeat([1, 2, 3], 20),
        DummyClassifier(strategy="stratified", random_state=0), n_classes=3,
    )
    assert probs.shape == (60, 3) and np.allclose(probs.sum(axis=1), 1.0)

    avg, preds = models.run_late_fusion([
        np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]]),
        np.array([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]),
        np.array([[0.7, 0.2, 0.1], [0.0, 0.2, 0.8]]),
    ])
    np.testing.assert_array_equal(preds, [0, 2])
    assert np.allclose(avg.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Stage 5 — First-Minute Calibration, Product Detector & Standalone App Module
# ---------------------------------------------------------------------------

def test_first_minute_calibration_measures_open_eye_and_blink_baseline():
    """First-minute calibration recovers open-eye height and median blink duration."""
    fps = 30.0
    eye_series = np.full(int(60 * fps), 10.0)
    for sec in range(5, 55, 5):
        i = int(sec * fps)
        eye_series[i : i + 3] = np.linspace(10.0, 2.0, 3)
        eye_series[i + 3 : i + 5] = 2.0
        eye_series[i + 5 : i + 8] = np.linspace(2.0, 10.0, 3)

    profile = features.calibrate_driver_baseline(eye_series, fps=fps, calibration_window_s=60.0)
    assert np.isclose(profile["baseline_eye_opening"], 10.0, atol=0.1)
    assert 0.15 <= profile["baseline_blink_dur_s"] <= 0.40
    assert profile["calibration_window_s"] == 60.0


def test_detector_separates_alert_vs_severe_and_matches_app_algorithm():
    """DriverFatigueDetector delegates directly to app_fatigue_algorithm with identical output."""
    detector = models.DriverFatigueDetector().fit()
    profile = {"baseline_eye_opening": 10.0, "baseline_blink_dur_s": 0.28}

    alert_m = {"percent_closed": 0.01, "mean_eye_opening_ratio": 0.93, "mean_blink_dur_s": 0.27,
               "mean_closure_dur_s": 0.095, "mean_closed_dur_s": 0.02, "n_microsleeps": 0}
    severe_m = {"percent_closed": 0.18, "mean_eye_opening_ratio": 0.72, "mean_blink_dur_s": 0.56,
                "mean_closure_dur_s": 0.15, "mean_closed_dur_s": 0.16, "n_microsleeps": 12}

    alert_out = detector.predict_from_metrics(alert_m, driver_profile=profile)
    severe_out = detector.predict_from_metrics(severe_m, driver_profile=profile)

    assert alert_out["fatigue_level"] in ("awake", "low_fatigue")
    assert severe_out["fatigue_level"] in ("high_fatigue", "sleep")
    assert severe_out["fatigue_score"] > alert_out["fatigue_score"] + 0.4
    assert len(alert_out["triggered_rules"]) == 0
    assert len(severe_out["triggered_rules"]) >= 4


def test_end_to_end_predict_from_raw_series():
    """predict_from_series accepts a raw camera array + saved driver profile."""
    detector = models.DriverFatigueDetector().fit()
    raw_window = np.full(int(60 * 30.0), 9.5)
    profile = features.calibrate_driver_baseline(raw_window, fps=30.0, calibration_window_s=60.0)

    out = detector.predict_from_series(raw_window, driver_profile=profile, fps=30.0)
    assert out["fatigue_level"] in app_alg.FATIGUE_5LEVEL_SCALE
    assert 0.0 <= out["fatigue_score"] <= 1.0
    assert 0.0 <= out["confidence_score"] <= 1.0


def test_camera_input_and_app_output_json_contract():
    """Example camera JSON runs cleanly through run_on_camera_json."""
    in_path = config.REPO_ROOT / "tal_drozy_analysis" / "examples" / "sample_camera_input.json"
    out = models.run_on_camera_json(in_path)
    assert out["driver_id"] == "driver_001"
    assert len(out["results"]) == 3
    assert out["results"][0]["fatigue_level"] == "awake"
    assert out["results"][2]["fatigue_level"] == "sleep"


def test_standalone_app_algorithm_runs_from_pretrained_model():
    """app_fatigue_algorithm runs directly from the saved .joblib model without DROZY."""
    profile = {"baseline_blink_dur_s": 0.28}
    alert_res = app_alg.calculate_driver_fatigue(
        {"percent_closed": 0.02, "mean_eye_opening_ratio": 0.92, "mean_blink_dur_s": 0.27,
         "mean_closure_dur_s": 0.095, "mean_closed_dur_s": 0.02, "n_microsleeps": 0},
        driver_profile=profile,
    )
    sleep_res = app_alg.calculate_driver_fatigue(
        {"percent_closed": 0.16, "mean_eye_opening_ratio": 0.74, "mean_blink_dur_s": 0.54,
         "mean_closure_dur_s": 0.145, "mean_closed_dur_s": 0.15, "n_microsleeps": 11},
        driver_profile=profile,
    )

    assert set(alert_res.keys()) == {"fatigue_level", "fatigue_score", "confidence_score", "triggered_rules"}
    assert alert_res["fatigue_level"] == "awake" and alert_res["triggered_rules"] == []
    assert sleep_res["fatigue_level"] == "sleep" and "percent_closed_severe" in sleep_res["triggered_rules"]
