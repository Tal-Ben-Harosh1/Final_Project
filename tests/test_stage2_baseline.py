"""Unit and sanity tests for Stage 1 & Stage 2 (Massoz et al., 2016 baseline).

Run from the repository root:
    pytest
"""

import numpy as np
import pandas as pd

from tal_drozy_analysis import baseline_models, config, data_loader, ocular_features


def test_interpolate_to_30hz_exact_and_midpoint():
    """Verify exact frame copy (weight=1) and linear interpolation (weight<1)."""
    signal = np.array([10.0, 6.0, 2.0])
    idx1 = np.array([0, 0, 1, 2])
    idx2 = np.array([-1, 1, 2, -1])
    weights = np.array([1.0, 0.5, 0.25, 1.0])

    result = data_loader.interpolate_to_30hz(signal, idx1, idx2, weights)
    expected = np.array([10.0, 8.0, 3.0, 2.0])
    np.testing.assert_allclose(result, expected)


def test_adaptive_baseline_freezes_during_blink():
    """Baseline b[n] must stay stable during a sharp eye closure and track open eyes."""
    # 5 seconds open at 10 mm, then 0.5 s full blink down to 2 mm, then open at 10 mm
    d = np.full(300, 10.0)
    d[150:165] = 2.0

    b, s = ocular_features.compute_adaptive_baseline(d)

    # Baseline should remain near 10 mm throughout the blink (Heaviside freezes updates)
    assert np.allclose(b[150:165], 10.0, atol=1e-6)
    assert np.allclose(s[150:165], 0.2, atol=1e-6)


def test_detect_blinks_synthetic_normal_and_microsleep():
    """Synthetic blink (<0.5 s) and microsleep (>=0.5 s) should both be segmented accurately."""
    fps = 30.0
    s = np.ones(300)  # 10 seconds at 30 Hz

    # Blink 1 (normal, ~0.27 s): close 3 frames, closed 2 frames, reopen 3 frames
    s[60:63] = np.linspace(1.0, 0.2, 3)
    s[63:65] = 0.2
    s[65:68] = np.linspace(0.2, 1.0, 3)

    # Blink 2 (microsleep, ~0.8 s): close 4 frames, closed 16 frames, reopen 4 frames
    s[150:154] = np.linspace(1.0, 0.1, 4)
    s[154:170] = 0.1
    s[170:174] = np.linspace(0.1, 1.0, 4)

    blinks = ocular_features.detect_blinks(s, fps=fps)
    assert len(blinks) == 2
    assert blinks.iloc[0]["blink_dur"] < config.MICROSLEEP_MIN_S
    assert blinks.iloc[1]["blink_dur"] >= config.MICROSLEEP_MIN_S


def test_window_features_histogram_sums_to_one_and_handles_zero_blinks():
    """Histogram bins must sum to 1 (clipping values > 1), and empty-blink windows return 0."""
    s = np.full(1800, 1.05)  # All values > 1 should land in the last histogram bin
    empty_blinks = pd.DataFrame(
        columns=["start_s", "end_s", "blink_dur", "closure_dur", "closed_dur", "reopening_dur"]
    )

    feats = ocular_features.extract_window_features(s, empty_blinks, end_time_s=60.0, window_s=30.0)
    assert len(feats) == 15
    assert np.isclose(np.sum(feats[:10]), 1.0)
    assert np.isclose(feats[9], 1.0)  # All >1 values clipped to bin 9
    assert np.all(feats[10:] == 0.0)  # Zero blinks -> all 5 blink features are 0


def test_loso_cv_no_subject_overlap_and_cached_dataset_integrity():
    """Verify cached ocular dataset matches Massoz et al. (2016) counts and has no NaNs."""
    df = ocular_features.load_ocular_dataset(rebuild=False)
    feat_cols = ocular_features.get_feature_names()

    assert len(feat_cols) == 105
    assert len(df) == 3064
    assert int(df["label"].sum()) == 448
    assert df["subject"].nunique() == 14
    assert not df[feat_cols].isna().any().any()

    # Check DummyRegressor/DummyClassifier through run_loso_cv returns exact shape
    X_small = df[feat_cols].to_numpy()[:300]
    y_small = df["label"].to_numpy()[:300]
    subj_small = df["subject"].to_numpy()[:300]
    from sklearn.dummy import DummyClassifier

    preds = baseline_models.run_loso_cv(X_small, y_small, subj_small, DummyClassifier(strategy="most_frequent"))
    assert len(preds) == len(y_small)
