"""Unit and sanity tests for Stage 4 (multimodal fusion, 3-class fatigue, team interface).

Run from the repository root:
    python -m pytest -v
"""

import numpy as np
from sklearn.dummy import DummyClassifier

from tal_drozy_analysis import multimodal_models


def test_assign_3class_fatigue_thresholds():
    """Verify exact 3-class RT cutoffs (<400 alert, 400-500 mild, >=500 severe)."""
    rts = np.array([250.0, 399.9, 400.0, 499.9, 500.0, 820.0])
    labels = multimodal_models.assign_3class_fatigue(rts)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 2, 2])


def test_combined_dataset_shapes_and_class_counts():
    """Combined dataset must have 3,064 aligned rows, 195 clean features, and exact 3-class counts."""
    df, groups = multimodal_models.load_combined_dataset()
    all_cols = groups["Early Fusion (195)"]

    assert len(df) == 3064
    assert len(groups["Eyelids (105)"]) == 105
    assert len(groups["EEG (74)"]) == 74
    assert len(groups["EOG (16)"]) == 16
    assert len(all_cols) == 195
    assert not df[all_cols].isna().any().any()

    counts = df["fatigue_level"].value_counts().to_dict()
    assert counts == {0: 1715, 1: 901, 2: 448}


def test_loso_proba_and_late_fusion():
    """LOSO probabilities must sum to 1 per row, and Late Fusion averages cleanly."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = np.tile([0, 1, 2], 20)
    subjects = np.repeat([1, 2, 3], 20)

    probs = multimodal_models.run_loso_proba(
        X, y, subjects, DummyClassifier(strategy="stratified", random_state=0), n_classes=3
    )
    assert probs.shape == (60, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)

    p1 = np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]])
    p2 = np.array([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]])
    p3 = np.array([[0.7, 0.2, 0.1], [0.0, 0.2, 0.8]])
    avg, preds = multimodal_models.run_late_fusion([p1, p2, p3])
    np.testing.assert_array_equal(preds, [0, 2])
    assert np.allclose(avg.sum(axis=1), 1.0)


def test_team_interface_output_schema():
    """Team interface output must include fatigue levels, confidence, attention, and details."""
    out = multimodal_models.format_team_interface_output(
        time_window=(120.0, 180.0),
        probs_3class=[0.1, 0.2, 0.7],
        modality_severe_probs={"Eyelids": 0.75, "EEG": 0.60, "EOG": 0.65},
        microsleeps_60s=4,
        eeg_r_raw=2.8,
        eeg_r_personal=1.38,
        smr_rel_power=0.035,
        smr_amp_uV=2.6,
        smr_personal_ratio=0.58,
    )
    assert out["fatigue_level_3class"] == "severe_fatigue"
    assert out["fatigue_level_li_5class"] == "sleep"  # score = 0.5*0.2 + 1.0*0.7 = 0.80
    assert out["attention_level"] == "inattention"
    assert 0.0 <= out["fatigue_score"] <= 1.0
    assert 0.0 <= out["confidence_score"] <= 1.0
    assert "eeg_R_personal" in out["details"]
    assert "eeg_smr_rel_pct" in out["details"]
