"""Unit and sanity tests for Stage 3 (MNE EEG & EOG feature extraction).

Run from the repository root:
    python -m pytest -v
"""

import numpy as np

from tal_drozy_analysis import eeg_eog_features, ocular_features


def test_eeg_relative_power_pure_alpha_and_theta_sine():
    """A pure 10 Hz sine must put ~100% power in Alpha; a 6 Hz sine in Theta."""
    sfreq = 512.0
    t = np.arange(int(30 * sfreq)) / sfreq

    # 5 identical channels of 10 Hz (Alpha) sine wave
    alpha_sig = np.tile(20.0 * np.sin(2 * np.pi * 10.0 * t), (5, 1))
    feats_alpha = eeg_eog_features.extract_eeg_window_features(alpha_sig, sfreq)
    # Channel 0 layout: [rel_delta, rel_theta, rel_alpha, rel_beta, th/al, al/be, (th+al)/be]
    assert feats_alpha[2] > 0.95  # rel_alpha ~ 1.0
    assert np.isclose(np.sum(feats_alpha[:4]), 1.0, atol=0.02)

    # 5 identical channels of 6 Hz (Theta) sine wave
    theta_sig = np.tile(20.0 * np.sin(2 * np.pi * 6.0 * t), (5, 1))
    feats_theta = eeg_eog_features.extract_eeg_window_features(theta_sig, sfreq)
    assert feats_theta[1] > 0.95  # rel_theta ~ 1.0


def test_eog_blink_detector_normal_and_inverted_polarity():
    """EOG-V blink detector must catch Gaussian blink spikes in both polarities."""
    sfreq = 512.0
    t = np.arange(int(20 * sfreq)) / sfreq
    sig = np.zeros_like(t)

    # Add 4 synthetic blinks at t = 3, 7, 12, 16 s (peak 250 uV, width ~0.2 s)
    for center in [3.0, 7.0, 12.0, 16.0]:
        sig += 250.0 * np.exp(-0.5 * ((t - center) / 0.06) ** 2)

    blinks_pos = eeg_eog_features.detect_eog_blinks(sig, sfreq)
    blinks_neg = eeg_eog_features.detect_eog_blinks(-sig, sfreq)

    assert len(blinks_pos) == 4
    assert len(blinks_neg) == 4
    assert np.allclose(blinks_pos["peak_s"], [3.0, 7.0, 12.0, 16.0], atol=0.02)


def test_preprocess_psg_removes_camsync_crosstalk():
    """Regressing Cam-Sync must reduce 15 Hz square-wave crosstalk without distorting Alpha."""
    import mne
    from scipy.signal import welch
    from tal_drozy_analysis import config

    sfreq = 512.0
    t = np.arange(int(20 * sfreq)) / sfreq

    # Synthetic 10 Hz Alpha brain wave + 15 Hz Cam-Sync square wave leaking into EEG
    alpha_wave = 20e-6 * np.sin(2 * np.pi * 10.0 * t)
    camsync = 1e-3 * np.sign(np.sin(2 * np.pi * 15.0 * t))
    eog_v = 100e-6 * np.exp(-0.5 * ((t - 10.0) / 0.06) ** 2)
    eog_h = 10e-6 * np.sin(2 * np.pi * 0.3 * t)

    # All 5 EEG channels contain real Alpha + leaked Cam-Sync + leaked EOG-V
    eeg_data = np.tile(alpha_wave + 0.02 * camsync + 0.2 * eog_v, (5, 1))
    data = np.vstack([eeg_data, eog_v, eog_h, camsync])

    ch_names = config.EEG_CHANNELS + config.EOG_CHANNELS + ["Cam-Sync"]
    ch_types = ["eeg"] * 5 + ["eog"] * 2 + ["misc"]
    info = mne.create_info(ch_names, sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    psg_no_cs = eeg_eog_features.preprocess_psg(raw, regress_camsync=False)
    psg_with_cs = eeg_eog_features.preprocess_psg(raw, regress_camsync=True)

    f, p_before = welch(psg_no_cs["eeg_uV"][0], fs=sfreq, nperseg=int(4 * sfreq))
    _, p_after = welch(psg_with_cs["eeg_uV"][0], fs=sfreq, nperseg=int(4 * sfreq))

    i15 = np.argmin(np.abs(f - 15.0))
    i10 = np.argmin(np.abs(f - 10.0))

    assert p_after[i15] < p_before[i15] * 0.05  # 15 Hz spike nearly eliminated
    assert np.isclose(p_after[i10], p_before[i10], rtol=0.05)  # 10 Hz Alpha preserved


def test_eeg_eog_cache_aligns_exactly_with_ocular_dataset():
    """Cached EEG+EOG table must match Stage 2's 3,064 stimuli row-for-row with zero NaNs."""
    psg_df = eeg_eog_features.load_eeg_eog_dataset(rebuild=False)
    oc_df = ocular_features.load_ocular_dataset(rebuild=False)

    eeg_cols = eeg_eog_features.get_eeg_feature_names()
    eog_cols = eeg_eog_features.get_eog_feature_names()

    assert len(eeg_cols) == 74
    assert len(eog_cols) == 16
    assert len(psg_df) == 3064
    assert not psg_df[eeg_cols + eog_cols].isna().any().any()

    # Exact row-by-row stimulus alignment with Stage 2 ocular dataset
    assert np.array_equal(psg_df["subject"].to_numpy(), oc_df["subject"].to_numpy())
    assert np.array_equal(psg_df["session"].to_numpy(), oc_df["session"].to_numpy())
    assert np.allclose(psg_df["stimulus_time_s"].to_numpy(), oc_df["stimulus_time_s"].to_numpy())
    assert np.array_equal(psg_df["label"].to_numpy(), oc_df["label"].to_numpy())
