"""Stage 3: EEG and EOG signal processing and feature extraction (MNE + SciPy).

Preprocessing pipeline (per 512 Hz PSG recording):
1. Band-pass filter EEG (0.5-40 Hz) + 50 Hz notch filter (European power line).
2. Band-pass filter EOG-V (0.5-10 Hz for blinks) and EOG-H (0.1-10 Hz + 0.1-0.6 Hz for SEM).
3. Remove eye-blink leakage from EEG using MNE EOGRegression (keeping the A1 reference).

Feature extraction (on 30 s and 60 s windows before each of the 3,064 PVT stimuli):
- EEG (74 features): 5 channels x (4 relative band powers + 3 fatigue ratios) + 2 SMR attention metrics (C3/Cz/C4, 12-15 Hz) x 2 windows.
- EOG (16 features): 4 blink features (EOG-V) + 4 Slow Eye Movement features (EOG-H) x 2 windows.

Run from the repository root:
    python -m tal_drozy_analysis.eeg_eog_features
"""

import numpy as np
import pandas as pd
from mne.preprocessing import EOGRegression
from scipy.signal import find_peaks, peak_widths, welch

from . import config, data_loader, eda_sanity

CACHE_PATH = config.REPO_ROOT / "data" / "processed" / "eeg_eog_features.csv"


def preprocess_psg(raw, regress_camsync=True):
    """Filter EEG/EOG with MNE and remove ocular + Cam-Sync leakage via EOGRegression.

    Parameters
    ----------
    regress_camsync : bool, default True
        If True, includes the hardware ``Cam-Sync`` channel alongside EOG in
        ``EOGRegression`` to remove 15 Hz (30 fps) / 7.5 Hz (15 fps) camera crosstalk.

    Returns a dictionary containing cleaned NumPy arrays (in microvolts, uV):
    - eeg_uV: shape (5, n_samples) for [Fz, Cz, C3, C4, Pz]
    - eog_v_uV: shape (n_samples,) band-passed 0.5-10 Hz (blinks)
    - eog_h_uV: shape (n_samples,) band-passed 0.1-10 Hz (full horizontal EOG)
    - eog_h_sem_uV: shape (n_samples,) band-passed 0.1-0.6 Hz (Slow Eye Movements)
    - sfreq: sampling rate in Hz (512.0)
    """
    keep_chs = config.EEG_CHANNELS + config.EOG_CHANNELS + (["Cam-Sync"] if regress_camsync else [])
    raw_work = raw.copy().pick(keep_chs)
    sfreq = float(raw_work.info["sfreq"])

    # 1. Filter EEG (remove slow drift, muscle noise, and 50 Hz mains interference)
    raw_work.filter(*config.EEG_FILTER_HZ, picks="eeg", verbose="ERROR")
    raw_work.notch_filter(config.POWERLINE_NOTCH_HZ, picks="eeg", verbose="ERROR")

    # 2. Filter EOG channels (and Cam-Sync if used as an artifact regressor)
    raw_work.filter(*config.EOG_BLINK_FILTER_HZ, picks=["EOG-V"], verbose="ERROR")
    raw_work.filter(*config.EOG_TOTAL_BAND_HZ, picks=["EOG-H"], verbose="ERROR")
    if regress_camsync:
        raw_work.filter(*config.EEG_FILTER_HZ, picks=["Cam-Sync"], verbose="ERROR")

    # 3. Remove linear EOG (+ Cam-Sync) leakage from EEG while preserving the A1 reference
    raw_work.set_eeg_reference([], verbose="ERROR")
    artifact_chs = config.EOG_CHANNELS + (["Cam-Sync"] if regress_camsync else [])
    eog_reg = EOGRegression(picks="eeg", picks_artifact=artifact_chs, proj=False).fit(raw_work)
    raw_clean = eog_reg.apply(raw_work)

    # 4. Separate narrow-band 0.1-0.6 Hz horizontal signal for Slow Eye Movements (SEM)
    raw_sem = raw_work.copy().pick(["EOG-H"])
    raw_sem.filter(*config.EOG_SEM_BAND_HZ, picks=["EOG-H"], verbose="ERROR")

    return {
        "eeg_uV": raw_clean.get_data(picks=config.EEG_CHANNELS) * 1e6,
        "eog_v_uV": raw_work.get_data(picks=["EOG-V"])[0] * 1e6,
        "eog_h_uV": raw_work.get_data(picks=["EOG-H"])[0] * 1e6,
        "eog_h_sem_uV": raw_sem.get_data()[0] * 1e6,
        "sfreq": sfreq,
    }


def extract_eeg_window_features(eeg_window_uV, sfreq):
    """Compute relative band powers and 3 fatigue ratios for all 5 EEG channels."""
    # Welch PSD with 4-second windows gives 0.25 Hz frequency resolution
    nperseg = min(int(4 * sfreq), eeg_window_uV.shape[1])
    freqs, psd = welch(eeg_window_uV, fs=sfreq, nperseg=nperseg, axis=-1)

    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_power = np.trapezoid(psd[:, total_mask], freqs[total_mask], axis=-1)
    total_power = np.where(total_power > 0, total_power, 1e-12)

    band_powers = {}
    for band_name, (f_low, f_high) in config.EEG_BANDS_HZ.items():
        mask = (freqs >= f_low) & (freqs <= f_high)
        band_powers[band_name] = np.trapezoid(psd[:, mask], freqs[mask], axis=-1)

    # Relative power (band / total) makes features comparable across subjects
    rel_delta = band_powers["delta"] / total_power
    rel_theta = band_powers["theta"] / total_power
    rel_alpha = band_powers["alpha"] / total_power
    rel_beta = band_powers["beta"] / total_power

    # Classic drowsiness spectral ratios
    eps = 1e-12
    theta_alpha_ratio = band_powers["theta"] / (band_powers["alpha"] + eps)
    alpha_beta_ratio = band_powers["alpha"] / (band_powers["beta"] + eps)
    theta_alpha_beta_ratio = (band_powers["theta"] + band_powers["alpha"]) / (band_powers["beta"] + eps)

    # Stack as (5 channels, 7 features) then flatten to 35 features
    stacked = np.column_stack([
        rel_delta, rel_theta, rel_alpha, rel_beta,
        theta_alpha_ratio, alpha_beta_ratio, theta_alpha_beta_ratio,
    ])

    # SMR (12-15 Hz) attention metrics averaged across central channels (C3, Cz, C4)
    smr_idx = [config.EEG_CHANNELS.index(ch) for ch in config.SMR_CHANNELS]
    smr_mask = (freqs >= config.SMR_BAND_HZ[0]) & (freqs <= config.SMR_BAND_HZ[1])
    smr_power = np.trapezoid(psd[smr_idx][:, smr_mask], freqs[smr_mask], axis=-1)
    smr_rel_power = float(np.mean(smr_power / total_power[smr_idx]))
    smr_amp_uV = float(np.mean(np.sqrt(np.maximum(smr_power, 0.0))))

    return np.concatenate([stacked.ravel(), [smr_rel_power, smr_amp_uV]])


def detect_eog_blinks(eog_v_uV, sfreq):
    """Detect eye blinks from vertical EOG (EOG-V) using adaptive MAD thresholds.

    Automatically handles sessions where EOG-V blinks point downward (e.g., 5-2, 5-3).
    Returns a DataFrame with peak_s, duration_s, and amplitude_uV.
    
    when the eyelid closes, the EOG-V signal rises (positive). 
    peak_s = when the blink happened
    duration_s = total time of blink 
    """
    sig = eog_v_uV - np.median(eog_v_uV)

    # Flip polarity if blinks deflect predominantly downward in this session
    p01, p99 = np.percentile(sig, [1, 99])
    if abs(p01) > abs(p99) * 1.2:
        sig = -sig

    # Robust noise estimate (MAD scaled to standard deviation)
    mad_sigma = 1.4826 * np.median(np.abs(sig))
    height_thresh = max(50.0, 3.5 * mad_sigma)
    prom_thresh = max(40.0, 2.5 * mad_sigma)
    min_distance = int(0.25 * sfreq)  # At least 250 ms between separate blinks

    peaks, _ = find_peaks(sig, height=height_thresh, prominence=prom_thresh, distance=min_distance)
    if len(peaks) == 0:
        return pd.DataFrame(columns=["peak_s", "duration_s", "amplitude_uV"])

    # Measure blink width at 75% down from peak (captures full blink duration cleanly)
    widths_samples = peak_widths(sig, peaks, rel_height=0.75)[0]
    return pd.DataFrame({
        "peak_s": peaks / sfreq,
        "duration_s": widths_samples / sfreq,
        "amplitude_uV": sig[peaks],
    })


def extract_eog_window_features(eog_h_win_uV, eog_h_sem_win_uV, blinks_df, end_time_s, window_s, sfreq):
    """Extract 8 EOG features (4 EOG-V blink features + 4 EOG-H SEM features)."""
    start_time_s = end_time_s - window_s

    # --- 1. EOG-V blink features ---
    in_win = (blinks_df["peak_s"] >= start_time_s) & (blinks_df["peak_s"] <= end_time_s)
    win_blinks = blinks_df[in_win]

    blink_rate_per_min = len(win_blinks) * (60.0 / window_s)
    if len(win_blinks) > 0:
        blink_dur_mean = float(win_blinks["duration_s"].mean())
        blink_amp_mean = float(win_blinks["amplitude_uV"].mean())
        slow_blink_count = float(np.sum(win_blinks["duration_s"] >= config.EOG_SLOW_BLINK_MIN_S))
    else:
        blink_dur_mean = 0.0
        blink_amp_mean = 0.0
        slow_blink_count = 0.0

    # --- 2. EOG-H Slow Eye Movement (SEM, 0.1-0.6 Hz) features ---
    # Use 10-second Welch segments for fine low-frequency resolution (0.1 Hz steps)
    nperseg = min(int(10 * sfreq), len(eog_h_win_uV))
    freqs, psd = welch(eog_h_win_uV, fs=sfreq, nperseg=nperseg)

    sem_mask = (freqs >= config.EOG_SEM_BAND_HZ[0]) & (freqs <= config.EOG_SEM_BAND_HZ[1])
    tot_mask = (freqs >= config.EOG_TOTAL_BAND_HZ[0]) & (freqs <= config.EOG_TOTAL_BAND_HZ[1])

    sem_power = float(np.trapezoid(psd[sem_mask], freqs[sem_mask]))
    tot_power = float(np.trapezoid(psd[tot_mask], freqs[tot_mask]))

    sem_log_power = float(np.log10(sem_power + 1e-12))
    sem_rel_power = sem_power / (tot_power + 1e-12)
    sem_rms_uV = float(np.sqrt(np.mean(eog_h_sem_win_uV ** 2)))
    sem_active_frac = float(np.mean(np.abs(eog_h_sem_win_uV) > config.EOG_SEM_AMP_THRESH_UV))

    return np.array([
        blink_rate_per_min,
        blink_dur_mean,
        blink_amp_mean,
        slow_blink_count,
        sem_log_power,
        sem_rel_power,
        sem_rms_uV,
        sem_active_frac,
    ])


def get_eeg_feature_names():
    """Return ordered list of all 74 EEG feature names (70 band/ratio + 4 SMR attention)."""
    metrics = [
        "rel_delta", "rel_theta", "rel_alpha", "rel_beta",
        "ratio_theta_alpha", "ratio_alpha_beta", "ratio_theta_alpha_beta",
    ]
    names = []
    for win in config.PSG_WINDOWS_S:
        for ch in config.EEG_CHANNELS:
            for m in metrics:
                names.append(f"w{win}s_eeg_{ch}_{m}")
        names.append(f"w{win}s_eeg_smr_rel_power")
        names.append(f"w{win}s_eeg_smr_amp_uV")
    return names


def get_eog_feature_names():
    """Return ordered list of all 16 EOG feature names."""
    metrics = [
        "blink_rate_per_min", "blink_dur_mean_s", "blink_amp_mean_uV", "slow_blink_count",
        "sem_log_power", "sem_rel_power", "sem_rms_uV", "sem_active_frac",
    ]
    return [
        f"w{win}s_eog_{m}"
        for win in config.PSG_WINDOWS_S
        for m in metrics
    ]


def build_eeg_eog_dataset(save_cache=True):
    """Extract all 3,064 x 86 EEG+EOG features across all 36 sessions."""
    available_sessions, _ = data_loader.get_available_sessions()
    kss_df = data_loader.load_kss()
    eeg_cols = get_eeg_feature_names()
    eog_cols = get_eog_feature_names()
    all_feat_cols = eeg_cols + eog_cols

    rows = []
    for subj, sess in available_sessions:
        pvt_df = data_loader.load_pvt(subj, sess)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = eda_sanity.compute_post_1min_mean_rt(stim_times, rts)

        raw = data_loader.load_psg(subj, sess, preload=True)
        psg = preprocess_psg(raw)
        sfreq = psg["sfreq"]
        blinks_df = detect_eog_blinks(psg["eog_v_uV"], sfreq)
        n_samples = psg["eeg_uV"].shape[1]

        kss_val = kss_df[(kss_df["subject"] == subj) & (kss_df["session"] == sess)]["kss"].iloc[0]

        # Exact same 3,064 stimuli as Stage 2 (stim_time >= 60 s)
        for stim_idx in np.flatnonzero(stim_times >= max(config.PRE_STIMULUS_WINDOWS_S)):
            t_stim = float(stim_times[stim_idx])
            eeg_vecs = []
            eog_vecs = []

            for win_s in config.PSG_WINDOWS_S:
                i_start = max(0, int(round((t_stim - win_s) * sfreq)))
                i_end = min(n_samples, int(round(t_stim * sfreq)))

                eeg_vecs.append(extract_eeg_window_features(psg["eeg_uV"][:, i_start:i_end], sfreq))
                eog_vecs.append(extract_eog_window_features(
                    psg["eog_h_uV"][i_start:i_end],
                    psg["eog_h_sem_uV"][i_start:i_end],
                    blinks_df, t_stim, win_s, sfreq,
                ))

            feat_vec = np.concatenate(eeg_vecs + eog_vecs)
            row = {
                "subject": subj,
                "session": sess,
                "stimulus_time_s": t_stim,
                "rt_ms": float(rts[stim_idx]),
                "post_1min_mean_rt_ms": float(post_mean_rt[stim_idx]),
                "label": int(post_mean_rt[stim_idx] >= config.LAPSE_THRESHOLD_MS),
                "kss": kss_val,
            }
            for col, val in zip(all_feat_cols, feat_vec):
                row[col] = float(val)
            rows.append(row)

    dataset_df = pd.DataFrame(rows)
    if save_cache:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        dataset_df.to_csv(CACHE_PATH, index=False)

    return dataset_df


def load_eeg_eog_dataset(rebuild=False):
    """Load cached 3,064 x 86 EEG+EOG dataset, or build it if missing."""
    if not rebuild and CACHE_PATH.exists():
        return pd.read_csv(CACHE_PATH)
    return build_eeg_eog_dataset(save_cache=True)


if __name__ == "__main__":
    df = build_eeg_eog_dataset(save_cache=True)
    feat_cols = get_eeg_feature_names() + get_eog_feature_names()
    print(f"Built EEG+EOG dataset: shape={df.shape}")
    print(f"EEG features: {len(get_eeg_feature_names())} | EOG features: {len(get_eog_feature_names())}")
    print(f"Any NaN in {len(feat_cols)} features: {df[feat_cols].isna().any().any()}")

    # Physiological sanity check: do key drowsiness markers rise from PVT 1 -> PVT 3?
    check_cols = [
        "w60s_eeg_Pz_rel_alpha",
        "w60s_eeg_Fz_rel_theta",
        "w60s_eeg_Pz_ratio_theta_alpha_beta",
        "w60s_eog_sem_rel_power",
        "w60s_eog_blink_dur_mean_s",
    ]
    print("\nPhysiological sanity check (mean across PVT sessions 1 -> 2 -> 3):")
    print(df.groupby("session")[check_cols].mean().round(4))
