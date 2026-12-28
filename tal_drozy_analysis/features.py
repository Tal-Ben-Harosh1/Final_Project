"""Signal processing and feature extraction for DROZY (Ocular + MNE EEG/EOG + Camera).

Combines three feature pipelines aligned to the exact same 3,064 PVT stimuli:
1. Ocular (Massoz et al., 2016): 3D eye opening d[n], causal adaptive baseline b[n],
   blink segmentation from ds/dt -> 105 features across 7 pre-stimulus windows.
2. EEG & EOG (MNE + SciPy): 0.5-40 Hz + 50 Hz notch + EOGRegression (EOG + Cam-Sync),
   Welch relative band powers, fatigue ratios, SMR attention, EOG blinks & SEM -> 90 features.
3. Compact Product Camera Features: first-minute driver calibration and 7 compact eye metrics.

Run from the repository root to verify/rebuild cached feature CSVs:
    python -m tal_drozy_analysis.features
"""

import numpy as np
import pandas as pd
from mne.preprocessing import EOGRegression
from scipy.signal import find_peaks, peak_widths, welch

from . import app_fatigue_algorithm as app_alg
from . import config, data_and_eda

OCULAR_CACHE_PATH = config.REPO_ROOT / "data" / "processed" / "ocular_features.csv"
PSG_CACHE_PATH = config.REPO_ROOT / "data" / "processed" / "eeg_eog_features.csv"

# Calibrated ds/dt thresholds (1/s) for 3D camera blink segmentation
CLOSE_START_THRESH = -2.0
CLOSE_END_THRESH = -0.8
OPEN_START_THRESH = 1.2
OPEN_END_THRESH = 0.8
MIN_BLINK_DROP = 0.25
MAX_BLINK_DUR_S = 4.0


# ---------------------------------------------------------------------------
# 1. Stage 2 Ocular Signal Processing (Massoz et al., 2016)
# ---------------------------------------------------------------------------

def compute_eye_opening(landmarks_3d):
    """Compute average vertical eyelid distance d[n] (mm) across both eyes."""
    pair_distances = [
        np.linalg.norm(landmarks_3d[:, upper, :] - landmarks_3d[:, lower, :], axis=1)
        for upper, lower in config.EYELID_PAIRS
    ]
    return np.mean(pair_distances, axis=0)


def compute_adaptive_baseline(eye_opening):
    """Compute causal recursive baseline b[n] and normalized opening s[n] = d[n]/b[n]."""
    n_frames = len(eye_opening)
    running_median = pd.Series(eye_opening).expanding().median().to_numpy()
    baseline = np.empty(n_frames, dtype=float)
    baseline[0] = eye_opening[0]

    for i in range(1, n_frames):
        d_now, d_prev, b_prev = eye_opening[i], eye_opening[i - 1], baseline[i - 1]
        if d_now < config.ALPHA_M * running_median[i]:
            baseline[i] = b_prev  # Freeze updates while eyelid is closed
            continue

        diff = d_now - d_prev
        alpha = (
            config.ALPHA_0
            * np.exp(-config.ALPHA_D * (diff ** 2))
            * np.exp(-config.ALPHA_A * max(d_now - b_prev, 0.0))
            * np.exp(-config.ALPHA_B * max(b_prev - d_now, 0.0))
        )
        baseline[i] = (1.0 - alpha) * b_prev + alpha * d_now

    normalized = np.divide(eye_opening, baseline, out=np.zeros_like(eye_opening), where=baseline > 0)
    return baseline, normalized


def detect_blinks(s_signal, fps=30.0):
    """Segment blinks from ds/dt into closure, closed, and reopening durations."""
    dt = 1.0 / fps
    ds_dt = np.gradient(s_signal, dt)
    n, blinks, i = len(s_signal), [], 0

    while i < n - 2:
        if ds_dt[i] >= CLOSE_START_THRESH:
            i += 1
            continue

        start_idx = i
        while i < n and ds_dt[i] < CLOSE_END_THRESH:
            i += 1
        close_end_idx = i

        max_end = min(n, start_idx + int(MAX_BLINK_DUR_S * fps))
        while i < max_end and ds_dt[i] <= OPEN_START_THRESH:
            i += 1
        if i >= max_end:
            i = close_end_idx + 1
            continue

        open_start_idx = i
        while i < max_end and ds_dt[i] > OPEN_END_THRESH:
            i += 1
        end_idx = i

        if (s_signal[start_idx] - float(np.min(s_signal[start_idx : end_idx + 1]))) < MIN_BLINK_DROP:
            continue

        blinks.append({
            "start_s": start_idx * dt,
            "end_s": end_idx * dt,
            "blink_dur": (end_idx - start_idx) * dt,
            "closure_dur": (close_end_idx - start_idx) * dt,
            "closed_dur": (open_start_idx - close_end_idx) * dt,
            "reopening_dur": (end_idx - open_start_idx) * dt,
        })

    cols = ["start_s", "end_s", "blink_dur", "closure_dur", "closed_dur", "reopening_dur"]
    return pd.DataFrame(blinks, columns=cols)


def extract_window_features(s_signal, blinks_df, end_time_s, window_s, fps=30.0):
    """Extract 15 ocular features (10 histogram bins + 5 blink stats) for [t - W, t]."""
    start_time_s = end_time_s - window_s
    i_start = max(0, int(round(start_time_s * fps)))
    i_end = min(len(s_signal), int(round(end_time_s * fps)))

    s_win = np.clip(s_signal[i_start:i_end], 0.0, 1.0)
    hist_counts, _ = np.histogram(s_win, bins=np.linspace(0.0, 1.0, 11))
    hist_props = hist_counts / len(s_win) if len(s_win) > 0 else np.zeros(10)

    if len(blinks_df) > 0:
        win_blinks = blinks_df[(blinks_df["start_s"] >= start_time_s) & (blinks_df["end_s"] <= end_time_s)]
    else:
        win_blinks = blinks_df

    if len(win_blinks) > 0:
        blink_feats = np.array([
            win_blinks["blink_dur"].mean(),
            win_blinks["closure_dur"].mean(),
            win_blinks["closed_dur"].mean(),
            win_blinks["reopening_dur"].mean(),
            float(np.sum(win_blinks["blink_dur"] >= config.MICROSLEEP_MIN_S)),
        ])
    else:
        blink_feats = np.zeros(5)

    return np.concatenate([hist_props, blink_feats])


def get_ocular_feature_names():
    """Return ordered list of all 105 ocular feature names."""
    base = [f"hist_bin_{b}" for b in range(10)] + [
        "blink_dur", "closure_dur", "closed_dur", "reopening_dur", "n_microsleeps"
    ]
    return [f"w{win}s_{name}" for win in config.PRE_STIMULUS_WINDOWS_S for name in base]


def build_ocular_dataset(save_cache=True):
    """Extract the 3,064 x 105 ocular feature matrix across all 36 DROZY sessions."""
    sessions, _ = data_and_eda.get_available_sessions()
    kss_df = data_and_eda.load_kss()
    feat_names = get_ocular_feature_names()

    rows = []
    for subj, sess in sessions:
        pvt_df = data_and_eda.load_pvt(subj, sess)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = data_and_eda.compute_post_1min_mean_rt(stim_times, rts)

        d_raw = compute_eye_opening(data_and_eda.load_landmarks(subj, sess, dim=3))
        idx1, idx2, weights = data_and_eda.load_interp_indices(subj, sess)
        _, s_signal = compute_adaptive_baseline(data_and_eda.interpolate_to_30hz(d_raw, idx1, idx2, weights))
        blinks_df = detect_blinks(s_signal, fps=30.0)
        kss_val = kss_df[(kss_df["subject"] == subj) & (kss_df["session"] == sess)]["kss"].iloc[0]

        for stim_idx in np.flatnonzero(stim_times >= max(config.PRE_STIMULUS_WINDOWS_S)):
            t_stim = float(stim_times[stim_idx])
            feats_105 = np.concatenate([
                extract_window_features(s_signal, blinks_df, t_stim, w, fps=30.0)
                for w in config.PRE_STIMULUS_WINDOWS_S
            ])
            row = {
                "subject": subj,
                "session": sess,
                "stimulus_time_s": t_stim,
                "rt_ms": float(rts[stim_idx]),
                "post_1min_mean_rt_ms": float(post_mean_rt[stim_idx]),
                "label": int(post_mean_rt[stim_idx] >= config.LAPSE_THRESHOLD_MS),
                "kss": kss_val,
            }
            row.update(zip(feat_names, feats_105.astype(float)))
            rows.append(row)

    df = pd.DataFrame(rows)
    if save_cache:
        OCULAR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OCULAR_CACHE_PATH, index=False)
    return df


def load_ocular_dataset(rebuild=False):
    """Load cached 3,064 x 105 ocular dataset, or build it if missing."""
    if not rebuild and OCULAR_CACHE_PATH.exists():
        return pd.read_csv(OCULAR_CACHE_PATH)
    return build_ocular_dataset(save_cache=True)


# ---------------------------------------------------------------------------
# 2. Stage 3 MNE EEG & EOG Signal Processing (Beyond Massoz et al.)
# ---------------------------------------------------------------------------

def preprocess_psg(raw, regress_camsync=True):
    """Filter EEG/EOG with MNE and remove EOG + Cam-Sync crosstalk via EOGRegression."""
    keep_chs = config.EEG_CHANNELS + config.EOG_CHANNELS + (["Cam-Sync"] if regress_camsync else [])
    raw_work = raw.copy().pick(keep_chs)
    sfreq = float(raw_work.info["sfreq"])

    raw_work.filter(*config.EEG_FILTER_HZ, picks="eeg", verbose="ERROR")
    raw_work.notch_filter(config.POWERLINE_NOTCH_HZ, picks="eeg", verbose="ERROR")
    raw_work.filter(*config.EOG_BLINK_FILTER_HZ, picks=["EOG-V"], verbose="ERROR")
    raw_work.filter(*config.EOG_TOTAL_BAND_HZ, picks=["EOG-H"], verbose="ERROR")
    if regress_camsync:
        raw_work.filter(*config.EEG_FILTER_HZ, picks=["Cam-Sync"], verbose="ERROR")

    # Preserve original A1 mastoid reference and regress out linear EOG (+ Cam-Sync) leakage
    raw_work.set_eeg_reference([], verbose="ERROR")
    artifact_chs = config.EOG_CHANNELS + (["Cam-Sync"] if regress_camsync else [])
    raw_clean = EOGRegression(picks="eeg", picks_artifact=artifact_chs, proj=False).fit(raw_work).apply(raw_work)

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
    """Compute Welch relative band powers, 3 fatigue ratios (x5 ch), and central SMR (2 metrics)."""
    nperseg = min(int(4 * sfreq), eeg_window_uV.shape[1])
    freqs, psd = welch(eeg_window_uV, fs=sfreq, nperseg=nperseg, axis=-1)

    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_power = np.trapezoid(psd[:, total_mask], freqs[total_mask], axis=-1)
    total_power = np.where(total_power > 0, total_power, 1e-12)

    bp = {
        name: np.trapezoid(psd[:, (freqs >= lo) & (freqs <= hi)], freqs[(freqs >= lo) & (freqs <= hi)], axis=-1)
        for name, (lo, hi) in config.EEG_BANDS_HZ.items()
    }
    eps = 1e-12
    stacked = np.column_stack([
        bp["delta"] / total_power,
        bp["theta"] / total_power,
        bp["alpha"] / total_power,
        bp["beta"] / total_power,
        bp["theta"] / (bp["alpha"] + eps),
        bp["alpha"] / (bp["beta"] + eps),
        (bp["theta"] + bp["alpha"]) / (bp["beta"] + eps),
    ])

    smr_idx = [config.EEG_CHANNELS.index(ch) for ch in config.SMR_CHANNELS]
    smr_mask = (freqs >= config.SMR_BAND_HZ[0]) & (freqs <= config.SMR_BAND_HZ[1])
    smr_power = np.trapezoid(psd[smr_idx][:, smr_mask], freqs[smr_mask], axis=-1)
    smr_rel = float(np.mean(smr_power / total_power[smr_idx]))
    smr_amp = float(np.mean(np.sqrt(np.maximum(smr_power, 0.0))))

    return np.concatenate([stacked.ravel(), [smr_rel, smr_amp]])


def detect_eog_blinks(eog_v_uV, sfreq):
    """Detect vertical EOG blinks using MAD thresholds (auto-flips inverted sessions)."""
    sig = eog_v_uV - np.median(eog_v_uV)
    p01, p99 = np.percentile(sig, [1, 99])
    if abs(p01) > abs(p99) * 1.2:
        sig = -sig

    mad_sigma = 1.4826 * np.median(np.abs(sig))
    peaks, _ = find_peaks(
        sig,
        height=max(50.0, 3.5 * mad_sigma),
        prominence=max(40.0, 2.5 * mad_sigma),
        distance=int(0.25 * sfreq),
    )
    if len(peaks) == 0:
        return pd.DataFrame(columns=["peak_s", "duration_s", "amplitude_uV"])

    widths = peak_widths(sig, peaks, rel_height=0.75)[0]
    return pd.DataFrame({
        "peak_s": peaks / sfreq,
        "duration_s": widths / sfreq,
        "amplitude_uV": sig[peaks],
    })


def extract_eog_window_features(eog_h_win_uV, eog_h_sem_win_uV, blinks_df, end_time_s, window_s, sfreq):
    """Extract 8 EOG features (4 EOG-V blink features + 4 EOG-H SEM features)."""
    start_time_s = end_time_s - window_s
    win_blinks = blinks_df[(blinks_df["peak_s"] >= start_time_s) & (blinks_df["peak_s"] <= end_time_s)]

    blink_rate = len(win_blinks) * (60.0 / window_s)
    if len(win_blinks) > 0:
        blink_dur = float(win_blinks["duration_s"].mean())
        blink_amp = float(win_blinks["amplitude_uV"].mean())
        slow_count = float(np.sum(win_blinks["duration_s"] >= config.EOG_SLOW_BLINK_MIN_S))
    else:
        blink_dur = blink_amp = slow_count = 0.0

    nperseg = min(int(10 * sfreq), len(eog_h_win_uV))
    freqs, psd = welch(eog_h_win_uV, fs=sfreq, nperseg=nperseg)
    sem_mask = (freqs >= config.EOG_SEM_BAND_HZ[0]) & (freqs <= config.EOG_SEM_BAND_HZ[1])
    tot_mask = (freqs >= config.EOG_TOTAL_BAND_HZ[0]) & (freqs <= config.EOG_TOTAL_BAND_HZ[1])

    sem_power = float(np.trapezoid(psd[sem_mask], freqs[sem_mask]))
    tot_power = float(np.trapezoid(psd[tot_mask], freqs[tot_mask]))

    return np.array([
        blink_rate,
        blink_dur,
        blink_amp,
        slow_count,
        float(np.log10(sem_power + 1e-12)),
        sem_power / (tot_power + 1e-12),
        float(np.sqrt(np.mean(eog_h_sem_win_uV ** 2))),
        float(np.mean(np.abs(eog_h_sem_win_uV) > config.EOG_SEM_AMP_THRESH_UV)),
    ])


def get_eeg_feature_names():
    """Return ordered list of all 74 EEG feature names (70 band/ratio + 4 SMR)."""
    metrics = [
        "rel_delta", "rel_theta", "rel_alpha", "rel_beta",
        "ratio_theta_alpha", "ratio_alpha_beta", "ratio_theta_alpha_beta",
    ]
    names = []
    for win in config.PSG_WINDOWS_S:
        for ch in config.EEG_CHANNELS:
            names.extend(f"w{win}s_eeg_{ch}_{m}" for m in metrics)
        names.extend([f"w{win}s_eeg_smr_rel_power", f"w{win}s_eeg_smr_amp_uV"])
    return names


def get_eog_feature_names():
    """Return ordered list of all 16 EOG feature names."""
    metrics = [
        "blink_rate_per_min", "blink_dur_mean_s", "blink_amp_mean_uV", "slow_blink_count",
        "sem_log_power", "sem_rel_power", "sem_rms_uV", "sem_active_frac",
    ]
    return [f"w{win}s_eog_{m}" for win in config.PSG_WINDOWS_S for m in metrics]


def build_eeg_eog_dataset(save_cache=True):
    """Extract all 3,064 x 90 EEG+EOG features across all 36 sessions."""
    sessions, _ = data_and_eda.get_available_sessions()
    kss_df = data_and_eda.load_kss()
    all_feat_cols = get_eeg_feature_names() + get_eog_feature_names()

    rows = []
    for subj, sess in sessions:
        pvt_df = data_and_eda.load_pvt(subj, sess)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = data_and_eda.compute_post_1min_mean_rt(stim_times, rts)

        psg = preprocess_psg(data_and_eda.load_psg(subj, sess, preload=True))
        sfreq = psg["sfreq"]
        blinks_df = detect_eog_blinks(psg["eog_v_uV"], sfreq)
        n_samples = psg["eeg_uV"].shape[1]
        kss_val = kss_df[(kss_df["subject"] == subj) & (kss_df["session"] == sess)]["kss"].iloc[0]

        for stim_idx in np.flatnonzero(stim_times >= max(config.PRE_STIMULUS_WINDOWS_S)):
            t_stim = float(stim_times[stim_idx])
            eeg_vecs, eog_vecs = [], []
            for win_s in config.PSG_WINDOWS_S:
                i0 = max(0, int(round((t_stim - win_s) * sfreq)))
                i1 = min(n_samples, int(round(t_stim * sfreq)))
                eeg_vecs.append(extract_eeg_window_features(psg["eeg_uV"][:, i0:i1], sfreq))
                eog_vecs.append(extract_eog_window_features(
                    psg["eog_h_uV"][i0:i1], psg["eog_h_sem_uV"][i0:i1], blinks_df, t_stim, win_s, sfreq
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
            row.update(zip(all_feat_cols, feat_vec.astype(float)))
            rows.append(row)

    df = pd.DataFrame(rows)
    if save_cache:
        PSG_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PSG_CACHE_PATH, index=False)
    return df


def load_eeg_eog_dataset(rebuild=False):
    """Load cached 3,064 x 90 EEG+EOG dataset, or build it if missing."""
    if not rebuild and PSG_CACHE_PATH.exists():
        return pd.read_csv(PSG_CACHE_PATH)
    return build_eeg_eog_dataset(save_cache=True)


# ---------------------------------------------------------------------------
# 3. Stage 5 Compact Product Camera Features & First-Minute Calibration
# ---------------------------------------------------------------------------

def calibrate_driver_baseline(eye_opening_series, fps=30.0, calibration_window_s=60.0):
    """Measure a driver's personal alert baseline from the first minute of driving.

    In the real driving app, the returned profile is saved locally per driver and
    reused on future trips (``calibration_window_s`` can be increased if needed).
    """
    signal = np.asarray(eye_opening_series, dtype=float)
    n_cal = min(len(signal), int(round(calibration_window_s * fps)))
    cal_seg = signal[:n_cal]

    baseline_eye_opening = float(np.percentile(cal_seg, 90))
    if baseline_eye_opening <= 0:
        raise ValueError("Calibration eye opening must be positive.")

    blinks_df = detect_blinks(cal_seg / baseline_eye_opening, fps=fps)
    base_blink = float(blinks_df["blink_dur"].median()) if len(blinks_df) >= 3 else app_alg.DEFAULT_BLINK_BASELINE_S

    return {
        "baseline_eye_opening": round(baseline_eye_opening, 4),
        "baseline_blink_dur_s": round(base_blink, 4),
        "calibration_window_s": float(n_cal / fps),
    }


def extract_eye_metrics_from_window(eye_opening_window, driver_profile, fps=30.0):
    """Compute the 7 compact camera metrics from one raw eye-opening window."""
    signal = np.asarray(eye_opening_window, dtype=float)
    base_open = float(driver_profile["baseline_eye_opening"])
    base_blink = float(driver_profile.get("baseline_blink_dur_s", app_alg.DEFAULT_BLINK_BASELINE_S))

    s_win = np.clip(signal / base_open, 0.0, 1.2)
    blinks_df = detect_blinks(s_win, fps=fps)

    if len(blinks_df) > 0:
        mean_blink = float(blinks_df["blink_dur"].mean())
        mean_closure = float(blinks_df["closure_dur"].mean())
        mean_closed = float(blinks_df["closed_dur"].mean())
        n_micro = int(np.sum(blinks_df["blink_dur"] >= config.MICROSLEEP_MIN_S))
    else:
        mean_blink, mean_closure, mean_closed, n_micro = base_blink, 0.0, 0.0, 0

    return {
        "percent_closed": round(float(np.mean(s_win <= 0.4)), 4),
        "mean_eye_opening_ratio": round(float(np.mean(np.clip(s_win, 0.0, 1.0))), 4),
        "mean_blink_dur_s": round(mean_blink, 4),
        "blink_dur_ratio": round(mean_blink / max(base_blink, 1e-6), 4),
        "mean_closure_dur_s": round(mean_closure, 4),
        "mean_closed_dur_s": round(mean_closed, 4),
        "n_microsleeps": n_micro,
    }


def build_compact_camera_dataset():
    """Build the 3,064 x 7 compact camera dataset with personal alert blink baselines."""
    oc_df = load_ocular_dataset(rebuild=False).copy()
    hist_cols = [f"w60s_hist_bin_{b}" for b in range(10)]
    bin_centers = np.linspace(0.05, 0.95, 10)

    first_ses = oc_df.groupby("subject")["session"].transform("min")
    subj_blink_base = oc_df[oc_df["session"] == first_ses].groupby("subject")["w60s_blink_dur"].median()
    rt = oc_df["post_1min_mean_rt_ms"].to_numpy(dtype=float)

    return pd.DataFrame({
        "subject": oc_df["subject"],
        "session": oc_df["session"],
        "stimulus_time_s": oc_df["stimulus_time_s"],
        "post_1min_mean_rt_ms": oc_df["post_1min_mean_rt_ms"],
        "label_binary": oc_df["label"],
        "fatigue_level_3class": np.where(rt >= 500.0, 2, np.where(rt >= 400.0, 1, 0)),
        "percent_closed": oc_df[[f"w60s_hist_bin_{b}" for b in range(4)]].sum(axis=1),
        "mean_eye_opening_ratio": oc_df[hist_cols].to_numpy() @ bin_centers,
        "mean_blink_dur_s": oc_df["w60s_blink_dur"],
        "blink_dur_ratio": oc_df["w60s_blink_dur"] / oc_df["subject"].map(subj_blink_base),
        "mean_closure_dur_s": oc_df["w60s_closure_dur"],
        "mean_closed_dur_s": oc_df["w60s_closed_dur"],
        "n_microsleeps": oc_df["w60s_n_microsleeps"],
    })


if __name__ == "__main__":
    oc = load_ocular_dataset(rebuild=False)
    psg = load_eeg_eog_dataset(rebuild=False)
    print(f"Ocular cache:  shape={oc.shape} | NaNs={oc[get_ocular_feature_names()].isna().any().any()}")
    print(f"EEG+EOG cache: shape={psg.shape} | NaNs={psg[get_eeg_feature_names() + get_eog_feature_names()].isna().any().any()}")
