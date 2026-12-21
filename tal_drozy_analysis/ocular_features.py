"""Stage 2 (Part 1): Ocular signal processing and 105-feature extraction.

Reproduces the ocular feature pipeline from Massoz et al. (2016), Sections 5.3-5.4:
1. 3D average eyelid opening d[n] (mm), interpolated to a uniform 30 Hz grid.
2. Causal adaptive baseline b[n] (Eq. 1-2) and normalized eye opening s[n] = d[n] / b[n].
3. 15 ocular features per pre-stimulus window (10 histogram bins + 5 blink features)
   across 7 window lengths {30, 35, 40, 45, 50, 55, 60} s -> 105 features per stimulus.

Run from the repository root to extract and cache all 3,064 examples:
    python -m tal_drozy_analysis.ocular_features
"""

import numpy as np
import pandas as pd

from . import config, data_loader, eda_sanity

CACHE_PATH = config.REPO_ROOT / "data" / "processed" / "ocular_features.csv"

# First-derivative thresholds (in 1/s) for blink phase segmentation on ds/dt
# Calibrated so normal alert blinks average ~0.27 s (few microsleeps) while
# sleepy blinks average ~0.53 s with frequent microsleeps (>= 0.5 s).
CLOSE_START_THRESH = -2.0   # Rapid downward eyelid closure begins
CLOSE_END_THRESH = -0.8     # Downward closure slows/stops
OPEN_START_THRESH = 1.2     # Rapid upward eyelid reopening begins
OPEN_END_THRESH = 0.8       # Upward reopening finishes
MIN_BLINK_DROP = 0.25       # Minimum drop in s[n] to reject small tracking jitter
MAX_BLINK_DUR_S = 4.0       # Upper bound to prevent merging broken tracking spans


def compute_eye_opening(landmarks_3d):
    """Compute average vertical eyelid distance d[n] (in mm) across both eyes."""
    pair_distances = [
        np.linalg.norm(landmarks_3d[:, upper, :] - landmarks_3d[:, lower, :], axis=1)
        for upper, lower in config.EYELID_PAIRS
    ]
    return np.mean(pair_distances, axis=0)


def compute_adaptive_baseline(eye_opening):
    """Compute recursive baseline b[n] and normalized opening s[n] = d[n] / b[n].

    Implements Massoz et al. (2016), Equations (1) and (2) using causal running median.
    """
    n_frames = len(eye_opening)
    running_median = pd.Series(eye_opening).expanding().median().to_numpy()

    baseline = np.empty(n_frames, dtype=float)
    baseline[0] = eye_opening[0]

    for i in range(1, n_frames):
        d_now = eye_opening[i]
        d_prev = eye_opening[i - 1]
        b_prev = baseline[i - 1]

        # Heaviside step: freeze baseline updates when eyelid is nearly closed
        if d_now < config.ALPHA_M * running_median[i]:
            baseline[i] = b_prev
            continue

        diff = d_now - d_prev
        above = max(d_now - b_prev, 0.0)
        below = max(b_prev - d_now, 0.0)

        alpha = (
            config.ALPHA_0
            * np.exp(-config.ALPHA_D * (diff ** 2))
            * np.exp(-config.ALPHA_A * above)
            * np.exp(-config.ALPHA_B * below)
        )
        baseline[i] = (1.0 - alpha) * b_prev + alpha * d_now

    normalized_opening = np.divide(
        eye_opening, baseline, out=np.zeros_like(eye_opening), where=baseline > 0
    )
    return baseline, normalized_opening


def detect_blinks(s_signal, fps=30.0):
    """Segment blinks from the first derivative ds/dt of normalized eye opening s[n].

    Returns a DataFrame with one row per blink and columns:
    start_s, end_s, blink_dur, closure_dur, closed_dur, reopening_dur.
    """
    dt = 1.0 / fps
    ds_dt = np.gradient(s_signal, dt)
    n = len(s_signal)
    blinks = []

    i = 0
    while i < n - 2:
        # 1. Wait for rapid eyelid closure
        if ds_dt[i] >= CLOSE_START_THRESH:
            i += 1
            continue

        start_idx = i
        # Move through the closing phase until downward velocity settles
        while i < n and ds_dt[i] < CLOSE_END_THRESH:
            i += 1
        close_end_idx = i

        # 2. Wait through the closed trough until rapid reopening begins
        max_end_idx = min(n, start_idx + int(MAX_BLINK_DUR_S * fps))
        while i < max_end_idx and ds_dt[i] <= OPEN_START_THRESH:
            i += 1

        if i >= max_end_idx:
            # No valid reopening found within MAX_BLINK_DUR_S -> skip
            i = close_end_idx + 1
            continue

        open_start_idx = i
        # 3. Move through the reopening phase until upward velocity settles
        while i < max_end_idx and ds_dt[i] > OPEN_END_THRESH:
            i += 1
        end_idx = i

        # Reject tiny landmark jitter that did not meaningfully close the eyelid
        s_start = s_signal[start_idx]
        s_min = float(np.min(s_signal[start_idx : end_idx + 1]))
        if (s_start - s_min) < MIN_BLINK_DROP:
            continue

        closure_dur = (close_end_idx - start_idx) * dt
        closed_dur = (open_start_idx - close_end_idx) * dt
        reopening_dur = (end_idx - open_start_idx) * dt
        blink_dur = (end_idx - start_idx) * dt

        blinks.append({
            "start_s": start_idx * dt,
            "end_s": end_idx * dt,
            "blink_dur": blink_dur,
            "closure_dur": closure_dur,
            "closed_dur": closed_dur,
            "reopening_dur": reopening_dur,
        })

    cols = ["start_s", "end_s", "blink_dur", "closure_dur", "closed_dur", "reopening_dur"]
    return pd.DataFrame(blinks, columns=cols)


def extract_window_features(s_signal, blinks_df, end_time_s, window_s, fps=30.0):
    """Extract the 15 ocular features for a single pre-stimulus window [t - W, t].

    Features:
    - 10 histogram proportions of s[n] in [0, 1] (values > 1 placed in last bin)
    - 5 blink statistics: mean blink/closure/closed/reopening duration, microsleep count
    """
    start_time_s = end_time_s - window_s
    i_start = max(0, int(round(start_time_s * fps)))
    i_end = min(len(s_signal), int(round(end_time_s * fps)))

    # 10-bin histogram on [0, 1] with values > 1 clipped into the last bin
    s_win = np.clip(s_signal[i_start:i_end], 0.0, 1.0)
    hist_counts, _ = np.histogram(s_win, bins=np.linspace(0.0, 1.0, 11))
    hist_props = hist_counts / len(s_win) if len(s_win) > 0 else np.zeros(10)

    # Select blinks falling inside [start_time_s, end_time_s]
    if len(blinks_df) > 0:
        in_win = (blinks_df["start_s"] >= start_time_s) & (blinks_df["end_s"] <= end_time_s)
        win_blinks = blinks_df[in_win]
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


def get_feature_names():
    """Return ordered list of all 105 ocular feature column names."""
    base_names = [f"hist_bin_{b}" for b in range(10)] + [
        "blink_dur", "closure_dur", "closed_dur", "reopening_dur", "n_microsleeps"
    ]
    return [
        f"w{win}s_{name}"
        for win in config.PRE_STIMULUS_WINDOWS_S
        for name in base_names
    ]


def build_ocular_dataset(save_cache=True):
    """Extract the 3,064 x 105 ocular feature matrix and targets across all 36 sessions."""
    available_sessions, _ = data_loader.get_available_sessions()
    kss_df = data_loader.load_kss()
    feature_names = get_feature_names()

    all_rows = []
    for subj, sess in available_sessions:
        # Load PVT and compute post-stimulus 1-minute mean RT target
        pvt_df = data_loader.load_pvt(subj, sess)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = eda_sanity.compute_post_1min_mean_rt(stim_times, rts)

        # Compute 30 Hz normalized eye opening s[n] and segment blinks once per session
        landmarks_3d = data_loader.load_landmarks(subj, sess, dim=3)
        eye_opening_raw = compute_eye_opening(landmarks_3d)
        idx1, idx2, weights = data_loader.load_interp_indices(subj, sess)
        eye_opening_30hz = data_loader.interpolate_to_30hz(eye_opening_raw, idx1, idx2, weights)
        _, s_signal = compute_adaptive_baseline(eye_opening_30hz)
        blinks_df = detect_blinks(s_signal, fps=30.0)

        kss_val = kss_df[(kss_df["subject"] == subj) & (kss_df["session"] == sess)]["kss"].iloc[0]

        # Keep stimuli with a full 60 s pre-stimulus window (3,064 total across DROZY)
        for stim_idx in np.flatnonzero(stim_times >= max(config.PRE_STIMULUS_WINDOWS_S)):
            t_stim = float(stim_times[stim_idx])
            win_vectors = [
                extract_window_features(s_signal, blinks_df, t_stim, win_s, fps=30.0)
                for win_s in config.PRE_STIMULUS_WINDOWS_S
            ]
            features_105 = np.concatenate(win_vectors)

            row = {
                "subject": subj,
                "session": sess,
                "stimulus_time_s": t_stim,
                "rt_ms": float(rts[stim_idx]),
                "post_1min_mean_rt_ms": float(post_mean_rt[stim_idx]),
                "label": int(post_mean_rt[stim_idx] >= config.LAPSE_THRESHOLD_MS),
                "kss": kss_val,
            }
            for col_name, val in zip(feature_names, features_105):
                row[col_name] = float(val)
            all_rows.append(row)

    dataset_df = pd.DataFrame(all_rows)

    if save_cache:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        dataset_df.to_csv(CACHE_PATH, index=False)

    return dataset_df


def load_ocular_dataset(rebuild=False):
    """Load cached 3,064 x 105 ocular feature dataset, or build it if missing."""
    if not rebuild and CACHE_PATH.exists():
        return pd.read_csv(CACHE_PATH)
    return build_ocular_dataset(save_cache=True)


if __name__ == "__main__":
    df = build_ocular_dataset(save_cache=True)
    print(f"Built ocular dataset: shape={df.shape}")
    print(f"Subjects: {df['subject'].nunique()} | Positive (>=500ms): {df['label'].sum()} "
          f"| Negative: {(df['label'] == 0).sum()}")
    print(f"Any NaN in 105 features: {df[get_feature_names()].isna().any().any()}")
    print(f"Saved cache to: {CACHE_PATH}")
