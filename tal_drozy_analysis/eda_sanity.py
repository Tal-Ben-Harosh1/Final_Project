"""Stage 1: Data exploration (EDA) and synchronization sanity checks.

Run from the repository root:
    python -m tal_drozy_analysis.eda_sanity
"""

import numpy as np
import pandas as pd

from . import config, data_loader


def compute_post_1min_mean_rt(stim_times, rts):
    """For each stimulus, compute the mean RT in the following 60 seconds.

    This is the exact target defined in Massoz et al. (2016), Section 5.5.
    """
    # Matrix of time gaps: diff[i, j] = stim_times[j] - stim_times[i]
    diff = stim_times[np.newaxis, :] - stim_times[:, np.newaxis]
    in_window = (diff >= 0) & (diff <= config.POST_STIMULUS_WINDOW_S)

    # Sum RTs inside each 60-second window and divide by how many stimuli fell inside
    return (in_window @ rts) / in_window.sum(axis=1)


def find_edf_pvt_times(pvt_signal, sfreq, flip_sign=False):
    """Find stimulus onset times (seconds) from the EDF 'PVT' channel."""
    signal = -pvt_signal if flip_sign else pvt_signal

    # Set threshold near the top of the square wave
    low, high = np.percentile(signal, [1, 99])
    threshold = low + 0.75 * (high - low)

    # Rising edges: where signal jumps from 0 (below) to 1 (above threshold)
    is_high = (signal > threshold).astype(int)
    crossings = np.flatnonzero(np.diff(is_high) == 1) + 1

    # Keep only pulses separated by at least 1.5 seconds (PVT gap is 2-10 s)
    onset_times = []
    for idx in crossings:
        time_sec = idx / sfreq
        if len(onset_times) == 0 or (time_sec - onset_times[-1]) >= 1.5:
            onset_times.append(time_sec)

    return np.array(onset_times)


def check_sync_error_ms(csv_times, edf_pvt_signal, sfreq):
    """Compare CSV stimulus times with EDF 'PVT' pulses (also checks inverted polarity)."""
    # Try normal polarity and flipped polarity (needed for session 8-2)
    best_error_ms = float("inf")
    is_inverted = False

    for flip in [False, True]:
        edf_times = find_edf_pvt_times(edf_pvt_signal, sfreq, flip_sign=flip)
        if len(edf_times) == 0:
            continue

        # Distance from each CSV stimulus (rows) to each EDF pulse (cols)
        dist_matrix = np.abs(csv_times[:, np.newaxis] - edf_times[np.newaxis, :])
        nearest_errors = np.min(dist_matrix, axis=1)
        median_ms = np.median(nearest_errors) * 1000.0

        if median_ms < best_error_ms:
            best_error_ms = median_ms
            is_inverted = flip

    return round(best_error_ms, 2), is_inverted


def run_eda():
    """Run all Stage 1 checks across the 36 DROZY sessions and save summary CSV."""
    sessions, missing = data_loader.get_available_sessions()
    kss_df = data_loader.load_kss()

    rows = []
    total_examples_ge60 = 0
    total_positive_ge60 = 0

    for sub, ses in sessions:
        # 1. Load PVT reaction times and compute 1-minute post-stimulus target
        pvt_df = data_loader.load_pvt(sub, ses)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = compute_post_1min_mean_rt(stim_times, rts)

        # Count examples eligible for the paper's 60s pre-stimulus window
        eligible = stim_times >= 60.0
        total_examples_ge60 += int(np.sum(eligible))
        total_positive_ge60 += int(np.sum(post_mean_rt[eligible] >= config.LAPSE_THRESHOLD_MS))

        # 2. Check camera frame rate (15 fps vs 30 fps bug) and interpolation coverage
        frame_times = data_loader.load_timestamps(sub, ses)
        fps = 1.0 / np.median(np.diff(frame_times))
        _, _, weights = data_loader.load_interp_indices(sub, ses)
        pct_interp = np.mean(weights < 1.0) * 100.0

        # 3. Check EDF <-> PVT synchronization
        raw = data_loader.load_psg(sub, ses, preload=False)
        pvt_channel = raw.get_data(picks=["PVT"])[0]
        sync_error_ms, pvt_inverted = check_sync_error_ms(stim_times, pvt_channel, raw.info["sfreq"])

        # Look up subject's KSS score for this session
        kss_val = kss_df[(kss_df["subject"] == sub) & (kss_df["session"] == ses)]["kss"].iloc[0]

        rows.append({
            "session_id": f"{sub}-{ses}",
            "subject": sub,
            "session": ses,
            "kss": kss_val,
            "n_stimuli": len(pvt_df),
            "mean_rt_ms": round(float(np.mean(rts)), 1),
            "n_lapses": int(np.sum(pvt_df["is_lapse"])),
            "fps": round(float(fps), 1),
            "pct_interpolated": round(float(pct_interp), 1),
            "sync_error_ms": sync_error_ms,
            "pvt_inverted": pvt_inverted,
        })

    summary = pd.DataFrame(rows)

    # Save summary table to outputs/ (ignored by Git)
    out_dir = config.OUTPUTS_DIR / "stage1_eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "session_summary.csv", index=False)

    # Print clear overview
    print(f"Found {len(sessions)} complete sessions. Missing ({len(missing)}): {missing}")
    print(f"Eligible stimuli (>=60s): {total_examples_ge60} | Positive (>=500ms): {total_positive_ge60} "
          f"| Negative: {total_examples_ge60 - total_positive_ge60}")
    print(f"Sync error across all sessions: median={summary['sync_error_ms'].median():.2f} ms, "
          f"max={summary['sync_error_ms'].max():.2f} ms")
    print(f"Sessions with 15 fps bug: {list(summary[summary['fps'] < 20]['session_id'])}")
    print(f"Sessions with inverted EDF PVT channel: {list(summary[summary['pvt_inverted']]['session_id'])}")
    print("\nTrend across PVT sessions (sanity check):")
    print(summary.groupby("session")[["kss", "mean_rt_ms", "n_lapses"]].agg({
        "kss": "mean", "mean_rt_ms": "mean", "n_lapses": "sum"
    }).round(2))


if __name__ == "__main__":
    run_eda()
