"""Read-only DROZY data loaders, Stage 1 EDA, and synchronization sanity checks.

Run from the repository root:
    python -m tal_drozy_analysis.data_and_eda
"""

from datetime import datetime
import mne
import numpy as np
import pandas as pd

from . import config

TIME_FORMAT = "%Y-%m-%d_%H.%M.%S.%f"


# ---------------------------------------------------------------------------
# 1. Read-only DROZY file loaders
# ---------------------------------------------------------------------------

def get_available_sessions(drozy_dir=config.DROZY_DIR):
    """Return (available_sessions, missing_sessions) across the 14x3 DROZY grid.

    Checking exact '<subj>-<sess>' filenames skips macOS junk files (e.g. '._2-3.csv')
    and identifies the 6 missing lab sessions cleanly.
    """
    available, missing = [], []
    for subj in range(1, config.NUM_SUBJECTS + 1):
        for sess in range(1, config.NUM_SESSIONS + 1):
            name = f"{subj}-{sess}"
            required = [
                drozy_dir / "pvt-rt" / f"{name}.csv",
                drozy_dir / "psg" / f"{name}.edf",
                drozy_dir / "timestamps" / f"{name}.txt",
                drozy_dir / "interpIndices" / f"{name}.txt",
                drozy_dir / "annotations-auto" / f"{name}-s3.txt",
            ]
            (available if all(p.exists() for p in required) else missing).append((subj, sess))
    return available, missing


def load_kss(drozy_dir=config.DROZY_DIR):
    """Load KSS sleepiness scores (14 subjects x 3 sessions); 0 (session 7-1) -> NaN."""
    scores = np.loadtxt(drozy_dir / "KSS.txt")
    rows = [
        {"subject": subj, "session": sess, "kss": np.nan if scores[subj - 1, sess - 1] == 0 else int(scores[subj - 1, sess - 1])}
        for subj in range(1, config.NUM_SUBJECTS + 1)
        for sess in range(1, config.NUM_SESSIONS + 1)
    ]
    return pd.DataFrame(rows)


def load_pvt(subject, session, drozy_dir=config.DROZY_DIR):
    """Load PVT stimulus onset times (s) and reaction times (ms) for one session."""
    file_path = drozy_dir / "pvt-rt" / f"{subject}-{session}.csv"
    with open(file_path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    test_start = datetime.strptime(lines[0], TIME_FORMAT)
    rows = []
    for line in lines[1:]:
        stim_str, resp_str = line.split(";")
        stim_dt = datetime.strptime(stim_str, TIME_FORMAT)
        resp_dt = datetime.strptime(resp_str, TIME_FORMAT)
        rt_ms = (resp_dt - stim_dt).total_seconds() * 1000.0
        rows.append({
            "stimulus_time_s": (stim_dt - test_start).total_seconds(),
            "reaction_time_ms": rt_ms,
            "is_false_start": rt_ms < config.FALSE_START_MS,
            "is_lapse": rt_ms >= config.LAPSE_THRESHOLD_MS,
        })
    return pd.DataFrame(rows)


def load_timestamps(subject, session, drozy_dir=config.DROZY_DIR):
    """Load camera frame timestamps (elapsed seconds) for one session."""
    data = np.loadtxt(drozy_dir / "timestamps" / f"{subject}-{session}.txt")
    return data[:, 7] / 1000.0


def load_interp_indices(subject, session, drozy_dir=config.DROZY_DIR):
    """Load 0-based interpolation indices and weights for uniform 30 Hz alignment."""
    data = np.loadtxt(drozy_dir / "interpIndices" / f"{subject}-{session}.txt")
    return data[:, 0].astype(int) - 1, data[:, 1].astype(int) - 1, data[:, 2]


def interpolate_to_30hz(signal, idx1, idx2, weights):
    """Linearly interpolate a 1D per-frame signal onto the 18,000-frame (30 Hz) grid."""
    safe_idx2 = np.where(idx2 >= 0, idx2, 0)
    return np.where(
        weights == 1.0,
        signal[idx1],
        weights * signal[idx1] + (1.0 - weights) * signal[safe_idx2],
    )


def load_landmarks(subject, session, dim=3, drozy_dir=config.DROZY_DIR):
    """Load 68 facial landmarks per frame as shape (n_frames, 68, dim)."""
    path = drozy_dir / "annotations-auto" / f"{subject}-{session}-s{dim}.txt"
    data = pd.read_csv(path, sep=r"\s+", header=None, dtype=float).to_numpy()
    return data.reshape(-1, 68, dim)


def load_psg(subject, session, drozy_dir=config.DROZY_DIR, preload=False):
    """Load 512 Hz PSG recording (.edf) with MNE and standardize channel types."""
    path = drozy_dir / "psg" / f"{subject}-{session}.edf"
    raw = mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")
    if "Oz" in raw.ch_names:
        raw.drop_channels(["Oz"])  # Extra channel present only in sessions 1-1 & 2-1

    channel_types = {
        "Fz": "eeg", "Cz": "eeg", "C3": "eeg", "C4": "eeg", "Pz": "eeg",
        "EOG-V": "eog", "EOG-H": "eog",
        "EMG": "emg", "ECG": "ecg",
        "Cam-Sync": "misc", "PVT": "misc",
    }
    raw.set_channel_types(channel_types, on_unit_change="ignore")
    return raw


# ---------------------------------------------------------------------------
# 2. Target calculation & Stage 1 synchronization sanity checks
# ---------------------------------------------------------------------------

def compute_post_1min_mean_rt(stim_times, rts):
    """Compute each stimulus's mean RT over the following 60 s (Massoz et al., Sec. 5.5)."""
    diff = stim_times[np.newaxis, :] - stim_times[:, np.newaxis]
    in_window = (diff >= 0) & (diff <= config.POST_STIMULUS_WINDOW_S)
    return (in_window @ rts) / in_window.sum(axis=1)


def find_edf_pvt_times(pvt_signal, sfreq, flip_sign=False):
    """Detect stimulus onset times (seconds) from rising edges of the EDF 'PVT' channel."""
    signal = -pvt_signal if flip_sign else pvt_signal
    low, high = np.percentile(signal, [1, 99])
    threshold = low + 0.75 * (high - low)

    crossings = np.flatnonzero(np.diff((signal > threshold).astype(int)) == 1) + 1
    onset_times = []
    for idx in crossings:
        t_sec = idx / sfreq
        if not onset_times or (t_sec - onset_times[-1]) >= 1.5:
            onset_times.append(t_sec)
    return np.array(onset_times)


def check_sync_error_ms(csv_times, edf_pvt_signal, sfreq):
    """Compare CSV stimulus times with EDF 'PVT' pulses (auto-checks inverted polarity)."""
    best_error_ms, is_inverted = float("inf"), False
    for flip in (False, True):
        edf_times = find_edf_pvt_times(edf_pvt_signal, sfreq, flip_sign=flip)
        if len(edf_times) == 0:
            continue
        dist_matrix = np.abs(csv_times[:, np.newaxis] - edf_times[np.newaxis, :])
        median_ms = float(np.median(np.min(dist_matrix, axis=1)) * 1000.0)
        if median_ms < best_error_ms:
            best_error_ms, is_inverted = median_ms, flip
    return round(best_error_ms, 2), is_inverted


def run_eda():
    """Run Stage 1 sanity checks across all 36 DROZY sessions and save summary CSV."""
    sessions, missing = get_available_sessions()
    kss_df = load_kss()

    rows, total_elig, total_pos = [], 0, 0
    for sub, ses in sessions:
        pvt_df = load_pvt(sub, ses)
        stim_times = pvt_df["stimulus_time_s"].to_numpy()
        rts = pvt_df["reaction_time_ms"].to_numpy()
        post_mean_rt = compute_post_1min_mean_rt(stim_times, rts)

        eligible = stim_times >= 60.0
        total_elig += int(np.sum(eligible))
        total_pos += int(np.sum(post_mean_rt[eligible] >= config.LAPSE_THRESHOLD_MS))

        frame_times = load_timestamps(sub, ses)
        fps = 1.0 / np.median(np.diff(frame_times))
        _, _, weights = load_interp_indices(sub, ses)

        raw = load_psg(sub, ses, preload=False)
        sync_error_ms, pvt_inverted = check_sync_error_ms(
            stim_times, raw.get_data(picks=["PVT"])[0], raw.info["sfreq"]
        )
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
            "pct_interpolated": round(float(np.mean(weights < 1.0) * 100.0), 1),
            "sync_error_ms": sync_error_ms,
            "pvt_inverted": pvt_inverted,
        })

    summary = pd.DataFrame(rows)
    out_dir = config.OUTPUTS_DIR / "stage1_eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "session_summary.csv", index=False)

    print(f"Complete sessions: {len(sessions)} | Missing ({len(missing)}): {missing}")
    print(f"Eligible stimuli (>=60s): {total_elig} | Positive (>=500ms): {total_pos} | Negative: {total_elig - total_pos}")
    print(f"Sync error: median={summary['sync_error_ms'].median():.2f} ms, max={summary['sync_error_ms'].max():.2f} ms")
    return summary


if __name__ == "__main__":
    run_eda()
