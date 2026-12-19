"""Simple read-only data loaders for the DROZY dataset."""

from datetime import datetime
import mne
import numpy as np
import pandas as pd

from . import config

TIME_FORMAT = "%Y-%m-%d_%H.%M.%S.%f"


def get_available_sessions(drozy_dir=config.DROZY_DIR):
    """Find which of the 14x3 sessions exist in all DROZY folders.

    Checking exact filenames (like '1-1.csv') automatically skips junk files
    such as '._2-3.csv' and finds the 6 missing sessions.
    """
    available = []
    missing = []

    for sub in range(1, config.NUM_SUBJECTS + 1):
        for ses in range(1, config.NUM_SESSIONS + 1):
            name = f"{sub}-{ses}"
            required_files = [
                drozy_dir / "pvt-rt" / f"{name}.csv",
                drozy_dir / "psg" / f"{name}.edf",
                drozy_dir / "timestamps" / f"{name}.txt",
                drozy_dir / "interpIndices" / f"{name}.txt",
                drozy_dir / "annotations-auto" / f"{name}-s3.txt",
            ]
            if all(file.exists() for file in required_files):
                available.append((sub, ses))
            else:
                missing.append((sub, ses))

    return available, missing


def load_kss(drozy_dir=config.DROZY_DIR):
    """Load KSS sleepiness scores (14 subjects x 3 sessions) into a DataFrame.

    Session 7-1 did not happen and is marked as 0 in KSS.txt -> converted to NaN.
    """
    scores = np.loadtxt(drozy_dir / "KSS.txt")
    rows = []
    for sub in range(1, config.NUM_SUBJECTS + 1):
        for ses in range(1, config.NUM_SESSIONS + 1):
            value = scores[sub - 1, ses - 1]
            rows.append({
                "subject": sub,
                "session": ses,
                "kss": np.nan if value == 0 else int(value),
            })
    return pd.DataFrame(rows)


def load_pvt(subject, session, drozy_dir=config.DROZY_DIR):
    """Load PVT stimulus times and reaction times (RT in ms) for one session."""
    path = drozy_dir / "pvt-rt" / f"{subject}-{session}.csv"
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # First line is the start time of the 10-minute test
    start_time = datetime.strptime(lines[0], TIME_FORMAT)

    rows = []
    for line in lines[1:]:
        stim_str, resp_str = line.split(";")
        stim_time = datetime.strptime(stim_str, TIME_FORMAT)
        resp_time = datetime.strptime(resp_str, TIME_FORMAT)

        stim_sec = (stim_time - start_time).total_seconds()
        rt_ms = (resp_time - stim_time).total_seconds() * 1000.0

        rows.append({
            "stim_elapsed_s": stim_sec,
            "rt_ms": rt_ms,
            "is_false_start": rt_ms < config.FALSE_START_MS,
            "is_lapse": rt_ms >= config.LAPSE_THRESHOLD_MS,
        })

    return pd.DataFrame(rows)


def load_timestamps(subject, session, drozy_dir=config.DROZY_DIR):
    """Load camera frame timestamps (elapsed time in seconds)."""
    path = drozy_dir / "timestamps" / f"{subject}-{session}.txt"
    data = np.loadtxt(path)
    # Column 7 (last column) is elapsed time in milliseconds
    return data[:, 7] / 1000.0


def load_interp_indices(subject, session, drozy_dir=config.DROZY_DIR):
    """Load interpolation indices that align video frames to a uniform 30 Hz grid.

    DROZY files use 1-based indexing (MATLAB style), so we subtract 1 for Python.
    """
    path = drozy_dir / "interpIndices" / f"{subject}-{session}.txt"
    data = np.loadtxt(path)
    idx1 = data[:, 0].astype(int) - 1
    idx2 = data[:, 1].astype(int) - 1
    weights = data[:, 2]
    return idx1, idx2, weights


def interpolate_to_30hz(signal, idx1, idx2, weights):
    """Interpolate a 1D per-frame signal onto the 18,000-frame (30 Hz) timeline."""
    result = np.zeros(len(idx1))
    for i in range(len(idx1)):
        w = weights[i]
        if w == 1.0:
            # Frame exists directly in the video
            result[i] = signal[idx1[i]]
        else:
            # Weighted average between two neighboring frames
            result[i] = w * signal[idx1[i]] + (1.0 - w) * signal[idx2[i]]
    return result


def load_landmarks(subject, session, dim=3, drozy_dir=config.DROZY_DIR):
    """Load 68 facial landmarks per frame as shape (n_frames, 68, dim)."""
    path = drozy_dir / "annotations-auto" / f"{subject}-{session}-s{dim}.txt"
    data = np.loadtxt(path)
    return data.reshape(-1, 68, dim)


def load_psg(subject, session, drozy_dir=config.DROZY_DIR, preload=False):
    """Load EEG/EOG/PSG recording (.edf) with MNE and standardize channels."""
    path = drozy_dir / "psg" / f"{subject}-{session}.edf"
    raw = mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")

    # Drop extra 'Oz' channel (exists only in sessions 1-1 and 2-1)
    if "Oz" in raw.ch_names:
        raw.drop_channels(["Oz"])

    # Tell MNE which channel is EEG, EOG, EMG, ECG, or sync signal
    channel_types = {
        "Fz": "eeg", "Cz": "eeg", "C3": "eeg", "C4": "eeg", "Pz": "eeg",
        "EOG-V": "eog", "EOG-H": "eog",
        "EMG": "emg", "ECG": "ecg",
        "Cam-Sync": "misc", "PVT": "misc",
    }
    raw.set_channel_types(channel_types, on_unit_change="ignore")
    return raw
