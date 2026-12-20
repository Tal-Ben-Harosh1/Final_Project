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
    available_sessions = []
    missing_sessions = []

    for subj in range(1, config.NUM_SUBJECTS + 1):
        for sess in range(1, config.NUM_SESSIONS + 1):
            name = f"{subj}-{sess}"
            required_files = [
                drozy_dir / "pvt-rt" / f"{name}.csv",
                drozy_dir / "psg" / f"{name}.edf",
                drozy_dir / "timestamps" / f"{name}.txt",
                drozy_dir / "interpIndices" / f"{name}.txt",
                drozy_dir / "annotations-auto" / f"{name}-s3.txt",
            ]
            if all(file.exists() for file in required_files):
                available_sessions.append((subj, sess))
            else:
                missing_sessions.append((subj, sess))

    return available_sessions, missing_sessions


def load_kss(drozy_dir=config.DROZY_DIR):
    """Load KSS sleepiness scores (14 subjects x 3 sessions) into a DataFrame.

    Session 7-1 did not happen and is marked as 0 in KSS.txt -> converted to NaN.
    """
    scores = np.loadtxt(drozy_dir / "KSS.txt")
    rows = []
    for subj in range(1, config.NUM_SUBJECTS + 1):
        for sess in range(1, config.NUM_SESSIONS + 1):
            value = scores[subj - 1, sess - 1]
            rows.append({
                "subject": subj,
                "session": sess,
                "kss": np.nan if value == 0 else int(value),
            })
    return pd.DataFrame(rows)


def load_pvt(subject, session, drozy_dir=config.DROZY_DIR):
    """Load PVT stimulus times and reaction times (in ms) for one session."""
    file_path = drozy_dir / "pvt-rt" / f"{subject}-{session}.csv"
    with open(file_path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    # First line is the start time of the 10-minute test
    test_start_time = datetime.strptime(lines[0], TIME_FORMAT)

    stimuli_rows = []
    for line in lines[1:]:
        stimulus_str, response_str = line.split(";")
        stimulus_time = datetime.strptime(stimulus_str, TIME_FORMAT)
        response_time = datetime.strptime(response_str, TIME_FORMAT)

        stimulus_time_sec = (stimulus_time - test_start_time).total_seconds()
        reaction_time_ms = (response_time - stimulus_time).total_seconds() * 1000.0

        stimuli_rows.append({
            "stimulus_time_s": stimulus_time_sec,
            "reaction_time_ms": reaction_time_ms,
            "is_false_start": reaction_time_ms < config.FALSE_START_MS,
            "is_lapse": reaction_time_ms >= config.LAPSE_THRESHOLD_MS,
        })

    return pd.DataFrame(stimuli_rows)


def load_timestamps(subject, session, drozy_dir=config.DROZY_DIR):
    """Load camera frame timestamps (elapsed time in seconds) from a single session."""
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
    """Interpolate a 1D per-frame signal onto the 18,000-frame (30 Hz) timeline.
    Based on the MATLAB code in 'interpIndices.m', which uses linear interpolation
    between the two nearest frames (idx1 and idx2) with a weight for idx1. (given by the DROZY team)."""
    # Replace -1 (unused idx2 when weight == 1.0) with 0 so NumPy indexing stays valid
    safe_idx2 = np.where(idx2 >= 0, idx2, 0)
    return np.where(
        weights == 1.0,
        signal[idx1],
        weights * signal[idx1] + (1.0 - weights) * signal[safe_idx2],
    )


def load_landmarks(subject, session, dim=3, drozy_dir=config.DROZY_DIR):
    """Load 68 facial landmarks per frame as shape (n_frames, 68, dim)."""
    path = drozy_dir / "annotations-auto" / f"{subject}-{session}-s{dim}.txt"
    # pd.read_csv is much faster than np.loadtxt on large landmark text files
    data = pd.read_csv(path, sep=r"\s+", header=None, dtype=float).to_numpy()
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
