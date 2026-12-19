"""Read-only data loaders for all modalities of the DROZY dataset.

Handles known DROZY quirks and edge cases explicitly:
- macOS AppleDouble junk files (e.g. ``._2-3.csv`` in ``pvt-rt/``)
- 6 missing sessions out of 42 (``7-1, 9-1, 10-2, 12-2, 12-3, 13-3``)
- 15 fps darkness recording bug (sessions 2 & 3 of subjects 1-8) via ``interpIndices``
- 1-based MATLAB frame indexing inside ``interpIndices``
- Extra ``Oz`` EEG channel present only in sessions ``1-1`` and ``2-1``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import mne
import numpy as np
import pandas as pd

from . import config

SESSION_FILE_PATTERN = re.compile(r"^(\d+)-(\d+)$")
PVT_TIMESTAMP_FMT = "%Y-%m-%d_%H.%M.%S.%f"


@dataclass(frozen=True, order=True)
class SessionID:
    """Identifier for a single DROZY recording session (subject, session)."""

    subject: int
    session: int

    @property
    def label(self) -> str:
        """Return standard DROZY filename stem, e.g. '1-1'."""
        return f"{self.subject}-{self.session}"


def _parse_session_stems(directory: Path, suffix: str, strip_tail: str = "") -> set[SessionID]:
    """Return all valid SessionIDs in ``directory`` matching ``<sub >- <ses><strip_tail><suffix>``.

    Automatically skips hidden/junk files such as macOS ``._*.csv``.
    """
    found: set[SessionID] = set()
    if not directory.exists():
        return found

    for path in directory.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        if not path.name.endswith(suffix):
            continue
        stem = path.name[: -len(suffix)]
        if strip_tail:
            if not stem.endswith(strip_tail):
                continue
            stem = stem[: -len(strip_tail)]
        match = SESSION_FILE_PATTERN.match(stem)
        if match:
            found.add(SessionID(int(match.group(1)), int(match.group(2))))
    return found


def discover_sessions(drozy_dir: Path = config.DROZY_DIR) -> dict[str, list[SessionID]]:
    """Inspect all DROZY modality folders and return complete and missing sessions.

    Returns a dictionary with keys:
    - ``complete``: sorted SessionIDs present in all required modalities
    - ``missing``: sorted SessionIDs out of the 42 expected sessions that are absent
    - ``incomplete``: sorted SessionIDs present in some but not all modalities
    """
    modality_sets = {
        "pvt_rt": _parse_session_stems(drozy_dir / "pvt-rt", ".csv"),
        "psg": _parse_session_stems(drozy_dir / "psg", ".edf"),
        "landmarks_2d": _parse_session_stems(drozy_dir / "annotations-auto", ".txt", "-s2"),
        "landmarks_3d": _parse_session_stems(drozy_dir / "annotations-auto", ".txt", "-s3"),
        "timestamps": _parse_session_stems(drozy_dir / "timestamps", ".txt"),
        "interp_indices": _parse_session_stems(drozy_dir / "interpIndices", ".txt"),
    }

    all_expected = {
        SessionID(sub, ses)
        for sub in range(1, config.NUM_SUBJECTS + 1)
        for ses in range(1, config.NUM_SESSIONS_PER_SUBJECT + 1)
    }
    complete = set.intersection(*modality_sets.values()) if modality_sets else set()
    any_present = set.union(*modality_sets.values()) if modality_sets else set()
    incomplete = any_present - complete
    missing = all_expected - any_present

    return {
        "complete": sorted(complete),
        "missing": sorted(missing),
        "incomplete": sorted(incomplete),
    }


def load_kss(drozy_dir: Path = config.DROZY_DIR) -> pd.DataFrame:
    """Load Karolinska Sleepiness Scale (KSS) scores from ``KSS.txt``.

    Test 7-1 is encoded as 0 in the raw file (session did not occur) and converted to NaN.
    """
    kss_path = drozy_dir / "KSS.txt"
    matrix = np.loadtxt(kss_path, dtype=float)
    if matrix.shape != (config.NUM_SUBJECTS, config.NUM_SESSIONS_PER_SUBJECT):
        raise ValueError(f"Unexpected KSS.txt shape: {matrix.shape}")

    rows = []
    for sub_idx in range(config.NUM_SUBJECTS):
        for ses_idx in range(config.NUM_SESSIONS_PER_SUBJECT):
            val = matrix[sub_idx, ses_idx]
            rows.append(
                {
                    "subject": sub_idx + 1,
                    "session": ses_idx + 1,
                    "session_id": f"{sub_idx + 1}-{ses_idx + 1}",
                    "kss": np.nan if val == 0 else int(val),
                }
            )
    return pd.DataFrame(rows)


def _parse_pvt_timestamp(raw_ts: str) -> datetime:
    """Parse a DROZY PVT timestamp string (``YYYY-MM-DD_HH.MM.SS.mmm``)."""
    return datetime.strptime(raw_ts.strip(), PVT_TIMESTAMP_FMT)


def load_pvt(
    subject: int,
    session: int,
    drozy_dir: Path = config.DROZY_DIR,
) -> tuple[datetime, pd.DataFrame]:
    """Load PVT stimulus and response times for a single session.

    Returns
    -------
    session_start : datetime
        Header timestamp marking the start of the 10-minute PVT recording.
    df : pd.DataFrame
        One row per stimulus with columns:
        ``stimulus_idx, stim_time, resp_time, stim_elapsed_s, resp_elapsed_s,
        rt_ms, is_false_start, is_lapse, is_overrun``.
    """
    path = drozy_dir / "pvt-rt" / f"{subject}-{session}.csv"
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty PVT file: {path}")

    session_start = _parse_pvt_timestamp(lines[0])
    records = []
    for idx, line in enumerate(lines[1:]):
        parts = line.split(";")
        if len(parts) != 2:
            raise ValueError(f"Malformed PVT row {idx + 2} in {path}: {line!r}")
        stim_dt = _parse_pvt_timestamp(parts[0])
        resp_dt = _parse_pvt_timestamp(parts[1])
        stim_elapsed_s = (stim_dt - session_start).total_seconds()
        resp_elapsed_s = (resp_dt - session_start).total_seconds()
        rt_ms = (resp_dt - stim_dt).total_seconds() * 1000.0
        records.append(
            {
                "stimulus_idx": idx,
                "stim_time": stim_dt,
                "resp_time": resp_dt,
                "stim_elapsed_s": stim_elapsed_s,
                "resp_elapsed_s": resp_elapsed_s,
                "rt_ms": rt_ms,
                "is_false_start": rt_ms < config.PVT_FALSE_START_MS,
                "is_lapse": rt_ms >= config.PVT_LAPSE_THRESHOLD_MS,
                "is_overrun": rt_ms >= config.PVT_OVERRUN_MS,
            }
        )

    return session_start, pd.DataFrame(records)


def load_timestamps(
    subject: int,
    session: int,
    drozy_dir: Path = config.DROZY_DIR,
) -> pd.DataFrame:
    """Load per-frame camera timestamps and elapsed time (seconds) for a session."""
    path = drozy_dir / "timestamps" / f"{subject}-{session}.txt"
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] != 8:
        raise ValueError(f"Unexpected timestamps shape in {path}: {data.shape}")

    df = pd.DataFrame(
        data,
        columns=["year", "month", "day", "hour", "minute", "second", "ms", "elapsed_ms"],
    )
    df["elapsed_s"] = df["elapsed_ms"] / 1000.0
    return df


def load_interp_indices(
    subject: int,
    session: int,
    drozy_dir: Path = config.DROZY_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load interpolation indices mapping recorded video frames onto the 18,000-frame 30 Hz grid.

    Returns ``(idx1_zero_based, idx2_zero_based, weight1)`` where ``idx2_zero_based`` is
    ``-1`` whenever ``weight1 == 1.0`` (exact frame match; raw file stores ``0``).
    """
    path = drozy_dir / "interpIndices" / f"{subject}-{session}.txt"
    arr = np.loadtxt(path)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Unexpected interpIndices shape in {path}: {arr.shape}")

    # Raw indices are 1-based (0 indicates unused second index when weight == 1.0)
    idx1 = arr[:, 0].astype(np.int64) - 1
    idx2 = arr[:, 1].astype(np.int64) - 1
    weights = arr[:, 2].astype(np.float64)
    return idx1, idx2, weights


def interpolate_to_30hz(
    values: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Interpolate a per-frame array (length ``n_raw_frames``) onto the uniform 30 Hz PVT grid.

    Supports 1D signals (e.g. eye opening ``d[n]``) as well as N-D arrays whose
    first axis is frames (e.g. ``(n_frames, 68, 3)``).
    """
    n_raw = values.shape[0]
    out_shape = (len(idx1),) + values.shape[1:]
    out = np.full(out_shape, np.nan, dtype=np.float64)

    valid_exact = (idx1 >= 0) & (idx1 < n_raw) & (weights >= 1.0 - 1e-12)
    valid_interp = (
        (idx1 >= 0)
        & (idx1 < n_raw)
        & (idx2 >= 0)
        & (idx2 < n_raw)
        & (weights < 1.0 - 1e-12)
    )

    out[valid_exact] = values[idx1[valid_exact]]

    if np.any(valid_interp):
        w = weights[valid_interp].reshape((-1,) + (1,) * (values.ndim - 1))
        out[valid_interp] = (
            w * values[idx1[valid_interp]] + (1.0 - w) * values[idx2[valid_interp]]
        )

    return out


def load_landmarks(
    subject: int,
    session: int,
    dim: Literal[2, 3] = 3,
    drozy_dir: Path = config.DROZY_DIR,
) -> np.ndarray:
    """Load automatic 68-point facial landmarks as shape ``(n_frames, 68, dim)``."""
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    path = drozy_dir / "annotations-auto" / f"{subject}-{session}-s{dim}.txt"
    arr = np.loadtxt(path, dtype=np.float64)
    expected_cols = 68 * dim
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(f"Unexpected landmarks shape in {path}: {arr.shape}")
    return arr.reshape(-1, 68, dim)


def load_psg(
    subject: int,
    session: int,
    drozy_dir: Path = config.DROZY_DIR,
    preload: bool = False,
    drop_extra_channels: bool = True,
) -> mne.io.BaseRaw:
    """Load a DROZY polysomnography EDF recording using MNE-Python.

    Parameters
    ----------
    drop_extra_channels : bool, default True
        If True, drops optional channel ``Oz`` (recorded only in sessions 1-1 and 2-1)
        so all 36 sessions share an identical 11-channel layout.
    """
    path = drozy_dir / "psg" / f"{subject}-{session}.edf"
    raw = mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")

    if drop_extra_channels:
        extras = [ch for ch in config.EXTRA_OPTIONAL_CHANNELS if ch in raw.ch_names]
        if extras:
            raw.drop_channels(extras)

    ch_types: dict[str, str] = {}
    for ch in raw.ch_names:
        if ch in config.EEG_CHANNELS or ch in config.EXTRA_OPTIONAL_CHANNELS:
            ch_types[ch] = "eeg"
        elif ch in config.EOG_CHANNELS:
            ch_types[ch] = "eog"
        elif ch == "EMG":
            ch_types[ch] = "emg"
        elif ch == "ECG":
            ch_types[ch] = "ecg"
        elif ch in config.SYNC_CHANNELS:
            ch_types[ch] = "misc"
    raw.set_channel_types(ch_types, on_unit_change="ignore")

    return raw
