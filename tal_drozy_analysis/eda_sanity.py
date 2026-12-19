"""Stage 1: Exploratory Data Analysis (EDA) and Synchronization Sanity Checks.

Run from the repository root:
    python -m tal_drozy_analysis.eda_sanity
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data_loader


def detect_edf_pvt_onsets(
    raw_pvt_signal: np.ndarray,
    sfreq: float,
    inverted: bool = False,
) -> np.ndarray:
    """Detect stimulus onset times (seconds) from the EDF ``PVT`` square-wave channel.

    Normally the PVT channel switches to +3V on stimulus appearance and -3V on mouse
    click. In session 8-2 the channel polarity is inverted (-3V on stimulus, +3V on
    click), so setting ``inverted=True`` flips the signal before edge detection.
    """
    sig = np.asarray(raw_pvt_signal, dtype=np.float64)
    if inverted:
        sig = -sig

    hi = np.percentile(sig, 99.5)
    lo = np.percentile(sig, 0.5)
    if hi - lo <= 0:
        return np.array([], dtype=np.float64)

    # Stimulus ON is the highest level; resting/click is lower
    thresh = lo + 0.75 * (hi - lo)
    above = sig > thresh
    rising_idx = np.flatnonzero(np.diff(above.astype(np.int8)) == 1) + 1

    # Enforce 1.5 s debounce (minimum inter-stimulus interval is 2 s)
    min_gap = int(1.5 * sfreq)
    deduped: list[int] = []
    for idx in rising_idx:
        if not deduped or (idx - deduped[-1]) >= min_gap:
            deduped.append(int(idx))

    return np.asarray(deduped, dtype=np.float64) / sfreq


def compute_post_stimulus_mean_rt(
    stim_elapsed_s: np.ndarray,
    rt_ms: np.ndarray,
    is_valid: np.ndarray,
    window_s: float = config.POST_STIMULUS_TARGET_WINDOW_S,
) -> np.ndarray:
    """Compute post-stimulus 1-minute mean RT for each stimulus (Massoz et al., 2016, Sec. 5.5).

    For each stimulus at time ``t_i``, computes the mean RT across valid stimuli
    occurring in ``[t_i, t_i + window_s]``.
    """
    valid_times = stim_elapsed_s[is_valid]
    valid_rts = rt_ms[is_valid]
    means = np.full(len(stim_elapsed_s), np.nan, dtype=np.float64)

    for i, t_i in enumerate(stim_elapsed_s):
        mask = (valid_times >= t_i) & (valid_times <= t_i + window_s)
        if np.any(mask):
            means[i] = float(np.mean(valid_rts[mask]))
    return means


def run_stage1_eda(
    drozy_dir: Path = config.DROZY_DIR,
    output_dir: Path = config.OUTPUTS_DIR / "stage1_eda",
) -> tuple[pd.DataFrame, dict]:
    """Execute full Stage 1 inventory, EDA, and synchronization sanity checks."""
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory = data_loader.discover_sessions(drozy_dir)
    kss_df = data_loader.load_kss(drozy_dir).set_index(["subject", "session"])

    session_rows: list[dict] = []
    all_stimuli_rows: list[pd.DataFrame] = []

    for sid in inventory["complete"]:
        # 1. PVT
        _, pvt_df = data_loader.load_pvt(sid.subject, sid.session, drozy_dir)
        valid_mask = ~pvt_df["is_false_start"].to_numpy()
        pvt_df["post_1min_mean_rt_ms"] = compute_post_stimulus_mean_rt(
            pvt_df["stim_elapsed_s"].to_numpy(),
            pvt_df["rt_ms"].to_numpy(),
            valid_mask,
        )
        pvt_df["subject"] = sid.subject
        pvt_df["session"] = sid.session
        pvt_df["session_id"] = sid.label
        kss_val = kss_df.loc[(sid.subject, sid.session), "kss"]
        pvt_df["kss"] = kss_val
        all_stimuli_rows.append(pvt_df)

        # 2. Timestamps & interpIndices
        ts_df = data_loader.load_timestamps(sid.subject, sid.session, drozy_dir)
        dt_ms = np.diff(ts_df["elapsed_ms"].to_numpy())
        median_fps = 1000.0 / float(np.median(dt_ms))
        idx1, idx2, weights = data_loader.load_interp_indices(sid.subject, sid.session, drozy_dir)
        n_frames_ts = len(ts_df)
        n_interp_rows = len(idx1)
        invalid_idx1 = int(np.sum((idx1 < 0) | (idx1 >= n_frames_ts)))
        invalid_idx2 = int(np.sum((weights < 1.0 - 1e-12) & ((idx2 < 0) | (idx2 >= n_frames_ts))))
        pct_interpolated = float(np.mean(weights < 1.0 - 1e-12) * 100.0)

        # Check line count match for s3 landmarks without loading full file into RAM twice
        s3_path = drozy_dir / "annotations-auto" / f"{sid.label}-s3.txt"
        with s3_path.open("r", encoding="utf-8") as fh:
            n_frames_s3 = sum(1 for _ in fh)

        # 3. PSG header & PVT sync check
        raw_full = data_loader.load_psg(
            sid.subject, sid.session, drozy_dir, preload=False, drop_extra_channels=False
        )
        has_oz = "Oz" in raw_full.ch_names
        sfreq = float(raw_full.info["sfreq"])
        edf_duration_s = raw_full.n_times / sfreq

        # Load only the PVT sync channel to check alignment with pvt-rt/*.csv
        # Also detect inverted PVT channel polarity (observed in session 8-2)
        pvt_ch = raw_full.get_data(picks=["PVT"])[0]
        csv_onsets_s = pvt_df["stim_elapsed_s"].to_numpy()
        edf_pos = detect_edf_pvt_onsets(pvt_ch, sfreq, inverted=False)
        edf_neg = detect_edf_pvt_onsets(pvt_ch, sfreq, inverted=True)

        def _median_diff_ms(onsets: np.ndarray) -> float:
            if len(onsets) == 0 or len(csv_onsets_s) == 0:
                return float("inf")
            return float(np.median(np.min(np.abs(csv_onsets_s[:, None] - onsets[None, :]), axis=1)) * 1000.0)

        if _median_diff_ms(edf_neg) < _median_diff_ms(edf_pos):
            edf_onsets_s = edf_neg
            pvt_channel_inverted = True
        else:
            edf_onsets_s = edf_pos
            pvt_channel_inverted = False

        if len(edf_onsets_s) > 0 and len(csv_onsets_s) > 0:
            nearest_diffs = np.min(np.abs(csv_onsets_s[:, None] - edf_onsets_s[None, :]), axis=1)
            sync_median_abs_ms = float(np.median(nearest_diffs) * 1000.0)
            sync_p95_abs_ms = float(np.percentile(nearest_diffs, 95) * 1000.0)
            sync_max_abs_ms = float(np.max(nearest_diffs) * 1000.0)
        else:
            sync_median_abs_ms = np.nan
            sync_p95_abs_ms = np.nan
            sync_max_abs_ms = np.nan

        valid_pvt = pvt_df[~pvt_df["is_false_start"]]
        # Count stimuli that have a full 60 s pre-stimulus window AND valid post-stimulus 1-min mean
        eligible_60s = valid_pvt[valid_pvt["stim_elapsed_s"] >= 60.0]

        session_rows.append(
            {
                "session_id": sid.label,
                "subject": sid.subject,
                "session": sid.session,
                "kss": kss_val,
                "n_stimuli_total": len(pvt_df),
                "n_false_starts": int(pvt_df["is_false_start"].sum()),
                "n_overruns": int(pvt_df["is_overrun"].sum()),
                "n_lapses_single": int(valid_pvt["is_lapse"].sum()),
                "n_eligible_pre60": len(eligible_60s),
                "n_pos_post1min_ge500": int((eligible_60s["post_1min_mean_rt_ms"] >= 500.0).sum()),
                "mean_rt_ms": float(valid_pvt["rt_ms"].mean()),
                "median_rt_ms": float(valid_pvt["rt_ms"].median()),
                "n_frames_ts": n_frames_ts,
                "n_frames_s3": n_frames_s3,
                "frames_match": n_frames_ts == n_frames_s3,
                "median_fps": round(median_fps, 2),
                "n_interp_rows": n_interp_rows,
                "pct_interpolated": round(pct_interpolated, 2),
                "invalid_idx1": invalid_idx1,
                "invalid_idx2": invalid_idx2,
                "edf_sfreq": sfreq,
                "edf_duration_s": round(edf_duration_s, 3),
                "edf_n_channels_raw": len(raw_full.ch_names),
                "has_oz": has_oz,
                "pvt_channel_inverted": pvt_channel_inverted,
                "n_edf_pvt_pulses": len(edf_onsets_s),
                "sync_median_abs_ms": round(sync_median_abs_ms, 2),
                "sync_p95_abs_ms": round(sync_p95_abs_ms, 2),
                "sync_max_abs_ms": round(sync_max_abs_ms, 2),
            }
        )

    summary_df = pd.DataFrame(session_rows)
    all_stim_df = pd.concat(all_stimuli_rows, ignore_index=True)

    # Aggregate statistics across all sessions
    valid_all = all_stim_df[~all_stim_df["is_false_start"]]
    elig_all = valid_all[valid_all["stim_elapsed_s"] >= 60.0]
    elig_60_540 = valid_all[
        (valid_all["stim_elapsed_s"] >= 60.0) & (valid_all["stim_elapsed_s"] <= 540.0)
    ]

    overall = {
        "n_complete_sessions": len(inventory["complete"]),
        "missing_sessions": [s.label for s in inventory["missing"]],
        "incomplete_sessions": [s.label for s in inventory["incomplete"]],
        "n_subjects_present": int(summary_df["subject"].nunique()),
        "total_stimuli_raw": int(len(all_stim_df)),
        "total_false_starts_lt100ms": int(all_stim_df["is_false_start"].sum()),
        "total_overruns_ge30s": int(all_stim_df["is_overrun"].sum()),
        "total_valid_stimuli": int(len(valid_all)),
        "valid_stimuli_all_post1min_ge500": int((valid_all["post_1min_mean_rt_ms"] >= 500.0).sum()),
        "eligible_ge60s_total": int(len(elig_all)),
        "eligible_ge60s_post1min_ge500": int((elig_all["post_1min_mean_rt_ms"] >= 500.0).sum()),
        "eligible_60_to_540s_total": int(len(elig_60_540)),
        "eligible_60_to_540s_post1min_ge500": int(
            (elig_60_540["post_1min_mean_rt_ms"] >= 500.0).sum()
        ),
        "all_frames_match_ts_s3": bool(summary_df["frames_match"].all()),
        "any_invalid_interp_indices": bool(
            (summary_df["invalid_idx1"].sum() + summary_df["invalid_idx2"].sum()) > 0
        ),
        "sessions_with_15fps_bug": summary_df.loc[
            summary_df["median_fps"] < 20.0, "session_id"
        ].tolist(),
        "sessions_with_oz": summary_df.loc[summary_df["has_oz"], "session_id"].tolist(),
        "sessions_with_inverted_pvt_ch": summary_df.loc[
            summary_df["pvt_channel_inverted"], "session_id"
        ].tolist(),
        "sync_median_of_medians_ms": round(float(summary_df["sync_median_abs_ms"].median()), 2),
        "sync_max_of_medians_ms": round(float(summary_df["sync_median_abs_ms"].max()), 2),
        "by_session_number": {
            int(ses): {
                "n_sessions": int(len(grp)),
                "mean_kss": round(float(grp["kss"].mean()), 2),
                "mean_rt_ms": round(float(grp["mean_rt_ms"].mean()), 1),
                "total_single_lapses": int(grp["n_lapses_single"].sum()),
            }
            for ses, grp in summary_df.groupby("session")
        },
    }

    summary_df.to_csv(output_dir / "session_summary.csv", index=False)
    (output_dir / "overall_sanity_report.json").write_text(
        json.dumps(overall, indent=2), encoding="utf-8"
    )
    return summary_df, overall


def main() -> None:
    """CLI entry point for Stage 1 EDA and sanity checks."""
    summary_df, overall = run_stage1_eda()
    print("=== DROZY Stage 1 EDA & Sanity Check Summary ===")
    print(json.dumps(overall, indent=2))
    print("\n=== Per-Session Summary (key columns) ===")
    cols = [
        "session_id",
        "kss",
        "n_stimuli_total",
        "n_false_starts",
        "mean_rt_ms",
        "n_lapses_single",
        "median_fps",
        "pct_interpolated",
        "sync_median_abs_ms",
        "has_oz",
    ]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
