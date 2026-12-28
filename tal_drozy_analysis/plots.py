"""Unified visualization module for Stages 1-5 of the DROZY analysis.

Generates all 15 diagnostic and evaluation figures into ``outputs/stage*/plots/``
using shared matplotlib helpers to eliminate repeated styling boilerplate.

Run from the repository root:
    python -m tal_drozy_analysis.plots
"""

import re
import matplotlib
if matplotlib.get_backend().lower() not in ("module://matplotlib_inline.backend_inline", "agg"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier, plot_tree

from . import app_fatigue_algorithm as app_alg
from . import config, data_and_eda, features, models

STAGE1_PLOTS = config.OUTPUTS_DIR / "stage1_eda" / "plots"
STAGE2_PLOTS = config.OUTPUTS_DIR / "stage2_baseline" / "plots"
STAGE3_PLOTS = config.OUTPUTS_DIR / "stage3_eeg_eog" / "plots"
STAGE4_PLOTS = config.OUTPUTS_DIR / "stage4_multimodal" / "plots"
STAGE5_PLOTS = config.OUTPUTS_DIR / "stage5_detector" / "plots"
PRESENTATION_PLOTS = config.OUTPUTS_DIR / "presentation_plots"


# ---------------------------------------------------------------------------
# Shared plotting helpers
# ---------------------------------------------------------------------------

def _save_fig(fig, save_path):
    """Apply tight layout, ensure parent directory exists, save PNG, and close."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_session_trajectory(ax, df, col, ylabel, title, hline=None):
    """Plot per-subject trajectories (faint gray) + group mean +/- SEM across PVT 1-3."""
    sessions = [1, 2, 3]
    for _, grp in df.groupby("subject"):
        grp = grp.sort_values("session")
        ax.plot(grp["session"], grp[col], "-o", color="gray", alpha=0.32, markersize=4)

    grouped = df.groupby("session")[col]
    ax.errorbar(
        sessions, grouped.mean().reindex(sessions), yerr=grouped.sem().reindex(sessions),
        fmt="-o", color="#1f77b4", linewidth=2.5, markersize=8, capsize=5, label="Group Mean ± SEM",
    )
    if hline is not None:
        val, lbl = hline
        ax.axhline(val, color="crimson", linestyle="--", label=lbl)

    ax.set_xticks(sessions)
    ax.set_xticklabels(["PVT 1\n(Alert)", "PVT 2\n(Night)", "PVT 3\n(Sleep Deprived)"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def _plot_confusion_matrix(fig, ax, y_true, y_pred, labels, title):
    """Render a row-normalized confusion matrix with counts and percentages."""
    n = len(labels)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for r in range(n):
        for c in range(n):
            txt_col = "white" if cm_pct[r, c] > 55 else "black"
            ax.text(c, r, f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)", ha="center", va="center", color=txt_col, fontweight="bold")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_title(title, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")


# ---------------------------------------------------------------------------
# Stage 1 — EDA & Synchronization Sanity Plots (4 figures)
# ---------------------------------------------------------------------------

def plot_sleep_deprivation_trend(summary_df, save_path):
    """Stage 1 Fig 1: KSS, mean RT, and attention lapses across PVT 1 -> 2 -> 3."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    specs = [
        ("kss", "KSS Score (1-9)", "Subjective Sleepiness (KSS)", None),
        ("mean_rt_ms", "Mean RT (ms)", "Mean Reaction Time", (config.LAPSE_THRESHOLD_MS, "500 ms Lapse Threshold")),
        ("n_lapses", "Lapses (RT >= 500 ms)", "Attention Lapses per Session", None),
    ]
    for ax, (col, ylabel, title, hline) in zip(axes, specs):
        _plot_session_trajectory(ax, summary_df, col, ylabel, title, hline=hline)
    fig.suptitle("DROZY Experiment: Behavioral Effect of 28-30h Sleep Deprivation (36 Sessions)", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


def plot_target_and_filtering(save_path, example_subj=6, example_sess=3):
    """Stage 1 Fig 2: Post-1-min mean RT target & dataset filtering (3,383 -> 3,064)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})

    pvt_df = data_and_eda.load_pvt(example_subj, example_sess)
    stim_times = pvt_df["stimulus_time_s"].to_numpy()
    rts = pvt_df["reaction_time_ms"].to_numpy()
    post_rt = data_and_eda.compute_post_1min_mean_rt(stim_times, rts)
    elig = stim_times >= 60.0

    ax1.axvspan(0, 60, color="lightgray", alpha=0.5, label="Excluded (< 60 s: incomplete window)")
    ax1.scatter(stim_times, rts, color="gray", alpha=0.4, s=22, label="Single-stimulus RT")
    ax1.plot(stim_times, post_rt, color="black", linewidth=1.3, alpha=0.7, label="Post-1-min Mean RT (target)")
    ax1.scatter(stim_times[elig & (post_rt < 500)], post_rt[elig & (post_rt < 500)], color="#1f77b4", s=30, zorder=4, label="Negative (< 500 ms)")
    ax1.scatter(stim_times[elig & (post_rt >= 500)], post_rt[elig & (post_rt >= 500)], color="crimson", s=35, zorder=5, label="Positive (>= 500 ms)")
    ax1.axhline(config.LAPSE_THRESHOLD_MS, color="crimson", linestyle="--", linewidth=1.2)
    ax1.set(xlim=(0, 600), xlabel="Time in PVT Session (seconds)", ylabel="Reaction Time (ms)")
    ax1.set_title(f"Target Calculation & First-Minute Filter (Session {example_subj}-{example_sess})", fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="upper right")

    sessions, _ = data_and_eda.get_available_sessions()
    n_excl = n_neg = n_pos = 0
    for subj, sess in sessions:
        df = data_and_eda.load_pvt(subj, sess)
        t, v = df["stimulus_time_s"].to_numpy(), df["reaction_time_ms"].to_numpy()
        p = data_and_eda.compute_post_1min_mean_rt(t, v)
        e = t >= 60.0
        n_excl += int(np.sum(~e))
        n_pos += int(np.sum(e & (p >= config.LAPSE_THRESHOLD_MS)))
        n_neg += int(np.sum(e & (p < config.LAPSE_THRESHOLD_MS)))

    counts = [n_excl, n_neg, n_pos]
    bars = ax2.bar(
        ["Excluded\n(< 60 s)", "Eligible:\nNegative (<500 ms)", "Eligible:\nPositive (>=500 ms)"],
        counts, color=["#b0b0b0", "#1f77b4", "crimson"], edgecolor="black", linewidth=0.7,
    )
    for bar, cnt in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, cnt + 50, str(cnt), ha="center", fontweight="bold")
    ax2.set(ylim=(0, max(counts) * 1.18), ylabel="Number of Stimuli")
    ax2.set_title(f"All 36 Sessions: {sum(counts)} Raw -> {n_neg + n_pos} Eligible\n(Exact Match to Massoz et al., 2016)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    _save_fig(fig, save_path)


def plot_synchronized_modalities(save_path, subj=1, sess=1, t_start=60.0, t_end=85.0):
    """Stage 1 Fig 3: Zoomed 25 s view of EEG Fz, EOG-V, 3D Eye Opening, and PVT sync."""
    raw = data_and_eda.load_psg(subj, sess, preload=True)
    sfreq = raw.info["sfreq"]
    i0, i1 = int(t_start * sfreq), int(t_end * sfreq)
    t_psg = np.arange(i0, i1) / sfreq

    d_raw = features.compute_eye_opening(data_and_eda.load_landmarks(subj, sess, dim=3))
    idx1, idx2, weights = data_and_eda.load_interp_indices(subj, sess)
    eye_30hz = data_and_eda.interpolate_to_30hz(d_raw, idx1, idx2, weights)
    f0, f1 = int(t_start * 30), int(t_end * 30)
    t_cam = np.arange(f0, f1) / 30.0

    csv_stims = data_and_eda.load_pvt(subj, sess)["stimulus_time_s"].to_numpy()
    csv_stims = csv_stims[(csv_stims >= t_start) & (csv_stims <= t_end)]

    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)
    axes[0].plot(t_psg, raw.get_data(picks=["Fz"])[0, i0:i1] * 1e6, color="#2ca02c", linewidth=0.7)
    axes[0].set_ylabel("EEG Fz (µV)")
    axes[0].set_title(f"Synchronized Multimodal Signals — Session {subj}-{sess} ({int(t_start)}-{int(t_end)} s)", fontweight="bold")

    axes[1].plot(t_psg, raw.get_data(picks=["EOG-V"])[0, i0:i1] * 1e6, color="#ff7f0e", linewidth=0.9)
    axes[1].set_ylabel("EOG-V (µV)")

    axes[2].plot(t_cam, eye_30hz[f0:f1], color="#1f77b4", linewidth=1.3)
    axes[2].set_ylabel("3D Eye Opening\nd[n] (mm)")

    axes[3].plot(t_psg, raw.get_data(picks=["PVT"])[0, i0:i1] * 1e3, color="#9467bd", linewidth=1.1, label="EDF PVT Channel (512 Hz)")
    for k, st_time in enumerate(csv_stims):
        axes[3].axvline(st_time, color="crimson", linestyle="--", linewidth=1.4, label="CSV Stimulus Time (pvt-rt)" if k == 0 else None)
    axes[3].set(ylabel="PVT Channel (mV)", xlabel="Elapsed Time in Session (seconds)")
    axes[3].legend(loc="upper right", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    _save_fig(fig, save_path)


def plot_edge_cases_sanity(summary_df, save_path):
    """Stage 1 Fig 4: 15 fps interpolation, inverted 8-2 PVT channel, and 36-session sync error."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    frame_times = data_and_eda.load_timestamps(1, 2)
    eye_raw = features.compute_eye_opening(data_and_eda.load_landmarks(1, 2, dim=3))
    idx1, idx2, weights = data_and_eda.load_interp_indices(1, 2)
    eye_30hz = data_and_eda.interpolate_to_30hz(eye_raw, idx1, idx2, weights)
    t_30hz = np.arange(len(eye_30hz)) / 30.0
    m_raw = (frame_times >= 100.0) & (frame_times <= 103.0)
    m_30 = (t_30hz >= 100.0) & (t_30hz <= 103.0)

    axes[0].plot(t_30hz[m_30], eye_30hz[m_30], "-x", color="#1f77b4", markersize=4, linewidth=1.2, label="Interpolated 30 Hz")
    axes[0].scatter(frame_times[m_raw], eye_raw[m_raw], color="crimson", s=28, zorder=5, label="Recorded 15 fps frames")
    axes[0].set(xlabel="Time (s)", ylabel="3D Eye Opening d[n] (mm)")
    axes[0].set_title("15 fps Bug -> 30 Hz Interpolation\n(Session 1-2, 3 s zoom)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    for subj, sess, col, lbl in [(1, 1, "#1f77b4", "Normal (1-1)"), (8, 2, "crimson", "Inverted + Idle Noise (8-2)")]:
        raw = data_and_eda.load_psg(subj, sess, preload=False)
        sfreq = raw.info["sfreq"]
        t0 = data_and_eda.load_pvt(subj, sess)["stimulus_time_s"].iloc[0]
        sig = raw.get_data(picks=["PVT"])[0, int((t0 - 0.5) * sfreq) : int((t0 + 2.0) * sfreq)] * 1e3
        axes[1].plot(np.arange(len(sig)) / sfreq - 0.5, sig, color=col, alpha=0.85, linewidth=1.2, label=lbl)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.3, label="CSV Stimulus Onset (t = 0)")
    axes[1].set(xlabel="Time Relative to Stimulus (s)", ylabel="PVT Channel (mV)")
    axes[1].set_title("EDF PVT Edge Case (1st Stimulus Zoom)\n(Normal 1-1 vs Inverted/Noisy 8-2)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    ordered = summary_df.sort_values("sync_error_ms")
    axes[2].barh(np.arange(len(ordered)), ordered["sync_error_ms"], color=["crimson" if i else "#2ca02c" for i in ordered["pvt_inverted"]], alpha=0.85)
    axes[2].axvline(ordered["sync_error_ms"].median(), color="black", linestyle="--", label=f"Median = {ordered['sync_error_ms'].median():.2f} ms")
    axes[2].set_yticks([0, len(ordered) // 2, len(ordered) - 1])
    axes[2].set_yticklabels([ordered["session_id"].iloc[0], ordered["session_id"].iloc[len(ordered) // 2], ordered["session_id"].iloc[-1]])
    axes[2].set(xlabel="Median Sync Error (ms)", ylabel="36 Sessions (sorted)")
    axes[2].set_title("EDF <-> CSV Sync Accuracy\n(All 36 Sessions < 12.5 ms)", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="x", alpha=0.3)
    _save_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Stage 2 — Ocular Baseline Plots (3 figures)
# ---------------------------------------------------------------------------

def plot_baseline_and_blinks(save_path, alert_session=(1, 1), sleepy_session=(7, 3)):
    """Stage 2 Fig 1: Adaptive baseline b[n], normalized s[n], and detected blinks."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5))
    cases = [(alert_session, "Alert Session", 100.0, 130.0), (sleepy_session, "Sleepy Session", 200.0, 230.0)]

    for row_idx, ((subj, sess), tag, t0, t1) in enumerate(cases):
        d_raw = features.compute_eye_opening(data_and_eda.load_landmarks(subj, sess, dim=3))
        idx1, idx2, weights = data_and_eda.load_interp_indices(subj, sess)
        d = data_and_eda.interpolate_to_30hz(d_raw, idx1, idx2, weights)
        b, s = features.compute_adaptive_baseline(d)
        blinks_df = features.detect_blinks(s, fps=30.0)

        f0, f1 = int(t0 * 30), int(t1 * 30)
        t = np.arange(f0, f1) / 30.0

        ax_l, ax_r = axes[row_idx, 0], axes[row_idx, 1]
        ax_l.plot(t, d[f0:f1], color="#1f77b4", linewidth=1.2, label="Eye Opening d[n]")
        ax_l.plot(t, b[f0:f1], color="darkorange", linewidth=2.0, label="Adaptive Baseline b[n]")
        ax_l.set(ylabel="Opening (mm)", xlabel="Time (s)")
        ax_l.set_title(f"{tag} ({subj}-{sess}): Eye Opening vs Baseline", fontweight="bold")
        ax_l.legend(loc="lower right", fontsize=8)
        ax_l.grid(alpha=0.3)

        ax_r.plot(t, s[f0:f1], color="black", linewidth=1.1, label="Normalized s[n] = d[n]/b[n]")
        ax_r.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
        seen = {False: False, True: False}
        for _, blk in blinks_df[(blinks_df["end_s"] >= t0) & (blinks_df["start_s"] <= t1)].iterrows():
            is_micro = blk["blink_dur"] >= config.MICROSLEEP_MIN_S
            lbl = None if seen[is_micro] else ("Microsleep (>= 500 ms)" if is_micro else "Normal Blink (< 500 ms)")
            seen[is_micro] = True
            ax_r.axvspan(max(blk["start_s"], t0), min(blk["end_s"], t1), color="crimson" if is_micro else "#1f77b4", alpha=0.28, label=lbl)

        n_micro = int(np.sum(blinks_df["blink_dur"] >= config.MICROSLEEP_MIN_S))
        ax_r.set(ylabel="Normalized Opening s[n]", xlabel="Time (s)", ylim=(0.0, 1.25))
        ax_r.set_title(f"{tag} ({subj}-{sess}): Normalized s[n] & Blinks\n(Full 10 min: {len(blinks_df)} blinks, {n_micro} microsleeps)", fontweight="bold")
        ax_r.legend(loc="lower right", fontsize=8)
        ax_r.grid(alpha=0.3)

    fig.suptitle("Stage 2 Sanity Check: Adaptive Baseline & Blink Segmentation", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


def plot_regression_results(preds_df, reg_df, save_path):
    """Stage 2 Fig 2: True vs Predicted RT scatter plot + RMSE benchmark."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})
    best_name = "SVR RBF (Reg: C=100, eps=30, g=0.1)"
    y_true_s = preds_df["post_1min_mean_rt_ms"].to_numpy() / 1000.0
    y_pred_s = preds_df[f"pred_reg_{best_name}"].to_numpy() / 1000.0
    rbf_row = reg_df[reg_df["model"] == best_name].iloc[0]

    ax1.scatter(y_true_s, y_pred_s, s=10, alpha=0.45, color="#1f77b4", edgecolors="none")
    ax1.plot([0.2, 1.0], [0.2, 1.0], color="crimson", linewidth=2.0, label="Perfect Regressor (y = x)")
    ax1.set(xlim=(0.2, min(2.0, y_true_s.max() + 0.05)), ylim=(0.2, max(0.95, y_pred_s.max() + 0.05)),
            xlabel="True Post-1-Min Mean RT (s)", ylabel="Predicted RT (s)")
    ax1.set_title(f"RBF epsilon-SVR (LOSO CV)\nRMSE = {rbf_row['rmse_ms']:.1f} ms | PCC = {rbf_row['pcc']:.3f}", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    colors = ["#b0b0b0", "#4c78a8", "#6baed6", "#1f77b4", "#e45756", "#b22222"]
    bars = ax2.barh(reg_df["model"], reg_df["rmse_ms"], color=colors[: len(reg_df)], edgecolor="black", linewidth=0.6)
    ax2.invert_yaxis()
    for bar, rmse, pcc in zip(bars, reg_df["rmse_ms"], reg_df["pcc"]):
        ax2.text(rmse + 2.5, bar.get_y() + bar.get_height() / 2, f"{rmse:.1f} ms (r={pcc:.2f})", va="center", fontsize=8.5)
    ax2.set(xlim=(0, reg_df["rmse_ms"].max() * 1.38), xlabel="RMSE (ms) — Lower is Better")
    ax2.set_title("Regression Benchmark vs Paper Ref", fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    _save_fig(fig, save_path)


def plot_classification_results(preds_df, cls_df, save_path):
    """Stage 2 Fig 3: Confusion matrix, model comparison, and per-subject LOSO accuracy."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    best_col = "pred_cls_SVM RBF (Reg: C=1, g=scale)"

    _plot_confusion_matrix(
        fig, axes[0], preds_df["label"].to_numpy(), preds_df[best_col].to_numpy(),
        ["Alert\n(<500 ms)", "Drowsy\n(>=500 ms)"], "RBF-SVM (Reg) Confusion Matrix\n(LOSO CV, N=3,064)",
    )
    axes[0].set(xlabel="Predicted", ylabel="True")

    x, w = np.arange(len(cls_df)), 0.25
    axes[1].bar(x - w, cls_df["accuracy_pct"], width=w, label="Accuracy", color="#1f77b4")
    axes[1].bar(x, cls_df["sensitivity_pct"], width=w, label="Sensitivity (TPR)", color="crimson")
    axes[1].bar(x + w, cls_df["specificity_pct"], width=w, label="Specificity (TNR)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Dummy", "SVM\nLinear", "SVM RBF\n(Paper)", "SVM RBF\n(Reg)", "Paper\nLinear", "Paper\nRBF"], fontsize=7.5)
    axes[1].set(ylim=(0, 108), ylabel="Percentage (%)")
    axes[1].set_title("Classification Benchmark vs Paper", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="y", alpha=0.3)

    subj_ids = sorted(preds_df["subject"].unique())
    subj_accs = [np.mean(preds_df[preds_df["subject"] == s]["label"] == preds_df[preds_df["subject"] == s][best_col]) * 100.0 for s in subj_ids]
    has_pos = [preds_df[preds_df["subject"] == s]["label"].sum() > 0 for s in subj_ids]
    axes[2].bar(subj_ids, subj_accs, color=["#1f77b4" if p else "#8da0cb" for p in has_pos], edgecolor="black", linewidth=0.5)
    axes[2].axhline(np.mean(subj_accs), color="crimson", linestyle="--", label=f"Mean = {np.mean(subj_accs):.1f}%")
    axes[2].set_xticks(subj_ids)
    axes[2].set(ylim=(0, 108), xlabel="Held-Out Subject ID", ylabel="Accuracy (%)")
    axes[2].set_title("RBF-SVM Per-Subject LOSO Accuracy\n(Dark = has drowsy examples)", fontweight="bold")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)
    _save_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Stage 3 — MNE EEG & EOG Diagnostic Plots (4 figures)
# ---------------------------------------------------------------------------

def plot_eog_cleaning(save_path, subj=1, sess=1, t_start=60.0, t_end=80.0):
    """Stage 3 Fig 1: Frontal EEG Fz before vs after MNE EOGRegression."""
    raw = data_and_eda.load_psg(subj, sess, preload=True)
    sfreq = float(raw.info["sfreq"])
    raw_before = raw.copy().pick(config.EEG_CHANNELS + config.EOG_CHANNELS)
    raw_before.filter(*config.EEG_FILTER_HZ, picks="eeg", verbose="ERROR")
    raw_before.notch_filter(config.POWERLINE_NOTCH_HZ, picks="eeg", verbose="ERROR")
    raw_before.filter(*config.EOG_BLINK_FILTER_HZ, picks=["EOG-V"], verbose="ERROR")

    psg_clean = features.preprocess_psg(raw)
    i0, i1 = int(t_start * sfreq), int(t_end * sfreq)
    t = np.arange(i0, i1) / sfreq
    fz_before = raw_before.get_data(picks=["Fz"])[0] * 1e6
    eog_v = raw_before.get_data(picks=["EOG-V"])[0] * 1e6
    fz_after = psg_clean["eeg_uV"][0]

    fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True)
    axes[0].plot(t, eog_v[i0:i1], color="#ff7f0e", linewidth=1.0)
    axes[0].set_ylabel("EOG-V (µV)")
    axes[0].set_title(f"MNE Blink Artifact Removal (EOGRegression) — Session {subj}-{sess} ({int(t_start)}-{int(t_end)} s)", fontweight="bold")

    axes[1].plot(t, fz_before[i0:i1], color="crimson", linewidth=0.9, label=f"Before EOGRegression | corr(Fz, EOG-V) = {np.corrcoef(fz_before, eog_v)[0, 1]:+.2f}")
    axes[2].plot(t, fz_after[i0:i1], color="#2ca02c", linewidth=0.9, label=f"After EOGRegression  | corr(Fz, EOG-V) = {np.corrcoef(fz_after, eog_v)[0, 1]:+.2f}")

    y_lim = max(np.max(np.abs(fz_before[i0:i1])), np.max(np.abs(fz_after[i0:i1]))) * 1.1
    axes[1].set(ylabel="EEG Fz Before (µV)", ylim=(-y_lim, y_lim))
    axes[2].set(ylabel="EEG Fz After (µV)", xlabel="Elapsed Time in Session (seconds)", ylim=(-y_lim, y_lim))
    axes[1].legend(loc="upper right", fontsize=9)
    axes[2].legend(loc="upper right", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    _save_fig(fig, save_path)


def plot_psd_alert_vs_sleepy(save_path, regress_camsync=False):
    """Stage 3 Fig 2 / 2b: Mean relative Welch PSD (Fz & Pz) for PVT 1 vs PVT 3."""
    sessions, _ = data_and_eda.get_available_sessions()
    psd_by_sess, freqs_ref = {1: [], 3: []}, None
    for subj, sess in sessions:
        if sess not in (1, 3):
            continue
        psg = features.preprocess_psg(data_and_eda.load_psg(subj, sess, preload=True), regress_camsync=regress_camsync)
        freqs, psd = welch(psg["eeg_uV"], fs=psg["sfreq"], nperseg=int(4 * psg["sfreq"]), axis=-1)
        freqs_ref = freqs
        m_tot = (freqs >= 0.5) & (freqs <= 30.0)
        tot = np.trapezoid(psd[:, m_tot], freqs[m_tot], axis=-1)[:, np.newaxis]
        psd_by_sess[sess].append(psd / np.where(tot > 0, tot, 1e-12))

    psd_s1, psd_s3 = np.mean(psd_by_sess[1], axis=0), np.mean(psd_by_sess[3], axis=0)
    se_s1 = np.std(psd_by_sess[1], axis=0) / np.sqrt(len(psd_by_sess[1]))
    se_s3 = np.std(psd_by_sess[3], axis=0) / np.sqrt(len(psd_by_sess[3]))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    band_styles = {"delta": ("#e0ecf4", "Delta\n0.5-4"), "theta": ("#fde0dd", "Theta\n4-8"),
                   "alpha": ("#fff7bc", "Alpha\n8-12"), "beta": ("#e5f5e0", "Beta\n12-30")}
    mask = (freqs_ref >= 0.5) & (freqs_ref <= 25.0)
    f = freqs_ref[mask]

    for ax, ch_name in zip(axes, ["Fz", "Pz"]):
        ch_idx = config.EEG_CHANNELS.index(ch_name)
        for b_name, (fl, fh) in config.EEG_BANDS_HZ.items():
            col, lbl = band_styles[b_name]
            ax.axvspan(fl, min(fh, 25.0), color=col, alpha=0.55)
            ax.text((fl + min(fh, 25.0)) / 2, 0.165, lbl, ha="center", va="top", fontsize=8, color="#333333")

        ax.plot(f, psd_s1[ch_idx, mask], color="#1f77b4", linewidth=2.0, label="PVT 1 (Alert, n=12)")
        ax.fill_between(f, psd_s1[ch_idx, mask] - se_s1[ch_idx, mask], psd_s1[ch_idx, mask] + se_s1[ch_idx, mask], color="#1f77b4", alpha=0.2)
        ax.plot(f, psd_s3[ch_idx, mask], color="crimson", linewidth=2.0, label="PVT 3 (Sleep Deprived, n=12)")
        ax.fill_between(f, psd_s3[ch_idx, mask] - se_s3[ch_idx, mask], psd_s3[ch_idx, mask] + se_s3[ch_idx, mask], color="crimson", alpha=0.2)

        if not regress_camsync:
            ax.annotate(
                "15 Hz Cam-Sync\ncrosstalk",
                xy=(15.0, psd_s1[ch_idx, np.argmin(np.abs(freqs_ref - 15.0))]),
                xytext=(16.5, 0.052),
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.1},
                fontsize=8.5, fontweight="bold",
            )
        ax.set(xlim=(0.5, 25.0), ylim=(0.0, 0.175), xlabel="Frequency (Hz)")
        ax.set_title(f"EEG Channel {ch_name}: Mean Relative PSD ± SEM", fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Relative Power Spectral Density (1/Hz)")
    sub = "After EOG + Cam-Sync Regression (15 Hz Crosstalk Reduced)" if regress_camsync else "After EOG Regression Only (15 Hz Cam-Sync Crosstalk Visible)"
    fig.suptitle(f"EEG Spectral Shift Under 28-30h Sleep Deprivation — {sub}", fontsize=12.5, fontweight="bold")
    _save_fig(fig, save_path)


def plot_physiological_sanity(df, save_path):
    """Stage 3 Fig 3: Session progression of EEG/EOG markers + Camera vs EOG blink check."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    sess_df = df.groupby(["subject", "session"]).mean(numeric_only=True).reset_index()

    panels = [
        (axes[0, 0], "w60s_eeg_Pz_rel_alpha", "Relative Alpha Power (Pz)", "EEG Parietal Alpha (8-12 Hz)"),
        (axes[0, 1], "w60s_eeg_Pz_ratio_theta_alpha_beta", "(Theta + Alpha) / Beta Ratio (Pz)", "EEG Fatigue Index (Pz)"),
        (axes[1, 0], "w60s_eog_sem_rel_power", "SEM Relative Power (0.1-0.6 Hz)", "EOG-H Slow Eye Movements (SEM)"),
    ]
    for ax, col, ylabel, title in panels:
        _plot_session_trajectory(ax, sess_df, col, ylabel, title)

    ax4 = axes[1, 1]
    oc_df = features.load_ocular_dataset(rebuild=False)
    aligned = pd.DataFrame({
        "eog_dur": df.groupby(["subject", "session"])["w60s_eog_blink_dur_mean_s"].mean(),
        "cam_dur": oc_df.groupby(["subject", "session"])["w60s_blink_dur"].mean(),
    }).dropna()
    r_val = np.corrcoef(aligned["cam_dur"], aligned["eog_dur"])[0, 1]
    m, b = np.polyfit(aligned["cam_dur"], aligned["eog_dur"], 1)
    xs = np.linspace(aligned["cam_dur"].min(), aligned["cam_dur"].max(), 50)

    ax4.scatter(aligned["cam_dur"], aligned["eog_dur"], color="#2ca02c", s=45, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax4.plot(xs, m * xs + b, color="crimson", linestyle="--", linewidth=1.8, label=f"Linear fit (r = {r_val:.2f})")
    ax4.set(xlabel="Camera 3D Mean Blink Duration (s)", ylabel="EOG-V Mean Blink Duration (s)")
    ax4.set_title("Cross-Modality Sanity Check:\nCamera vs EOG-V Blink Duration (36 Sessions)", fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3)

    fig.suptitle("Stage 3 Physiological Sanity Checks (EEG & EOG Features)", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Stage 4 — Multimodal Ablation & Feature Importance Plots (3 figures)
# ---------------------------------------------------------------------------

def _prettify_feature_name(col):
    """Convert a technical feature column name into a presentation-friendly label."""
    m = re.match(r"^w(\d+)s_(.+)$", col)
    win, rest = (f"{m.group(1)}s", m.group(2)) if m else ("", col)
    suffix = f" ({win})" if win else ""

    exact_map = {
        "eeg_smr_amp_uV": "EEG SMR Attention Amp",
        "eeg_smr_rel_power": "EEG SMR Relative Power",
        "closure_dur": "Eyelid Closure Duration",
        "closed_dur": "Eyelid Closed-Trough Duration",
        "reopening_dur": "Eyelid Reopening Duration",
        "blink_dur": "Camera Blink Duration",
        "n_microsleeps": "Microsleeps (>=0.5s)",
        "eog_blink_dur_mean_s": "EOG Mean Blink Duration",
        "eog_blink_amp_mean_uV": "EOG Mean Blink Amplitude",
        "eog_blink_rate_per_min": "EOG Blink Rate (/min)",
        "eog_slow_blink_count": "EOG Slow Blinks (>=0.35s)",
        "eog_sem_rel_power": "EOG-H SEM Relative Power",
        "eog_sem_log_power": "EOG-H SEM Log Power",
        "eog_sem_rms_uV": "EOG-H SEM Amplitude",
        "eog_sem_active_frac": "EOG-H Active SEM Fraction",
    }
    if rest in exact_map:
        return f"{exact_map[rest]}{suffix}"

    hm = re.match(r"^hist_bin_(\d)$", rest)
    if hm:
        b = int(hm.group(1))
        return f"Eye Opening {b * 10}–{(b + 1) * 10}% Bin{suffix}"

    em = re.match(r"^eeg_([A-Za-z0-9]+)_(.+)$", rest)
    if em:
        ch, metric = em.group(1), em.group(2).replace("ratio_", "").replace("rel_", "Rel ").replace("_", " ").title()
        return f"EEG {ch} {metric}{suffix}"

    return f"{rest.replace('_', ' ')}{suffix}"


def plot_ablation_comparison(binary_df, multi_df, save_path):
    """Stage 4 Fig 1: Clean 5-group ablation comparison (Balanced Accuracy & Macro-F1)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    groups = [
        ("Dummy\n(Majority)", ["Majority Class"]),
        ("Li et al. R\n(Personal)", ["Li et al. R-only (Personal >=1.45)"]),
        ("EEG\nOnly", ["EEG (74)"]),
        ("Eyelids\nOnly", ["Eyelids (105)"]),
        ("Multimodal\nFusion", ["Early Fusion (195)", "Late Fusion (Avg Proba)"]),
    ]

    for ax, df, title in [
        (axes[0], binary_df, "Binary Classification (Drowsy >= 500 ms)"),
        (axes[1], multi_df, "3-Class Fatigue (Alert / Mild / Severe)"),
    ]:
        best_rows = [
            df[df["modality"].isin(mods)].sort_values("balanced_acc_pct", ascending=False).iloc[0]
            for _, mods in groups
        ]
        x, w = np.arange(len(groups)), 0.35
        b1 = ax.bar(x - w / 2, [r["balanced_acc_pct"] for r in best_rows], width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Balanced Accuracy (%)")
        b2 = ax.bar(x + w / 2, [r["macro_f1"] * 100.0 for r in best_rows], width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="Macro-F1 (%)")
        for bars, bold in ((b1, True), (b2, False)):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold" if bold else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=9.5)
        ax.set(ylim=(0, 92), ylabel="Score (%)")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Modality Comparison in Leak-Free 14-Subject LOSO CV (N = 3,064)", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


def plot_multiclass_confusion_matrices(multi_df, preds_df, save_path):
    """Stage 4 Fig 2: 3x3 confusion matrices for Eyelids Baseline vs Best Fusion."""
    y_true = preds_df["fatigue_level"].to_numpy()
    eye_row = multi_df[multi_df["modality"] == "Eyelids (105)"].sort_values("balanced_acc_pct", ascending=False).iloc[0]
    fus_row = multi_df[multi_df["modality"].isin(["Early Fusion (195)", "Late Fusion (Avg Proba)"])].sort_values("balanced_acc_pct", ascending=False).iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    labels = ["Alert\n(<400 ms)", "Mild\n(400-500 ms)", "Severe\n(>=500 ms)"]
    for ax, row, prefix in [(axes[0], eye_row, "Baseline: Eyelids Only"), (axes[1], fus_row, "Best Multimodal Fusion")]:
        tag = f"{row['classifier']}_{row['modality']}".replace(" ", "_").replace("(", "").replace(")", "")
        title = f"{prefix}\n({row['classifier']} — {row['modality']})\nBal Acc = {row['balanced_acc_pct']:.1f}% | Macro-F1 = {row['macro_f1']:.3f}"
        _plot_confusion_matrix(fig, ax, y_true, preds_df[f"pred3_{tag}"].to_numpy(), labels, title)
        ax.set(xlabel="Predicted Fatigue Level", ylabel="True Fatigue Level")

    fig.suptitle("3-Class Fatigue Confusion Matrices (LOSO CV, N=3,064)", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


def plot_feature_importance(imp_df, save_path, top_n=15):
    """Stage 4 Fig 3: Top features with human-readable labels + modality contribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"width_ratios": [1.85, 1]})
    mod_colors = {"Eyelids": "#1f77b4", "EEG": "#2ca02c", "EOG": "#ff7f0e"}

    top = imp_df.head(top_n).iloc[::-1]
    pretty_labels = [_prettify_feature_name(f) for f in top["feature"]]
    ax1.barh(pretty_labels, top["importance"] * 100.0, color=[mod_colors[m] for m in top["modality"]], edgecolor="black", linewidth=0.5)
    ax1.set_xlabel("Feature Importance (%)")
    ax1.set_title(f"Top {top_n} Predictors of 3-Class Fatigue (Random Forest)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=m) for m, c in mod_colors.items()], title="Modality", loc="lower right", fontsize=9)

    share = (imp_df.groupby("modality")["importance"].sum() * 100.0).reindex(["Eyelids", "EEG", "EOG"])
    bars = ax2.bar(share.index, share.values, color=[mod_colors[m] for m in share.index], edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, share.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=10.5)
    ax2.set(ylim=(0, max(share.values) * 1.2), ylabel="Total Importance Share (%)")
    ax2.set_title("Total Contribution by Modality\n(All 195 Features)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    _save_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Stage 5 — Product Camera Thresholds & Compact Detector Plot (1 figure)
# ---------------------------------------------------------------------------

def plot_thresholds_and_validation(compact_df, val_df, save_path):
    """Stage 5 Fig 1: Data-driven eye thresholds & LOSO validation vs full 105 features."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    levels, lvl_labels, lvl_colors = [0, 1, 2], ["Alert\n(<400 ms)", "Mild\n(400-500 ms)", "Severe\n(>=500 ms)"], ["#2ca02c", "#ff7f0e", "crimson"]

    metric_panels = [
        (axes[0], "blink_dur_ratio", 1.15, 1.40, "Blink Duration / Personal Baseline", "Personal Blink Ratio (Median & IQR)\n& Data-Driven Thresholds", ("Mild threshold (1.15x)", "Severe threshold (1.40x)")),
        (axes[1], "n_microsleeps", 3.0, 6.0, "Microsleeps per 60 s Window", "Microsleep Count (Median & IQR)\n& Data-Driven Thresholds", ("Mild threshold (>= 3)", "Severe threshold (>= 6)")),
    ]
    for ax, col, mild_t, sev_t, ylabel, title, (m_lbl, s_lbl) in metric_panels:
        med = np.array([compact_df[compact_df["fatigue_level_3class"] == lv][col].median() for lv in levels])
        q25 = np.array([compact_df[compact_df["fatigue_level_3class"] == lv][col].quantile(0.25) for lv in levels])
        q75 = np.array([compact_df[compact_df["fatigue_level_3class"] == lv][col].quantile(0.75) for lv in levels])
        ax.bar(levels, med, color=lvl_colors, alpha=0.85, edgecolor="black", linewidth=0.7)
        ax.errorbar(levels, med, yerr=[med - q25, q75 - med], fmt="none", ecolor="black", capsize=5)
        ax.axhline(mild_t, color="#ff7f0e", linestyle="--", linewidth=1.4, label=m_lbl)
        ax.axhline(sev_t, color="crimson", linestyle="--", linewidth=1.4, label=s_lbl)
        ax.set_xticks(levels)
        ax.set_xticklabels(lvl_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    x, w = np.arange(3), 0.34
    bin_vals = val_df[val_df["task"] == "Binary (>=500 ms)"]["balanced_acc_pct"].to_numpy()
    cls3_vals = val_df[val_df["task"] == "3-Class (Alert/Mild/Severe)"]["balanced_acc_pct"].to_numpy()
    b1 = axes[2].bar(x - w / 2, bin_vals, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Binary Bal Acc (%)")
    b2 = axes[2].bar(x + w / 2, cls3_vals, width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="3-Class Bal Acc (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["Compact 6\n(No Baseline)", "Compact 7\n(+Personal Blink)", "Full 105\n(Stage 2)"], fontsize=8.5)
    axes[2].set(ylim=(0, 90), ylabel="LOSO Balanced Accuracy (%)")
    axes[2].set_title("Compact Product Detector vs Full 105\n(Benefit of Personal Calibration)", fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 5: Camera-Only Product Detector — Eye Thresholds & LOSO Validation", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Convenience stage runners
# ---------------------------------------------------------------------------

def run_stage1_plots():
    summary_path = config.OUTPUTS_DIR / "stage1_eda" / "session_summary.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else data_and_eda.run_eda()
    plot_sleep_deprivation_trend(summary_df, STAGE1_PLOTS / "fig1_sleep_deprivation_trend.png")
    plot_target_and_filtering(STAGE1_PLOTS / "fig2_pvt_target_and_filtering.png")
    plot_synchronized_modalities(STAGE1_PLOTS / "fig3_synchronized_modalities.png")
    plot_edge_cases_sanity(summary_df, STAGE1_PLOTS / "fig4_edge_cases_sanity.png")


def run_stage2_plots():
    if not (models.STAGE2_DIR / "loso_predictions.csv").exists():
        cls_df, reg_df, preds_df = models.run_baseline_experiments()
    else:
        cls_df = pd.read_csv(models.STAGE2_DIR / "classification_metrics.csv")
        reg_df = pd.read_csv(models.STAGE2_DIR / "regression_metrics.csv")
        preds_df = pd.read_csv(models.STAGE2_DIR / "loso_predictions.csv")
    plot_baseline_and_blinks(STAGE2_PLOTS / "fig1_baseline_and_blinks.png")
    plot_regression_results(preds_df, reg_df, STAGE2_PLOTS / "fig2_regression_scatter.png")
    plot_classification_results(preds_df, cls_df, STAGE2_PLOTS / "fig3_classification_evaluation.png")


def run_stage3_plots():
    df = features.load_eeg_eog_dataset(rebuild=False)
    plot_eog_cleaning(STAGE3_PLOTS / "fig1_mne_eog_cleaning.png")
    plot_psd_alert_vs_sleepy(STAGE3_PLOTS / "fig2_eeg_psd_alert_vs_sleepy.png", regress_camsync=False)
    plot_psd_alert_vs_sleepy(STAGE3_PLOTS / "fig2b_eeg_psd_camsync_cleaned.png", regress_camsync=True)
    plot_physiological_sanity(df, STAGE3_PLOTS / "fig3_physiological_sanity_checks.png")


def run_stage4_plots():
    if not (models.STAGE4_DIR / "multiclass_ablation.csv").exists():
        binary_df, multi_df, imp_df, preds_df = models.run_multimodal_experiments()
    else:
        binary_df = pd.read_csv(models.STAGE4_DIR / "binary_ablation.csv")
        multi_df = pd.read_csv(models.STAGE4_DIR / "multiclass_ablation.csv")
        imp_df = pd.read_csv(models.STAGE4_DIR / "feature_importance.csv")
        preds_df = pd.read_csv(models.STAGE4_DIR / "stage4_predictions.csv")
    plot_ablation_comparison(binary_df, multi_df, STAGE4_PLOTS / "fig1_ablation_comparison.png")
    plot_multiclass_confusion_matrices(multi_df, preds_df, STAGE4_PLOTS / "fig2_multiclass_confusion_matrices.png")
    plot_feature_importance(imp_df, STAGE4_PLOTS / "fig3_feature_importance.png")


def run_stage5_plots():
    compact_df = features.build_compact_camera_dataset()
    val_path = models.STAGE5_DIR / "compact_detector_loso.csv"
    val_df = pd.read_csv(val_path) if val_path.exists() else models.validate_compact_detector_loso(compact_df)
    plot_thresholds_and_validation(compact_df, val_df, STAGE5_PLOTS / "fig1_camera_thresholds_and_detector.png")


# ---------------------------------------------------------------------------
# Presentation Plots — Storyline, ROC/AUC, Personal Calibration & Decision Tree
# ---------------------------------------------------------------------------

def plot_driver_10min_timeline(save_path, subj=14, sess=3):
    """Presentation Fig 1: Leak-free 10-minute timeline of one unseen driver."""
    compact_df = features.build_compact_camera_dataset()
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)
    probs = models.run_loso_proba(
        compact_df[app_alg.FEATURE_ORDER].to_numpy(dtype=float),
        compact_df["fatigue_level_3class"].to_numpy(dtype=int),
        compact_df["subject"].to_numpy(dtype=int),
        rf,
        n_classes=3,
    )
    compact_df["fatigue_score"] = 0.5 * probs[:, 1] + 1.0 * probs[:, 2]

    sub_df = compact_df[(compact_df["subject"] == subj) & (compact_df["session"] == sess)].sort_values("stimulus_time_s")
    t_min = sub_df["stimulus_time_s"].to_numpy() / 60.0

    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True)

    # Panel 1: Live camera metrics
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(t_min, sub_df["percent_closed"] * 100.0, color="#1f77b4", linewidth=2.0, label="Eyes Closed (%)")
    l2 = ax1_r.plot(t_min, sub_df["n_microsleeps"], color="darkorange", linewidth=1.8, linestyle="--", label="Microsleeps / 60 s")
    ax1.set_ylabel("Eyes Closed (%)", color="#1f77b4")
    ax1_r.set_ylabel("Microsleeps / 60 s", color="darkorange")
    ax1.set_title(f"Unseen Driver Timeline — Subject {subj}, Session {sess} (Held Out in LOSO CV)", fontweight="bold")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5)
    ax1.grid(alpha=0.3)

    # Panel 2: Predicted continuous fatigue score over Li et al. 5 fatigue zones
    ax2 = axes[1]
    zones = [
        (0.0, 0.2, "#d9f0d3", "Awake"),
        (0.2, 0.4, "#e5f5e0", "Low"),
        (0.4, 0.6, "#fff7bc", "Medium"),
        (0.6, 0.8, "#fdae6b", "High"),
        (0.8, 1.0, "#f4a582", "Sleep"),
    ]
    for lo, hi, col, lbl in zones:
        ax2.axhspan(lo, hi, color=col, alpha=0.55)
        ax2.text(t_min.max() + 0.08, (lo + hi) / 2, lbl, va="center", fontsize=8, fontweight="bold", color="#333333")
    ax2.plot(t_min, sub_df["fatigue_score"], color="black", linewidth=2.2, label="Predicted Camera Fatigue Score (0–1)")
    ax2.set(ylim=(0.0, 1.0), ylabel="Fatigue Score (0–1)")
    ax2.set_title("Camera Model Output Mapped to Li et al. (2019) 5 Fatigue Levels", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(alpha=0.25)

    # Panel 3: Objective PVT reaction time ground truth
    ax3 = axes[2]
    ax3.plot(t_min, sub_df["post_1min_mean_rt_ms"], color="#9467bd", linewidth=2.0, label="True Post-1-Min Mean RT (ms)")
    ax3.axhline(400.0, color="#ff7f0e", linestyle="--", linewidth=1.3, label="Mild Fatigue Cutoff (400 ms)")
    ax3.axhline(500.0, color="crimson", linestyle="--", linewidth=1.5, label="Severe Lapse Cutoff (500 ms)")
    ax3.set(xlim=(t_min.min(), t_min.max() + 0.7), xlabel="Elapsed Time in Session (minutes)", ylabel="True Mean RT (ms)")
    ax3.set_title("Ground Truth: Objective PVT Reaction Time Over the Same 10 Minutes", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.5)
    ax3.grid(alpha=0.3)

    _save_fig(fig, save_path)


def plot_roc_curves(save_path):
    """Presentation Fig 2: Binary LOSO ROC curves + AUC across modalities & compact camera."""
    combined_df, groups = models.load_combined_dataset()
    compact_df = features.build_compact_camera_dataset()
    y = combined_df["label"].to_numpy(dtype=int)
    subjects = combined_df["subject"].to_numpy(dtype=int)

    rf_compact = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_full = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)

    curve_specs = [
        ("Compact Camera (7 metrics + baseline)", compact_df[app_alg.FEATURE_ORDER].to_numpy(dtype=float), rf_compact, "crimson", 2.6),
        ("Multimodal Early Fusion (195)", combined_df[groups["Early Fusion (195)"]].to_numpy(dtype=float), rf_full, "#2ca02c", 2.2),
        ("Eyelids Only (105 — Stage 2)", combined_df[groups["Eyelids (105)"]].to_numpy(dtype=float), rf_full, "#1f77b4", 2.0),
        ("EEG Only (74 — Stage 3)", combined_df[groups["EEG (74)"]].to_numpy(dtype=float), rf_full, "#9467bd", 1.8),
        ("EOG Only (16 — Stage 3)", combined_df[groups["EOG (16)"]].to_numpy(dtype=float), rf_full, "#ff7f0e", 1.8),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for label, X, clf, col, lw in curve_specs:
        probs = models.run_loso_proba(X, y, subjects, clf, n_classes=2)[:, 1]
        fpr, tpr, _ = roc_curve(y, probs)
        auc_val = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, color=col, linewidth=lw, label=f"{label}  (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Guess (AUC = 0.500)")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.02), xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curves for Severe Drowsiness Detection (RT >= 500 ms, 14-Subject LOSO CV)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    _save_fig(fig, save_path)


def plot_personal_calibration_r_ratio(save_path):
    """Presentation Fig 3: Raw vs Personal-Baseline EEG R across PVT 1-3 vs Li et al. cutoffs."""
    df, _ = models.load_combined_dataset()
    sess_df = df.groupby(["subject", "session"])["eeg_R_mean"].median().reset_index()
    first_ses = sess_df.groupby("subject")["session"].transform("min")
    subj_base = sess_df[sess_df["session"] == first_ses].set_index("subject")["eeg_R_mean"]
    sess_df["eeg_R_personal"] = sess_df["eeg_R_mean"] / sess_df["subject"].map(subj_base)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sessions = [1, 2, 3]
    x_labels = ["PVT 1\n(Alert)", "PVT 2\n(Night)", "PVT 3\n(Sleep Deprived)"]

    panels = [
        (axes[0], "eeg_R_mean", "Raw EEG Fatigue Index R = (Theta+Alpha)/Beta",
         "Raw R Fails Fixed Cutoffs\n(Rested PVT 1 Mean = 2.17 >> 1.45 -> 47.2% Acc)"),
        (axes[1], "eeg_R_personal", "Personalized R(t) / R_alert_baseline",
         "Personal Calibration Aligns Subjects\n(Binary Acc Jumps 47.2% -> 86.4%)"),
    ]
    rng = np.random.default_rng(42)
    for ax, col, ylabel, title in panels:
        box_data = [sess_df[sess_df["session"] == s][col].to_numpy() for s in sessions]
        bp = ax.boxplot(box_data, positions=sessions, widths=0.45, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], ["#a6cee3", "#fdbf6f", "#fb9a99"]):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        for s, vals in zip(sessions, box_data):
            ax.scatter(s + rng.uniform(-0.1, 0.1, len(vals)), vals, color="#222222", s=26, alpha=0.75, zorder=4)

        ax.axhline(1.15, color="#ff7f0e", linestyle="--", linewidth=1.6, label="Li et al. Low Fatigue (1.15)")
        ax.axhline(1.45, color="crimson", linestyle="--", linewidth=1.8, label="Li et al. Sleep Cutoff (1.45)")
        ax.set_xticks(sessions)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Why Personal Calibration Is Essential (Li et al., 2019 EEG Index R on DROZY)", fontsize=13, fontweight="bold")
    _save_fig(fig, save_path)


def plot_example_decision_tree(save_path):
    """Presentation Fig 4: Interpretable depth-3 decision tree in physical camera units."""
    compact_df = features.build_compact_camera_dataset()
    X = compact_df[app_alg.FEATURE_ORDER].to_numpy(dtype=float)
    y = compact_df["fatigue_level_3class"].to_numpy(dtype=int)

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, class_weight="balanced", random_state=42)
    tree.fit(X, y)

    pretty_names = [
        "Eyes Closed (frac)",
        "Eye Opening Ratio",
        "Blink Duration (s)",
        "Blink / Baseline Ratio",
        "Closure Duration (s)",
        "Closed-Eye Dur (s)",
        "Microsleeps / 60s",
    ]
    fig, ax = plt.subplots(figsize=(16, 7.5))
    plot_tree(
        tree,
        feature_names=pretty_names,
        class_names=["Alert", "Mild", "Severe"],
        filled=True,
        rounded=True,
        proportion=True,
        impurity=False,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        "How the Camera Model Decides — Example Interpretable Decision Tree (Depth 3, Physical Units)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    _save_fig(fig, save_path)


def run_presentation_plots():
    """Generate all 4 presentation-focused summary plots into outputs/presentation_plots/."""
    plot_driver_10min_timeline(PRESENTATION_PLOTS / "fig1_driver_10min_timeline.png", subj=14, sess=3)
    plot_roc_curves(PRESENTATION_PLOTS / "fig2_roc_curves_comparison.png")
    plot_personal_calibration_r_ratio(PRESENTATION_PLOTS / "fig3_personal_calibration_R_ratio.png")
    plot_example_decision_tree(PRESENTATION_PLOTS / "fig4_example_decision_tree.png")


def run_all_plots():
    """Generate all figures across Stages 1-5 plus the 4 presentation plots."""
    run_stage1_plots()
    run_stage2_plots()
    run_stage3_plots()
    run_stage4_plots()
    run_stage5_plots()
    run_presentation_plots()
    print("All Stage 1-5 and presentation figures generated successfully.")


if __name__ == "__main__":
    run_all_plots()
