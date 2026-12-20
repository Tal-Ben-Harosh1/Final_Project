"""Stage 1: Visual summary of the DROZY experiment, raw signals, and sanity checks.

Generates 4 figures in outputs/stage1_eda/plots/:
1. Sleep deprivation trend across PVT1 -> PVT2 -> PVT3 (KSS, RT, lapses)
2. Post-1-min mean RT calculation & first-minute filtering (3,383 -> 3,064 examples)
3. Synchronized multimodal measurements (EEG, EOG, 3D eye opening, PVT)
4. Edge cases handled in Stage 1 (15 fps interpolation, inverted 8-2 PVT, sync error)

Run from the repository root:
    python -m tal_drozy_analysis.eda_plots
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data_loader, eda_sanity

PLOTS_DIR = config.OUTPUTS_DIR / "stage1_eda" / "plots"


def compute_eye_opening_3d(landmarks_3d):
    """Compute average vertical eyelid distance d[n] (in mm) across both eyes."""
    distances = [
        np.linalg.norm(landmarks_3d[:, upper, :] - landmarks_3d[:, lower, :], axis=1)
        for upper, lower in config.EYELID_PAIRS
    ]
    return np.mean(distances, axis=0)


def plot_sleep_deprivation_trend(summary_df, save_path):
    """Figure 1: KSS, mean RT, and attention lapses across PVT sessions 1, 2, 3."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    sessions = [1, 2, 3]
    labels = ["PVT 1\n(Alert)", "PVT 2\n(Night)", "PVT 3\n(Sleep Deprived)"]

    metrics = [
        ("kss", "KSS Score (1-9)", "Subjective Sleepiness (KSS)"),
        ("mean_rt_ms", "Mean RT (ms)", "Mean Reaction Time"),
        ("n_lapses", "Lapses (RT >= 500 ms)", "Attention Lapses per Session"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics):
        # Plot each subject as a faint line to show individual trajectories
        for _, subj_df in summary_df.groupby("subject"):
            subj_df = subj_df.sort_values("session")
            ax.plot(subj_df["session"], subj_df[col], "-o", color="gray", alpha=0.35, markersize=4)

        # Plot group mean +/- SEM in bold
        grouped = summary_df.groupby("session")[col]
        means = grouped.mean().reindex(sessions)
        sems = grouped.sem().reindex(sessions)
        ax.errorbar(
            sessions, means, yerr=sems, fmt="-o", color="#1f77b4",
            linewidth=2.5, markersize=8, capsize=5, label="Group Mean ± SEM"
        )

        if col == "mean_rt_ms":
            ax.axhline(config.LAPSE_THRESHOLD_MS, color="crimson", linestyle="--", label="500 ms Lapse Threshold")

        ax.set_xticks(sessions)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("DROZY Experiment: Behavioral Effect of 28-30h Sleep Deprivation (36 Sessions)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_target_and_filtering(save_path, example_subj=6, example_sess=3):
    """Figure 2: Post-1-min mean RT calculation and dataset-wide filtering (3,383 -> 3,064)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})

    # --- Left panel: single sleepy session showing raw RT vs post-1-min mean RT ---
    pvt_df = data_loader.load_pvt(example_subj, example_sess)
    stim_times = pvt_df["stimulus_time_s"].to_numpy()
    rts = pvt_df["reaction_time_ms"].to_numpy()
    post_mean_rt = eda_sanity.compute_post_1min_mean_rt(stim_times, rts)

    eligible = stim_times >= 60.0
    is_positive = eligible & (post_mean_rt >= config.LAPSE_THRESHOLD_MS)
    is_negative = eligible & (post_mean_rt < config.LAPSE_THRESHOLD_MS)

    ax1.axvspan(0, 60, color="lightgray", alpha=0.5, label="Excluded (< 60 s: incomplete window)")
    ax1.scatter(stim_times, rts, color="gray", alpha=0.4, s=22, label="Single-stimulus RT")
    ax1.plot(stim_times, post_mean_rt, color="black", linewidth=1.3, alpha=0.7, label="Post-1-min Mean RT (target)")
    ax1.scatter(stim_times[is_negative], post_mean_rt[is_negative], color="#1f77b4", s=30, zorder=4, label="Negative (< 500 ms)")
    ax1.scatter(stim_times[is_positive], post_mean_rt[is_positive], color="crimson", s=35, zorder=5, label="Positive (>= 500 ms)")
    ax1.axhline(config.LAPSE_THRESHOLD_MS, color="crimson", linestyle="--", linewidth=1.2)

    ax1.set_xlim(0, 600)
    ax1.set_xlabel("Time in PVT Session (seconds)")
    ax1.set_ylabel("Reaction Time (ms)")
    ax1.set_title(f"Target Calculation & First-Minute Filter (Session {example_subj}-{example_sess})", fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="upper right")

    # --- Right panel: overall dataset filtering breakdown across all 36 sessions ---
    available_sessions, _ = data_loader.get_available_sessions()
    n_excluded = 0
    n_neg = 0
    n_pos = 0
    for subj, sess in available_sessions:
        df = data_loader.load_pvt(subj, sess)
        times = df["stimulus_time_s"].to_numpy()
        vals = df["reaction_time_ms"].to_numpy()
        post = eda_sanity.compute_post_1min_mean_rt(times, vals)
        elig = times >= 60.0
        n_excluded += int(np.sum(~elig))
        n_pos += int(np.sum(elig & (post >= config.LAPSE_THRESHOLD_MS)))
        n_neg += int(np.sum(elig & (post < config.LAPSE_THRESHOLD_MS)))

    categories = ["Excluded\n(< 60 s)", "Eligible:\nNegative (<500 ms)", "Eligible:\nPositive (>=500 ms)"]
    counts = [n_excluded, n_neg, n_pos]
    colors = ["#b0b0b0", "#1f77b4", "crimson"]

    bars = ax2.bar(categories, counts, color=colors, edgecolor="black", linewidth=0.7)
    for bar, count in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, count + 50, f"{count}", ha="center", fontweight="bold")

    ax2.set_ylim(0, max(counts) * 1.18)
    ax2.set_ylabel("Number of Stimuli")
    ax2.set_title(f"All 36 Sessions: {sum(counts)} Raw -> {n_neg + n_pos} Eligible\n(Exact Match to Massoz et al., 2016)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_synchronized_modalities(save_path, subj=1, sess=1, t_start=60.0, t_end=85.0):
    """Figure 3: Zoomed 25-second view of EEG, EOG, 3D Eye Opening, and PVT sync."""
    raw = data_loader.load_psg(subj, sess, preload=True)
    sfreq = raw.info["sfreq"]
    i0, i1 = int(t_start * sfreq), int(t_end * sfreq)
    t_psg = np.arange(i0, i1) / sfreq

    # Convert EEG and EOG from Volts to microvolts (uV) for readability
    eeg_fz = raw.get_data(picks=["Fz"])[0, i0:i1] * 1e6
    eog_v = raw.get_data(picks=["EOG-V"])[0, i0:i1] * 1e6
    pvt_ch = raw.get_data(picks=["PVT"])[0, i0:i1] * 1e3  # mV

    # Load 3D eye opening and interpolate onto uniform 30 Hz timeline
    landmarks_3d = data_loader.load_landmarks(subj, sess, dim=3)
    eye_open_raw = compute_eye_opening_3d(landmarks_3d)
    idx1, idx2, weights = data_loader.load_interp_indices(subj, sess)
    eye_open_30hz = data_loader.interpolate_to_30hz(eye_open_raw, idx1, idx2, weights)
    f0, f1 = int(t_start * 30), int(t_end * 30)
    t_cam = np.arange(f0, f1) / 30.0

    # Load CSV stimulus times inside this window
    pvt_df = data_loader.load_pvt(subj, sess)
    csv_stims = pvt_df["stimulus_time_s"].to_numpy()
    csv_stims = csv_stims[(csv_stims >= t_start) & (csv_stims <= t_end)]

    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)

    axes[0].plot(t_psg, eeg_fz, color="#2ca02c", linewidth=0.7)
    axes[0].set_ylabel("EEG Fz (µV)")
    axes[0].set_title(f"Synchronized Multimodal Signals — Session {subj}-{sess} ({int(t_start)}-{int(t_end)} s)", fontweight="bold")

    axes[1].plot(t_psg, eog_v, color="#ff7f0e", linewidth=0.9)
    axes[1].set_ylabel("EOG-V (µV)")

    axes[2].plot(t_cam, eye_open_30hz[f0:f1], color="#1f77b4", linewidth=1.3)
    axes[2].set_ylabel("3D Eye Opening\nd[n] (mm)")

    axes[3].plot(t_psg, pvt_ch, color="#9467bd", linewidth=1.1, label="EDF PVT Channel (512 Hz)")
    for k, st in enumerate(csv_stims):
        lbl = "CSV Stimulus Time (pvt-rt)" if k == 0 else None
        axes[3].axvline(st, color="crimson", linestyle="--", linewidth=1.4, label=lbl)
    axes[3].set_ylabel("PVT Channel (mV)")
    axes[3].set_xlabel("Elapsed Time in Session (seconds)")
    axes[3].legend(loc="upper right", fontsize=9)

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_edge_cases_sanity(summary_df, save_path):
    """Figure 4: Edge cases caught in Stage 1 (15 fps interpolation, 8-2 inversion, sync error)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # --- Panel 1: 15 fps darkness bug vs 30 Hz interpolated signal (session 1-2) ---
    frame_times = data_loader.load_timestamps(1, 2)
    eye_raw = compute_eye_opening_3d(data_loader.load_landmarks(1, 2, dim=3))
    idx1, idx2, weights = data_loader.load_interp_indices(1, 2)
    eye_30hz = data_loader.interpolate_to_30hz(eye_raw, idx1, idx2, weights)
    t_30hz = np.arange(len(eye_30hz)) / 30.0

    t0, t1 = 100.0, 103.0
    m_raw = (frame_times >= t0) & (frame_times <= t1)
    m_30 = (t_30hz >= t0) & (t_30hz <= t1)

    axes[0].plot(t_30hz[m_30], eye_30hz[m_30], "-x", color="#1f77b4", markersize=4, linewidth=1.2, label="Interpolated 30 Hz")
    axes[0].scatter(frame_times[m_raw], eye_raw[m_raw], color="crimson", s=28, zorder=5, label="Recorded 15 fps frames")
    axes[0].set_title("15 fps Bug -> 30 Hz Interpolation\n(Session 1-2, 3 s zoom)", fontweight="bold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("3D Eye Opening d[n] (mm)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # --- Panel 2: Session 8-2 EDF PVT anomaly vs normal 1-1 (aligned to 1st stimulus = 0 s) ---
    for subj, sess, color, label in [(1, 1, "#1f77b4", "Normal (1-1)"), (8, 2, "crimson", "Inverted + Idle Noise (8-2)")]:
        raw = data_loader.load_psg(subj, sess, preload=False)
        sfreq = raw.info["sfreq"]
        first_stim_s = data_loader.load_pvt(subj, sess)["stimulus_time_s"].iloc[0]
        i0 = int((first_stim_s - 0.5) * sfreq)
        i1 = int((first_stim_s + 2.0) * sfreq)
        sig = raw.get_data(picks=["PVT"])[0, i0:i1] * 1e3
        t_rel = np.arange(len(sig)) / sfreq - 0.5
        axes[1].plot(t_rel, sig, color=color, alpha=0.85, linewidth=1.2, label=label)

    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.3, label="CSV Stimulus Onset (t = 0)")
    axes[1].set_title("EDF PVT Edge Case (1st Stimulus Zoom)\n(Normal 1-1 vs Inverted/Noisy 8-2)", fontweight="bold")
    axes[1].set_xlabel("Time Relative to Stimulus (s)")
    axes[1].set_ylabel("PVT Channel (mV)")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    # --- Panel 3: Synchronization error across all 36 sessions ---
    ordered = summary_df.sort_values("sync_error_ms")
    bar_colors = ["crimson" if inv else "#2ca02c" for inv in ordered["pvt_inverted"]]
    axes[2].barh(np.arange(len(ordered)), ordered["sync_error_ms"], color=bar_colors, alpha=0.85)
    axes[2].axvline(ordered["sync_error_ms"].median(), color="black", linestyle="--",
                    label=f"Median = {ordered['sync_error_ms'].median():.2f} ms")
    axes[2].set_yticks([0, len(ordered) // 2, len(ordered) - 1])
    axes[2].set_yticklabels([ordered["session_id"].iloc[0], ordered["session_id"].iloc[len(ordered) // 2], ordered["session_id"].iloc[-1]])
    axes[2].set_xlabel("Median Sync Error (ms)")
    axes[2].set_ylabel("36 Sessions (sorted)")
    axes[2].set_title("EDF <-> CSV Sync Accuracy\n(All 36 Sessions < 12.5 ms)", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_all_plots():
    """Generate and save all 4 Stage 1 EDA visualizations."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = config.OUTPUTS_DIR / "stage1_eda" / "session_summary.csv"
    if not summary_path.exists():
        eda_sanity.run_eda()
    summary_df = pd.read_csv(summary_path)

    plot_sleep_deprivation_trend(summary_df, PLOTS_DIR / "fig1_sleep_deprivation_trend.png")
    plot_target_and_filtering(PLOTS_DIR / "fig2_pvt_target_and_filtering.png")
    plot_synchronized_modalities(PLOTS_DIR / "fig3_synchronized_modalities.png")
    plot_edge_cases_sanity(summary_df, PLOTS_DIR / "fig4_edge_cases_sanity.png")

    print(f"Saved 4 figures to: {PLOTS_DIR}")


if __name__ == "__main__":
    run_all_plots()
