"""Stage 3: Visual diagnostics and physiological sanity checks for EEG & EOG.

Generates 3 figures in outputs/stage3_eeg_eog/plots/:
1. Before vs After MNE EOGRegression cleaning on frontal EEG Fz
2. Mean Welch EEG PSD (0.5-30 Hz) comparing PVT 1 (Alert) vs PVT 3 (Sleep Deprived)
3. Physiological progression across PVT 1 -> 2 -> 3 (EEG Alpha/Theta/Ratio, EOG SEM & blinks)

Run from the repository root:
    python -m tal_drozy_analysis.eeg_eog_plots
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from . import config, data_loader, eeg_eog_features, ocular_features

PLOTS_DIR = config.OUTPUTS_DIR / "stage3_eeg_eog" / "plots"


def plot_eog_cleaning(save_path, subj=1, sess=1, t_start=60.0, t_end=80.0):
    """Figure 1: Compare frontal EEG Fz before and after MNE EOGRegression cleaning."""
    raw = data_loader.load_psg(subj, sess, preload=True)
    sfreq = float(raw.info["sfreq"])

    # Filtered EEG BEFORE EOG regression
    raw_before = raw.copy().pick(config.EEG_CHANNELS + config.EOG_CHANNELS)
    raw_before.filter(*config.EEG_FILTER_HZ, picks="eeg", verbose="ERROR")
    raw_before.notch_filter(config.POWERLINE_NOTCH_HZ, picks="eeg", verbose="ERROR")
    raw_before.filter(*config.EOG_BLINK_FILTER_HZ, picks=["EOG-V"], verbose="ERROR")

    # Cleaned EEG AFTER EOG regression
    psg_clean = eeg_eog_features.preprocess_psg(raw)

    i0, i1 = int(t_start * sfreq), int(t_end * sfreq)
    t = np.arange(i0, i1) / sfreq

    fz_before = raw_before.get_data(picks=["Fz"])[0] * 1e6
    eog_v = raw_before.get_data(picks=["EOG-V"])[0] * 1e6
    fz_after = psg_clean["eeg_uV"][0]  # Fz is channel index 0

    r_before = np.corrcoef(fz_before, eog_v)[0, 1]
    r_after = np.corrcoef(fz_after, eog_v)[0, 1]

    fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True)

    axes[0].plot(t, eog_v[i0:i1], color="#ff7f0e", linewidth=1.0)
    axes[0].set_ylabel("EOG-V (µV)")
    axes[0].set_title(
        f"MNE Blink Artifact Removal (EOGRegression) — Session {subj}-{sess} ({int(t_start)}-{int(t_end)} s)",
        fontweight="bold",
    )

    axes[1].plot(t, fz_before[i0:i1], color="crimson", linewidth=0.9,
                 label=f"Before EOGRegression | corr(Fz, EOG-V) = {r_before:+.2f}")
    axes[1].set_ylabel("EEG Fz Before (µV)")
    axes[1].legend(loc="upper right", fontsize=9)

    axes[2].plot(t, fz_after[i0:i1], color="#2ca02c", linewidth=0.9,
                 label=f"After EOGRegression  | corr(Fz, EOG-V) = {r_after:+.2f}")
    axes[2].set_ylabel("EEG Fz After (µV)")
    axes[2].set_xlabel("Elapsed Time in Session (seconds)")
    axes[2].legend(loc="upper right", fontsize=9)

    # Share identical y-limits on Fz before/after so amplitude reduction is directly visible
    y_lim = max(np.max(np.abs(fz_before[i0:i1])), np.max(np.abs(fz_after[i0:i1]))) * 1.1
    axes[1].set_ylim(-y_lim, y_lim)
    axes[2].set_ylim(-y_lim, y_lim)

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_psd_alert_vs_sleepy(save_path, regress_camsync=False):
    """Figure 2 / 2b: Group-average Welch PSD (Pz & Fz) for PVT 1 vs PVT 3."""
    available_sessions, _ = data_loader.get_available_sessions()
    psd_by_session = {1: [], 3: []}
    freqs_ref = None

    for subj, sess in available_sessions:
        if sess not in (1, 3):
            continue
        raw = data_loader.load_psg(subj, sess, preload=True)
        psg = eeg_eog_features.preprocess_psg(raw, regress_camsync=regress_camsync)
        sfreq = psg["sfreq"]
        freqs, psd = welch(psg["eeg_uV"], fs=sfreq, nperseg=int(4 * sfreq), axis=-1)
        freqs_ref = freqs
        # Normalize each channel's PSD by its 0.5-30 Hz total power (relative PSD)
        mask_tot = (freqs >= 0.5) & (freqs <= 30.0)
        tot = np.trapezoid(psd[:, mask_tot], freqs[mask_tot], axis=-1)[:, np.newaxis]
        psd_by_session[sess].append(psd / np.where(tot > 0, tot, 1e-12))

    psd_s1 = np.mean(psd_by_session[1], axis=0)
    psd_s3 = np.mean(psd_by_session[3], axis=0)
    se_s1 = np.std(psd_by_session[1], axis=0) / np.sqrt(len(psd_by_session[1]))
    se_s3 = np.std(psd_by_session[3], axis=0) / np.sqrt(len(psd_by_session[3]))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    band_colors = {
        "delta": ("#e0ecf4", "Delta\n0.5-4"),
        "theta": ("#fde0dd", "Theta\n4-8"),
        "alpha": ("#fff7bc", "Alpha\n8-12"),
        "beta": ("#e5f5e0", "Beta\n12-30"),
    }

    for ax, ch_name in zip(axes, ["Fz", "Pz"]):
        ch_idx = config.EEG_CHANNELS.index(ch_name)
        mask = (freqs_ref >= 0.5) & (freqs_ref <= 25.0)
        f = freqs_ref[mask]

        for b_name, (fl, fh) in config.EEG_BANDS_HZ.items():
            col, lbl = band_colors[b_name]
            ax.axvspan(fl, min(fh, 25.0), color=col, alpha=0.55)
            ax.text((fl + min(fh, 25.0)) / 2, 0.165, lbl, ha="center", va="top", fontsize=8, color="#333333")

        ax.plot(f, psd_s1[ch_idx, mask], color="#1f77b4", linewidth=2.0, label="PVT 1 (Alert, n=12)")
        ax.fill_between(f, psd_s1[ch_idx, mask] - se_s1[ch_idx, mask], psd_s1[ch_idx, mask] + se_s1[ch_idx, mask],
                        color="#1f77b4", alpha=0.2)
        ax.plot(f, psd_s3[ch_idx, mask], color="crimson", linewidth=2.0, label="PVT 3 (Sleep Deprived, n=12)")
        ax.fill_between(f, psd_s3[ch_idx, mask] - se_s3[ch_idx, mask], psd_s3[ch_idx, mask] + se_s3[ch_idx, mask],
                        color="crimson", alpha=0.2)

        if not regress_camsync:
            ax.annotate(
                "15 Hz Cam-Sync\ncrosstalk",
                xy=(15.0, psd_s1[ch_idx, np.argmin(np.abs(freqs_ref - 15.0))]),
                xytext=(16.5, 0.052),
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.1},
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_xlim(0.5, 25.0)
        ax.set_ylim(0.0, 0.175)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(f"EEG Channel {ch_name}: Mean Relative PSD ± SEM", fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Relative Power Spectral Density (1/Hz)")
    subtitle = (
        "After EOG + Cam-Sync Regression (15 Hz Crosstalk Reduced)"
        if regress_camsync
        else "After EOG Regression Only (15 Hz Cam-Sync Crosstalk Visible)"
    )
    fig.suptitle(f"EEG Spectral Shift Under 28-30h Sleep Deprivation — {subtitle}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_physiological_sanity(df, save_path):
    """Figure 3: Session-level progression of EEG/EOG markers and cross-modality blink check."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    sess_df = df.groupby(["subject", "session"]).mean(numeric_only=True).reset_index()
    sessions = [1, 2, 3]
    x_labels = ["PVT 1\n(Alert)", "PVT 2\n(Night)", "PVT 3\n(Sleep Deprived)"]

    panels = [
        (axes[0, 0], "w60s_eeg_Pz_rel_alpha", "Relative Alpha Power (Pz)", "EEG Parietal Alpha (8-12 Hz)"),
        (axes[0, 1], "w60s_eeg_Pz_ratio_theta_alpha_beta", "(Theta + Alpha) / Beta Ratio (Pz)", "EEG Fatigue Index (Pz)"),
        (axes[1, 0], "w60s_eog_sem_rel_power", "SEM Relative Power (0.1-0.6 Hz)", "EOG-H Slow Eye Movements (SEM)"),
    ]

    for ax, col, ylabel, title in panels:
        for _, grp in sess_df.groupby("subject"):
            grp = grp.sort_values("session")
            ax.plot(grp["session"], grp[col], "-o", color="gray", alpha=0.3, markersize=4)

        grouped = sess_df.groupby("session")[col]
        means = grouped.mean().reindex(sessions)
        sems = grouped.sem().reindex(sessions)
        ax.errorbar(sessions, means, yerr=sems, fmt="-o", color="#1f77b4",
                    linewidth=2.5, markersize=8, capsize=5, label="Group Mean ± SEM")
        ax.set_xticks(sessions)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    # Panel 4: Cross-modality validation (EOG-V blink duration vs Camera blink duration)
    ax4 = axes[1, 1]
    oc_df = ocular_features.load_ocular_dataset(rebuild=False)
    eog_dur = df.groupby(["subject", "session"])["w60s_eog_blink_dur_mean_s"].mean()
    cam_dur = oc_df.groupby(["subject", "session"])["w60s_blink_dur"].mean()
    aligned = pd.DataFrame({"eog_dur": eog_dur, "cam_dur": cam_dur}).dropna()
    r_val = np.corrcoef(aligned["cam_dur"], aligned["eog_dur"])[0, 1]

    ax4.scatter(aligned["cam_dur"], aligned["eog_dur"], color="#2ca02c", s=45, alpha=0.8, edgecolor="black", linewidth=0.5)
    m, b = np.polyfit(aligned["cam_dur"], aligned["eog_dur"], 1)
    xs = np.linspace(aligned["cam_dur"].min(), aligned["cam_dur"].max(), 50)
    ax4.plot(xs, m * xs + b, color="crimson", linestyle="--", linewidth=1.8, label=f"Linear fit (r = {r_val:.2f})")
    ax4.set_xlabel("Camera 3D Mean Blink Duration (s)")
    ax4.set_ylabel("EOG-V Mean Blink Duration (s)")
    ax4.set_title("Cross-Modality Sanity Check:\nCamera vs EOG-V Blink Duration (36 Sessions)", fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3)

    fig.suptitle("Stage 3 Physiological Sanity Checks (EEG & EOG Features)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_all_plots():
    """Generate and save all Stage 3 EEG & EOG diagnostic figures."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = eeg_eog_features.load_eeg_eog_dataset(rebuild=False)

    plot_eog_cleaning(PLOTS_DIR / "fig1_mne_eog_cleaning.png")
    plot_psd_alert_vs_sleepy(PLOTS_DIR / "fig2_eeg_psd_alert_vs_sleepy.png", regress_camsync=False)
    plot_psd_alert_vs_sleepy(PLOTS_DIR / "fig2b_eeg_psd_camsync_cleaned.png", regress_camsync=True)
    plot_physiological_sanity(df, PLOTS_DIR / "fig3_physiological_sanity_checks.png")
    print(f"Saved 4 Stage 3 figures to: {PLOTS_DIR}")


if __name__ == "__main__":
    run_all_plots()
