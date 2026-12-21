"""Stage 2 (Part 3): Visual diagnostics for the ocular baseline reproduction.

Generates 3 figures in outputs/stage2_baseline/plots/:
1. Adaptive baseline b[n], normalized s[n], and detected blinks/microsleeps (Alert vs Sleepy)
2. Regression scatter plot (reproducing Massoz et al., 2016, Fig. 5) + RMSE/PCC comparison
3. Classification confusion matrix, model comparison, and per-subject LOSO breakdown

Run from the repository root:
    python -m tal_drozy_analysis.baseline_plots
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import baseline_models, config, data_loader, ocular_features

PLOTS_DIR = config.OUTPUTS_DIR / "stage2_baseline" / "plots"


def plot_baseline_and_blinks(save_path, alert_session=(1, 1), sleepy_session=(7, 3)):
    """Figure 1: Compare d[n], b[n], s[n], and detected blinks on alert vs sleepy sessions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5))
    cases = [
        (alert_session, "Alert Session", 100.0, 130.0),
        (sleepy_session, "Sleepy Session", 200.0, 230.0),
    ]

    for row_idx, ((subj, sess), tag, t0, t1) in enumerate(cases):
        lm3 = data_loader.load_landmarks(subj, sess, dim=3)
        d_raw = ocular_features.compute_eye_opening(lm3)
        idx1, idx2, weights = data_loader.load_interp_indices(subj, sess)
        d = data_loader.interpolate_to_30hz(d_raw, idx1, idx2, weights)
        b, s = ocular_features.compute_adaptive_baseline(d)
        blinks_df = ocular_features.detect_blinks(s, fps=30.0)

        f0, f1 = int(t0 * 30), int(t1 * 30)
        t = np.arange(f0, f1) / 30.0

        # Left column: raw eye opening d[n] and adaptive baseline b[n]
        ax_left = axes[row_idx, 0]
        ax_left.plot(t, d[f0:f1], color="#1f77b4", linewidth=1.2, label="Eye Opening d[n]")
        ax_left.plot(t, b[f0:f1], color="darkorange", linewidth=2.0, label="Adaptive Baseline b[n]")
        ax_left.set_title(f"{tag} ({subj}-{sess}): Eye Opening vs Baseline", fontweight="bold")
        ax_left.set_ylabel("Opening (mm)")
        ax_left.set_xlabel("Time (s)")
        ax_left.legend(loc="lower right", fontsize=8)
        ax_left.grid(alpha=0.3)

        # Right column: normalized s[n] with shaded normal blinks and microsleeps (>= 0.5 s)
        ax_right = axes[row_idx, 1]
        ax_right.plot(t, s[f0:f1], color="black", linewidth=1.1, label="Normalized s[n] = d[n]/b[n]")
        ax_right.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)

        win_blinks = blinks_df[(blinks_df["end_s"] >= t0) & (blinks_df["start_s"] <= t1)]
        added_normal = False
        added_micro = False
        for _, blk in win_blinks.iterrows():
            is_micro = blk["blink_dur"] >= config.MICROSLEEP_MIN_S
            color = "crimson" if is_micro else "#1f77b4"
            lbl = None
            if is_micro and not added_micro:
                lbl = "Microsleep (>= 500 ms)"
                added_micro = True
            elif not is_micro and not added_normal:
                lbl = "Normal Blink (< 500 ms)"
                added_normal = True
            ax_right.axvspan(max(blk["start_s"], t0), min(blk["end_s"], t1), color=color, alpha=0.28, label=lbl)

        n_micro_total = int(np.sum(blinks_df["blink_dur"] >= config.MICROSLEEP_MIN_S))
        ax_right.set_title(
            f"{tag} ({subj}-{sess}): Normalized s[n] & Blinks\n"
            f"(Full 10 min: {len(blinks_df)} blinks, {n_micro_total} microsleeps)",
            fontweight="bold",
        )
        ax_right.set_ylabel("Normalized Opening s[n]")
        ax_right.set_xlabel("Time (s)")
        ax_right.set_ylim(0.0, 1.25)
        ax_right.legend(loc="lower right", fontsize=8)
        ax_right.grid(alpha=0.3)

    fig.suptitle("Stage 2 Sanity Check: Adaptive Baseline & Blink Segmentation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_regression_results(preds_df, reg_df, save_path):
    """Figure 2: True vs Predicted RT scatter plot (Massoz et al., Fig. 5) + RMSE comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})

    y_true_s = preds_df["post_1min_mean_rt_ms"].to_numpy() / 1000.0
    best_reg_name = "SVR RBF (Reg: C=100, eps=30, g=0.1)"
    y_pred_s = preds_df[f"pred_reg_{best_reg_name}"].to_numpy() / 1000.0

    rbf_row = reg_df[reg_df["model"] == best_reg_name].iloc[0]

    ax1.scatter(y_true_s, y_pred_s, s=10, alpha=0.45, color="#1f77b4", edgecolors="none")
    ax1.plot([0.2, 1.0], [0.2, 1.0], color="crimson", linewidth=2.0, label="Perfect Regressor (y = x)")
    ax1.set_xlim(0.2, min(2.0, y_true_s.max() + 0.05))
    ax1.set_ylim(0.2, max(0.95, y_pred_s.max() + 0.05))
    ax1.set_xlabel("True Post-1-Min Mean RT (s)")
    ax1.set_ylabel("Predicted RT (s)")
    ax1.set_title(
        f"RBF epsilon-SVR (LOSO CV)\nRMSE = {rbf_row['rmse_ms']:.1f} ms | PCC = {rbf_row['pcc']:.3f}",
        fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    # Bar chart comparing RMSE across models and paper benchmark
    colors = ["#b0b0b0", "#4c78a8", "#6baed6", "#1f77b4", "#e45756", "#b22222"]
    bars = ax2.barh(reg_df["model"], reg_df["rmse_ms"], color=colors[: len(reg_df)], edgecolor="black", linewidth=0.6)
    ax2.invert_yaxis()
    for bar, rmse, pcc in zip(bars, reg_df["rmse_ms"], reg_df["pcc"]):
        ax2.text(rmse + 2.5, bar.get_y() + bar.get_height() / 2, f"{rmse:.1f} ms (r={pcc:.2f})", va="center", fontsize=8.5)
    ax2.set_xlim(0, reg_df["rmse_ms"].max() * 1.38)
    ax2.set_xlabel("RMSE (ms) — Lower is Better")
    ax2.set_title("Regression Benchmark vs Paper Ref", fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_classification_results(preds_df, cls_df, save_path):
    """Figure 3: RBF-SVM confusion matrix, model comparison, and per-subject LOSO accuracy."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    y_true = preds_df["label"].to_numpy()
    best_cls_col = "pred_cls_SVM RBF (Reg: C=1, g=scale)"
    y_pred = preds_df[best_cls_col].to_numpy()

    # --- Panel 1: Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = axes[0].imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for r in range(2):
        for c in range(2):
            txt_color = "white" if cm_pct[r, c] > 55 else "black"
            axes[0].text(c, r, f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)", ha="center", va="center", color=txt_color, fontweight="bold")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred: Alert\n(<500 ms)", "Pred: Drowsy\n(>=500 ms)"])
    axes[0].set_yticklabels(["True: Alert", "True: Drowsy"])
    axes[0].set_title("RBF-SVM (Reg) Confusion Matrix\n(LOSO CV, N=3,064)", fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Row %")

    # --- Panel 2: Accuracy, Sensitivity, Specificity comparison ---
    x = np.arange(len(cls_df))
    w = 0.25
    axes[1].bar(x - w, cls_df["accuracy_pct"], width=w, label="Accuracy", color="#1f77b4")
    axes[1].bar(x, cls_df["sensitivity_pct"], width=w, label="Sensitivity (TPR)", color="crimson")
    axes[1].bar(x + w, cls_df["specificity_pct"], width=w, label="Specificity (TNR)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        ["Dummy", "SVM\nLinear", "SVM RBF\n(Paper)", "SVM RBF\n(Reg)", "Paper\nLinear", "Paper\nRBF"],
        fontsize=7.5,
    )
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Classification Benchmark vs Paper", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="y", alpha=0.3)

    # --- Panel 3: Per-subject LOSO accuracy ---
    subj_ids = sorted(preds_df["subject"].unique())
    subj_accs = []
    subj_has_pos = []
    for s_id in subj_ids:
        sub_df = preds_df[preds_df["subject"] == s_id]
        subj_accs.append(np.mean(sub_df["label"] == sub_df[best_cls_col]) * 100.0)
        subj_has_pos.append(sub_df["label"].sum() > 0)

    bar_colors = ["#1f77b4" if has_pos else "#8da0cb" for has_pos in subj_has_pos]
    axes[2].bar(subj_ids, subj_accs, color=bar_colors, edgecolor="black", linewidth=0.5)
    axes[2].axhline(np.mean(subj_accs), color="crimson", linestyle="--", label=f"Mean = {np.mean(subj_accs):.1f}%")
    axes[2].set_xticks(subj_ids)
    axes[2].set_ylim(0, 108)
    axes[2].set_xlabel("Held-Out Subject ID")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_title("RBF-SVM Per-Subject LOSO Accuracy\n(Dark = has drowsy examples)", fontweight="bold")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_all_plots():
    """Generate and save all 3 Stage 2 diagnostic figures."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_path = baseline_models.OUTPUT_DIR / "loso_predictions.csv"
    cls_path = baseline_models.OUTPUT_DIR / "classification_metrics.csv"
    reg_path = baseline_models.OUTPUT_DIR / "regression_metrics.csv"

    if not preds_path.exists():
        cls_df, reg_df, preds_df = baseline_models.run_baseline_experiments()
    else:
        cls_df = pd.read_csv(cls_path)
        reg_df = pd.read_csv(reg_path)
        preds_df = pd.read_csv(preds_path)

    plot_baseline_and_blinks(PLOTS_DIR / "fig1_baseline_and_blinks.png")
    plot_regression_results(preds_df, reg_df, PLOTS_DIR / "fig2_regression_scatter.png")
    plot_classification_results(preds_df, cls_df, PLOTS_DIR / "fig3_classification_evaluation.png")
    print(f"Saved 3 Stage 2 figures to: {PLOTS_DIR}")


if __name__ == "__main__":
    run_all_plots()
