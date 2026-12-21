"""Stage 4: Visualizations for multimodal ablation, confusion matrices, and feature importance.

Generates 3 figures in outputs/stage4_multimodal/plots/:
1. Binary & 3-class ablation comparison (Balanced Accuracy & Macro-F1 across all modalities)
2. 3x3 Confusion matrices: Eyelids-only Baseline vs Best Multimodal Fusion
3. Top 20 most important features colored by modality + total modality contribution (%)

Run from the repository root:
    python -m tal_drozy_analysis.multimodal_plots
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import config, multimodal_models

PLOTS_DIR = config.OUTPUTS_DIR / "stage4_multimodal" / "plots"


def plot_ablation_comparison(binary_df, multi_df, save_path):
    """Figure 1: Compare Balanced Accuracy and Macro-F1 across modalities (Binary vs 3-Class)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for ax, df, title in [
        (axes[0], binary_df, "Binary Classification (Drowsy >= 500 ms)"),
        (axes[1], multi_df, "3-Class Fatigue (Alert / Mild / Severe)"),
    ]:
        # Pick the best classifier per modality (plus Dummy & Li et al. R baselines)
        order = [
            "Majority Class",
            "Li et al. R-only (Raw >=1.45)",
            "Li et al. R-only (Personal >=1.45)",
            "Eyelids (105)",
            "EEG (74)",
            "EOG (16)",
            "Early Fusion (195)",
            "Late Fusion (Avg Proba)",
        ]
        short_labels = [
            "Dummy\n(Majority)",
            "Li et al. R\n(Raw)",
            "Li et al. R\n(Personal)",
            "Eyelids\nOnly",
            "EEG\nOnly",
            "EOG\nOnly",
            "Early\nFusion",
            "Late\nFusion",
        ]

        bal_accs = []
        macro_f1s = []
        best_clfs = []
        for mod in order:
            sub = df[df["modality"] == mod]
            best_row = sub.sort_values("balanced_acc_pct", ascending=False).iloc[0]
            bal_accs.append(best_row["balanced_acc_pct"])
            macro_f1s.append(best_row["macro_f1"] * 100.0)
            best_clfs.append(best_row["classifier"])

        x = np.arange(len(order))
        w = 0.36
        b1 = ax.bar(x - w / 2, bal_accs, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Balanced Accuracy (%)")
        b2 = ax.bar(x + w / 2, macro_f1s, width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="Macro-F1 (%)")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylim(0, 95)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 4 Ablation & Multimodal Fusion Comparison (14-Subject LOSO CV, N=3,064)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_multiclass_confusion_matrices(multi_df, preds_df, save_path):
    """Figure 2: Side-by-side 3x3 confusion matrices (Eyelids Baseline vs Best Fusion)."""
    y_true = preds_df["fatigue_level"].to_numpy()

    # Best Eyelids-only 3-class model vs Best Multimodal Fusion 3-class model
    eye_row = multi_df[multi_df["modality"] == "Eyelids (105)"].sort_values("balanced_acc_pct", ascending=False).iloc[0]
    fus_row = multi_df[multi_df["modality"].isin(["Early Fusion (195)", "Late Fusion (Avg Proba)"])].sort_values(
        "balanced_acc_pct", ascending=False
    ).iloc[0]

    def _pred_col(row):
        tag = f"{row['classifier']}_{row['modality']}".replace(" ", "_").replace("(", "").replace(")", "")
        return f"pred3_{tag}"

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    labels = ["Alert\n(<400 ms)", "Mild\n(400-500 ms)", "Severe\n(>=500 ms)"]

    for ax, row, prefix in [
        (axes[0], eye_row, "Baseline: Eyelids Only"),
        (axes[1], fus_row, "Best Multimodal Fusion"),
    ]:
        y_pred = preds_df[_pred_col(row)].to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(3):
            for c in range(3):
                txt_col = "white" if cm_pct[r, c] > 55 else "black"
                ax.text(c, r, f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)", ha="center", va="center", color=txt_col, fontweight="bold")

        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Fatigue Level")
        ax.set_ylabel("True Fatigue Level")
        ax.set_title(
            f"{prefix}\n({row['classifier']} — {row['modality']})\n"
            f"Bal Acc = {row['balanced_acc_pct']:.1f}% | Macro-F1 = {row['macro_f1']:.3f}",
            fontweight="bold",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")

    fig.suptitle("3-Class Fatigue Confusion Matrices (LOSO CV, N=3,064)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(imp_df, save_path, top_n=20):
    """Figure 3: Top 20 features colored by modality + overall modality importance share."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.8, 1]})
    mod_colors = {"Eyelids": "#1f77b4", "EEG": "#2ca02c", "EOG": "#ff7f0e"}

    top = imp_df.head(top_n).iloc[::-1]
    colors = [mod_colors[m] for m in top["modality"]]
    ax1.barh(top["feature"], top["importance"] * 100.0, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xlabel("Feature Importance (%)")
    ax1.set_title(f"Top {top_n} Features for 3-Class Fatigue (Random Forest)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    # Legend for modality colors
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=m) for m, c in mod_colors.items()]
    ax1.legend(handles=handles, title="Modality", loc="lower right", fontsize=9)

    # Right panel: total share by modality
    share = (imp_df.groupby("modality")["importance"].sum() * 100.0).reindex(["Eyelids", "EEG", "EOG"])
    bars = ax2.bar(share.index, share.values, color=[mod_colors[m] for m in share.index], edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, share.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax2.set_ylim(0, max(share.values) * 1.2)
    ax2.set_ylabel("Total Importance Share (%)")
    ax2.set_title("Total Contribution by Modality\n(All 195 Features)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_all_plots():
    """Generate and save all 3 Stage 4 figures."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = multimodal_models.OUTPUT_DIR

    if not (out / "multiclass_ablation.csv").exists():
        binary_df, multi_df, imp_df, preds_df = multimodal_models.run_stage4_experiments()
    else:
        binary_df = pd.read_csv(out / "binary_ablation.csv")
        multi_df = pd.read_csv(out / "multiclass_ablation.csv")
        imp_df = pd.read_csv(out / "feature_importance.csv")
        preds_df = pd.read_csv(out / "stage4_predictions.csv")

    plot_ablation_comparison(binary_df, multi_df, PLOTS_DIR / "fig1_ablation_comparison.png")
    plot_multiclass_confusion_matrices(multi_df, preds_df, PLOTS_DIR / "fig2_multiclass_confusion_matrices.png")
    plot_feature_importance(imp_df, PLOTS_DIR / "fig3_feature_importance.png")
    print(f"Saved 3 Stage 4 figures to: {PLOTS_DIR}")


if __name__ == "__main__":
    run_all_plots()
