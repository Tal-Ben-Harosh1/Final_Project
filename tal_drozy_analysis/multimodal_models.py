"""Stage 4: Multi-class fatigue classification, modality ablation, and multimodal fusion.

Compares 4 modality setups on the exact same 3,064 DROZY stimuli in leak-free LOSO CV:
1. Eyelids only (105 features — Stage 2 baseline)
2. EEG only (74 features — Stage 3 brain bands, ratios & SMR attention)
3. EOG only (16 features — Stage 3 blinks & Slow Eye Movements)
4. Multimodal Fusion (195 features — Early Fusion & Late Fusion)

Also benchmarks the single-metric EEG R-ratio rule from Li et al. (2019, PMC6636224)
and includes the standardized team-interface output formatter (fatigue + SMR attention).

Run from the repository root:
    python -m tal_drozy_analysis.multimodal_models
"""

import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from . import config, eeg_eog_features, ocular_features

OUTPUT_DIR = config.OUTPUTS_DIR / "stage4_multimodal"

FATIGUE_3CLASS_NAMES = ["alert", "mild_fatigue", "severe_fatigue"]
FATIGUE_LI_5CLASS_NAMES = ["awake", "low_fatigue", "medium_fatigue", "high_fatigue", "sleep"]


def assign_3class_fatigue(post_mean_rt_ms):
    """Map post-1-min mean RT (ms) into 3 objective fatigue levels.

    0 = Alert (< 400 ms)
    1 = Mild fatigue (400 <= RT < 500 ms)
    2 = Severe fatigue (>= 500 ms, matches Massoz et al. lapse threshold)
    """
    rt = np.asarray(post_mean_rt_ms, dtype=float)
    return np.where(rt >= 500.0, 2, np.where(rt >= 400.0, 1, 0))


def load_combined_dataset():
    """Merge Stage 2 ocular features (105) and Stage 3 EEG+EOG features (90).

    Returns ``(combined_df, feature_groups)`` with 195 aligned features on 3,064 stimuli.
    """
    oc_df = ocular_features.load_ocular_dataset(rebuild=False)
    psg_df = eeg_eog_features.load_eeg_eog_dataset(rebuild=False)

    # Sanity check: exact row-for-row alignment between Stage 2 and Stage 3 tables
    assert np.array_equal(oc_df["subject"].to_numpy(), psg_df["subject"].to_numpy())
    assert np.array_equal(oc_df["session"].to_numpy(), psg_df["session"].to_numpy())
    assert np.allclose(oc_df["stimulus_time_s"].to_numpy(), psg_df["stimulus_time_s"].to_numpy())

    eye_cols = ocular_features.get_feature_names()
    eeg_cols = eeg_eog_features.get_eeg_feature_names()
    eog_cols = eeg_eog_features.get_eog_feature_names()

    combined = pd.concat([oc_df, psg_df[eeg_cols + eog_cols]], axis=1).copy()
    combined["fatigue_level"] = assign_3class_fatigue(combined["post_1min_mean_rt_ms"].to_numpy())

    # Mean R = (Theta + Alpha) / Beta across all 5 EEG channels (60 s window)
    r_cols = [f"w60s_eeg_{ch}_ratio_theta_alpha_beta" for ch in config.EEG_CHANNELS]
    combined["eeg_R_mean"] = combined[r_cols].mean(axis=1)

    feature_groups = {
        "Eyelids (105)": eye_cols,
        "EEG (74)": eeg_cols,
        "EOG (16)": eog_cols,
        "Early Fusion (195)": eye_cols + eeg_cols + eog_cols,
    }
    return combined, feature_groups


def run_loso_proba(X, y, subjects, model, n_classes):
    """Run leak-free 14-subject LOSO CV and return out-of-fold class probabilities."""
    logo = LeaveOneGroupOut()
    probs = np.zeros((len(y), n_classes), dtype=float)

    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        pipeline = make_pipeline(MinMaxScaler(), clone(model))
        pipeline.fit(X[train_idx], y[train_idx])
        fold_probs = pipeline.predict_proba(X[test_idx])

        # Align returned probability columns with class indices 0..n_classes-1
        for col_pos, cls_label in enumerate(pipeline.classes_):
            probs[test_idx, int(cls_label)] = fold_probs[:, col_pos]

    return probs


def run_late_fusion(probs_list):
    """Average predicted probability matrices across modalities (Late Fusion)."""
    avg_probs = np.mean(probs_list, axis=0)
    preds = np.argmax(avg_probs, axis=1)
    return avg_probs, preds


def evaluate_predictions(y_true, y_pred, n_classes):
    """Compute Accuracy, Balanced Accuracy, Macro-F1, and per-class Recall (%)."""
    recalls = recall_score(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    ) * 100.0

    metrics = {
        "accuracy_pct": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "balanced_acc_pct": round(balanced_accuracy_score(y_true, y_pred) * 100.0, 2),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }

    if n_classes == 2:
        metrics["specificity_pct"] = round(float(recalls[0]), 2)
        metrics["sensitivity_pct"] = round(float(recalls[1]), 2)
    else:
        metrics["recall_alert_pct"] = round(float(recalls[0]), 2)
        metrics["recall_mild_pct"] = round(float(recalls[1]), 2)
        metrics["recall_severe_pct"] = round(float(recalls[2]), 2)

    return metrics


def evaluate_li_et_al_r_baselines(df, y_true, n_classes):
    """Benchmark Li et al. (2019, PMC6636224) EEG R thresholds (raw & personal baseline).

    Li et al. cutoffs: <1.15 awake, 1.15-1.25 low, 1.25-1.35 medium, 1.35-1.45 high, >=1.45 sleep.
    Mapped to:
    - Binary (severe): R >= 1.45
    - 3-class: <1.15 Alert (0), 1.15-1.45 Mild (1), >=1.45 Severe (2)
    """
    r_raw = df["eeg_R_mean"].to_numpy()

    # Personal baseline R = median of each subject's earliest (most alert) session
    first_ses = df.groupby("subject")["session"].transform("min")
    subj_base = (
        df[df["session"] == first_ses]
        .groupby("subject")["eeg_R_mean"]
        .median()
    )
    r_personal = r_raw / df["subject"].map(subj_base).to_numpy()

    rows = []
    for label_name, r_vals in [
        ("Li et al. R-only (Raw >=1.45)", r_raw),
        ("Li et al. R-only (Personal >=1.45)", r_personal),
    ]:
        if n_classes == 2:
            y_pred = (r_vals >= 1.45).astype(int)
        else:
            y_pred = np.where(r_vals >= 1.45, 2, np.where(r_vals >= 1.15, 1, 0))
        res = evaluate_predictions(y_true, y_pred, n_classes)
        res["classifier"] = "Rule-based"
        res["modality"] = label_name
        rows.append(res)

    return rows, r_personal


def compute_feature_importance(df, all_feature_cols, target_col="fatigue_level"):
    """Compute Random Forest feature importances across all 195 features with modality tags."""
    X = df[all_feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=int)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X, y)

    def _tag_modality(col_name):
        if "_eeg_" in col_name:
            return "EEG"
        if "_eog_" in col_name:
            return "EOG"
        return "Eyelids"

    imp_df = pd.DataFrame({
        "feature": all_feature_cols,
        "modality": [_tag_modality(c) for c in all_feature_cols],
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return imp_df


def map_fatigue_score_to_li_5class(fatigue_score):
    """Map continuous multimodal fatigue score [0, 1] onto Li et al. (2019) 5 fatigue levels."""
    if fatigue_score < 0.20:
        return "awake"
    if fatigue_score < 0.40:
        return "low_fatigue"
    if fatigue_score < 0.60:
        return "medium_fatigue"
    if fatigue_score < 0.80:
        return "high_fatigue"
    return "sleep"


def map_smr_ratio_to_attention_level(smr_personal_ratio):
    """Map personalized SMR ratio (current / alert baseline) to Li et al. 4 attention tiers."""
    if smr_personal_ratio < 0.65:
        return "inattention"
    if smr_personal_ratio < 0.85:
        return "low_attention"
    if smr_personal_ratio < 1.05:
        return "medium_attention"
    return "high_attention"


def format_team_interface_output(
    time_window,
    probs_3class,
    modality_severe_probs,
    microsleeps_60s,
    eeg_r_raw,
    eeg_r_personal,
    smr_rel_power,
    smr_amp_uV,
    smr_personal_ratio,
):
    """Build standardized output dictionary for the team decision & music-tempo modules."""
    probs = np.asarray(probs_3class, dtype=float)
    pred_idx = int(np.argmax(probs))
    # Continuous score in [0, 1]: 0.0*P(alert) + 0.5*P(mild) + 1.0*P(severe)
    fatigue_score = round(float(0.5 * probs[1] + 1.0 * probs[2]), 3)

    return {
        "time_window": (round(float(time_window[0]), 1), round(float(time_window[1]), 1)),
        "fatigue_level_3class": FATIGUE_3CLASS_NAMES[pred_idx],
        "fatigue_level_li_5class": map_fatigue_score_to_li_5class(fatigue_score),
        "fatigue_score": fatigue_score,
        "confidence_score": round(float(np.max(probs)), 3),
        "attention_level": map_smr_ratio_to_attention_level(smr_personal_ratio),
        "details": {
            "eyelids_prob_severe": round(float(modality_severe_probs["Eyelids"]), 3),
            "eeg_prob_severe": round(float(modality_severe_probs["EEG"]), 3),
            "eog_prob_severe": round(float(modality_severe_probs["EOG"]), 3),
            "microsleeps_60s": int(microsleeps_60s),
            "eeg_R_raw": round(float(eeg_r_raw), 3),
            "eeg_R_personal": round(float(eeg_r_personal), 3),
            "eeg_smr_rel_pct": round(float(smr_rel_power * 100.0), 2),
            "eeg_smr_amp_uV": round(float(smr_amp_uV), 2),
            "eeg_smr_personal_ratio": round(float(smr_personal_ratio), 3),
        },
    }


def _run_ablation_suite(df, feature_groups, target_col, n_classes):
    """Run Dummy, Li et al. R rules, SVM, and Random Forest across all 5 modality setups."""
    y = df[target_col].to_numpy(dtype=int)
    subjects = df["subject"].to_numpy(dtype=int)
    all_cols = feature_groups["Early Fusion (195)"]

    results = []
    saved_probs = {}

    # 1. Trivial Dummy baseline
    dummy_probs = run_loso_proba(
        df[all_cols].to_numpy(), y, subjects, DummyClassifier(strategy="most_frequent"), n_classes
    )
    dummy_res = evaluate_predictions(y, np.argmax(dummy_probs, axis=1), n_classes)
    dummy_res["classifier"] = "Dummy"
    dummy_res["modality"] = "Majority Class"
    results.append(dummy_res)

    # 2. Single-metric EEG R baselines (Li et al., 2019)
    li_rows, r_personal = evaluate_li_et_al_r_baselines(df, y, n_classes)
    results.extend(li_rows)

    # 3. ML models: Regularized RBF-SVM & Random Forest across all 5 modality setups
    models = {
        "SVM-RBF": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=42),
            cv=3,
            ensemble=False,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    for clf_name, clf in models.items():
        single_probs = {}
        for mod_name, cols in feature_groups.items():
            probs = run_loso_proba(df[cols].to_numpy(dtype=float), y, subjects, clf, n_classes)
            preds = np.argmax(probs, axis=1)
            res = evaluate_predictions(y, preds, n_classes)
            res["classifier"] = clf_name
            res["modality"] = mod_name
            results.append(res)
            saved_probs[(clf_name, mod_name)] = probs
            if mod_name in ("Eyelids (105)", "EEG (74)", "EOG (16)"):
                single_probs[mod_name] = probs

        # Late Fusion: equal-weight probability average across Eyelids + EEG + EOG
        late_probs, late_preds = run_late_fusion(list(single_probs.values()))
        late_res = evaluate_predictions(y, late_preds, n_classes)
        late_res["classifier"] = clf_name
        late_res["modality"] = "Late Fusion (Avg Proba)"
        results.append(late_res)
        saved_probs[(clf_name, "Late Fusion (Avg Proba)")] = late_probs

    res_df = pd.DataFrame(results)
    lead_cols = ["classifier", "modality"]
    other_cols = [c for c in res_df.columns if c not in lead_cols]
    return res_df[lead_cols + other_cols], saved_probs, r_personal


def run_stage4_experiments():
    """Execute full Stage 4 binary & 3-class ablation/fusion study and save outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_groups = load_combined_dataset()
    all_cols = feature_groups["Early Fusion (195)"]

    binary_df, bin_probs, r_personal = _run_ablation_suite(df, feature_groups, "label", n_classes=2)
    multi_df, multi_probs, _ = _run_ablation_suite(df, feature_groups, "fatigue_level", n_classes=3)
    imp_df = compute_feature_importance(df, all_cols, target_col="fatigue_level")

    # Save tables
    binary_df.to_csv(OUTPUT_DIR / "binary_ablation.csv", index=False)
    multi_df.to_csv(OUTPUT_DIR / "multiclass_ablation.csv", index=False)
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Save out-of-fold 3-class predictions for confusion matrices & interface demo
    preds_df = df[
        ["subject", "session", "stimulus_time_s", "post_1min_mean_rt_ms", "label", "fatigue_level", "kss"]
    ].copy()
    preds_df["eeg_R_raw"] = df["eeg_R_mean"]
    preds_df["eeg_R_personal"] = r_personal
    preds_df["w60s_n_microsleeps"] = df["w60s_n_microsleeps"]
    preds_df["w60s_eeg_smr_rel_power"] = df["w60s_eeg_smr_rel_power"]
    preds_df["w60s_eeg_smr_amp_uV"] = df["w60s_eeg_smr_amp_uV"]

    # Personalized SMR baseline ratio (current SMR relative power / subject's alert session median)
    first_ses = df.groupby("subject")["session"].transform("min")
    smr_base = df[df["session"] == first_ses].groupby("subject")["w60s_eeg_smr_rel_power"].median()
    preds_df["eeg_smr_personal_ratio"] = (
        df["w60s_eeg_smr_rel_power"] / df["subject"].map(smr_base)
    )

    for (clf_name, mod_name), probs in multi_probs.items():
        tag = f"{clf_name}_{mod_name}".replace(" ", "_").replace("(", "").replace(")", "")
        preds_df[f"pred3_{tag}"] = np.argmax(probs, axis=1)
        preds_df[f"prob3_sev_{tag}"] = probs[:, 2]

    preds_df.to_csv(OUTPUT_DIR / "stage4_predictions.csv", index=False)

    # Build 2 concrete team-interface examples (1 alert window from 4-1, 1 severe window from 4-3)
    best_multi_row = multi_df[multi_df["classifier"].isin(["SVM-RBF", "RandomForest"])].sort_values(
        "balanced_acc_pct", ascending=False
    ).iloc[0]
    best_clf = best_multi_row["classifier"]
    best_mod = best_multi_row["modality"]
    best_probs = multi_probs[(best_clf, best_mod)]

    sample_outputs = []
    for subj, sess, desc in [(4, 1, "Alert example (4-1)"), (4, 3, "Severe fatigue example (4-3)")]:
        sub_mask = (df["subject"] == subj) & (df["session"] == sess)
        row_idx = int(np.flatnonzero(sub_mask)[len(np.flatnonzero(sub_mask)) // 2])
        t_end = float(df.loc[row_idx, "stimulus_time_s"])
        out = format_team_interface_output(
            time_window=(t_end - 60.0, t_end),
            probs_3class=best_probs[row_idx],
            modality_severe_probs={
                "Eyelids": multi_probs[(best_clf, "Eyelids (105)")][row_idx, 2],
                "EEG": multi_probs[(best_clf, "EEG (74)")][row_idx, 2],
                "EOG": multi_probs[(best_clf, "EOG (16)")][row_idx, 2],
            },
            microsleeps_60s=df.loc[row_idx, "w60s_n_microsleeps"],
            eeg_r_raw=df.loc[row_idx, "eeg_R_mean"],
            eeg_r_personal=preds_df.loc[row_idx, "eeg_R_personal"],
            smr_rel_power=df.loc[row_idx, "w60s_eeg_smr_rel_power"],
            smr_amp_uV=df.loc[row_idx, "w60s_eeg_smr_amp_uV"],
            smr_personal_ratio=preds_df.loc[row_idx, "eeg_smr_personal_ratio"],
        )
        sample_outputs.append({"case": desc, "output": out})

    (OUTPUT_DIR / "sample_team_interface_outputs.json").write_text(
        json.dumps(sample_outputs, indent=2), encoding="utf-8"
    )

    print("=== Stage 4A: Binary Classification Ablation (RT >= 500 ms, LOSO CV) ===")
    print(binary_df.to_string(index=False))
    print("\n=== Stage 4B: 3-Class Fatigue Classification (Alert / Mild / Severe, LOSO CV) ===")
    print(multi_df.to_string(index=False))
    print("\n=== Top 10 Most Important Features (3-Class Random Forest) ===")
    print(imp_df.head(10).to_string(index=False))
    print("\n=== Modality Total Importance Share (%) ===")
    print((imp_df.groupby("modality")["importance"].sum() * 100.0).round(1))
    print(f"\n=== Sample Team Interface Outputs (using {best_clf} / {best_mod}) ===")
    print(json.dumps(sample_outputs, indent=2))

    return binary_df, multi_df, imp_df, preds_df


if __name__ == "__main__":
    run_stage4_experiments()
