"""Leak-free LOSO ML models for Stages 2, 4, and 5 (Baseline, Multimodal, Product).

All cross-validation uses one shared Leave-One-Subject-Out (LOSO) pipeline that fits
``MinMaxScaler()`` strictly inside each training fold to guarantee zero data leakage:
1. Stage 2: Massoz et al. (2016) ocular SVM & epsilon-SVR benchmark reproduction.
2. Stage 4: Binary & 3-class modality ablation (Eyelids, EEG, EOG, Early/Late Fusion)
   + Li et al. (2019) R-ratio comparison & Random Forest feature importance.
3. Stage 5: Compact 7-feature camera-only detector training, LOSO validation, and
   export to ``models/camera_fatigue_model.joblib`` (reusing ``app_fatigue_algorithm``).

Run from the repository root:
    python -m tal_drozy_analysis.models
"""

import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC, SVR

from . import app_fatigue_algorithm as app_alg
from . import config, features

STAGE2_DIR = config.OUTPUTS_DIR / "stage2_baseline"
STAGE4_DIR = config.OUTPUTS_DIR / "stage4_multimodal"
STAGE5_DIR = config.OUTPUTS_DIR / "stage5_detector"

EYE_METRIC_UNITS = {
    "percent_closed": "fraction (s <= 0.4)",
    "mean_eye_opening_ratio": "ratio (0-1)",
    "mean_blink_dur_s": "s",
    "blink_dur_ratio": "x personal baseline",
    "mean_closure_dur_s": "s",
    "mean_closed_dur_s": "s",
    "n_microsleeps": "count / 60 s",
}


# ---------------------------------------------------------------------------
# 1. Shared leak-free LOSO CV & evaluation helpers
# ---------------------------------------------------------------------------

def run_loso_predict(X, y, subjects, model):
    """Run leak-free LOSO CV with in-fold MinMaxScaler and return predictions."""
    logo = LeaveOneGroupOut()
    preds = np.empty(len(y), dtype=float)
    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        pipe = make_pipeline(MinMaxScaler(), clone(model))
        pipe.fit(X[train_idx], y[train_idx])
        preds[test_idx] = pipe.predict(X[test_idx])
    return preds


def run_loso_proba(X, y, subjects, model, n_classes):
    """Run leak-free LOSO CV with in-fold MinMaxScaler and return class probabilities."""
    logo = LeaveOneGroupOut()
    probs = np.zeros((len(y), n_classes), dtype=float)
    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        pipe = make_pipeline(MinMaxScaler(), clone(model))
        pipe.fit(X[train_idx], y[train_idx])
        fold_probs = pipe.predict_proba(X[test_idx])
        for col_pos, cls_label in enumerate(pipe.classes_):
            probs[test_idx, int(cls_label)] = fold_probs[:, col_pos]
    return probs


def assign_3class_fatigue(post_mean_rt_ms):
    """Map post-1-min mean RT (ms) -> 0 Alert (<400), 1 Mild (400-500), 2 Severe (>=500)."""
    rt = np.asarray(post_mean_rt_ms, dtype=float)
    return np.where(rt >= 500.0, 2, np.where(rt >= 400.0, 1, 0))


def evaluate_predictions(y_true, y_pred, n_classes=2):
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


def evaluate_regression(y_true, y_pred):
    """Compute RMSE (ms), MAE (ms), and Pearson correlation coefficient (PCC)."""
    pcc = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 else 0.0
    return {
        "rmse_ms": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae_ms": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "pcc": round(pcc, 4),
    }


# ---------------------------------------------------------------------------
# 2. Stage 2 — Massoz et al. (2016) Baseline Reproduction (SVM & SVR)
# ---------------------------------------------------------------------------

def run_baseline_experiments():
    """Run Stage 2 binary classification & RT regression benchmarks in LOSO CV."""
    df = features.load_ocular_dataset(rebuild=False)
    feat_cols = features.get_ocular_feature_names()
    X = df[feat_cols].to_numpy(dtype=float)
    y_cls = df["label"].to_numpy(dtype=int)
    y_reg = df["post_1min_mean_rt_ms"].to_numpy(dtype=float)
    subjects = df["subject"].to_numpy(dtype=int)

    preds_df = df[["subject", "session", "stimulus_time_s", "post_1min_mean_rt_ms", "label"]].copy()

    classifiers = {
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),
        "SVM Linear (C=0.34)": SVC(kernel="linear", C=0.34, class_weight="balanced"),
        "SVM RBF (Paper: C=1500, g=0.15)": SVC(kernel="rbf", C=1500.0, gamma=0.15, class_weight="balanced"),
        "SVM RBF (Reg: C=1, g=scale)": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
    }
    cls_rows = []
    for name, clf in classifiers.items():
        y_pred = run_loso_predict(X, y_cls, subjects, clf).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_cls, y_pred, labels=[0, 1]).ravel()
        cls_rows.append({
            "model": name,
            "accuracy_pct": round(accuracy_score(y_cls, y_pred) * 100.0, 2),
            "sensitivity_pct": round((tp / (tp + fn) if (tp + fn) else 0.0) * 100.0, 2),
            "specificity_pct": round((tn / (tn + fp) if (tn + fp) else 0.0) * 100.0, 2),
            "balanced_acc_pct": round(balanced_accuracy_score(y_cls, y_pred) * 100.0, 2),
            "f1_positive": round(f1_score(y_cls, y_pred, zero_division=0), 4),
        })
        preds_df[f"pred_cls_{name}"] = y_pred

    cls_rows.extend([
        {"model": "Paper Ref: SVM Linear", "accuracy_pct": 78.46, "sensitivity_pct": 79.02,
         "specificity_pct": 78.36, "balanced_acc_pct": 78.69, "f1_positive": np.nan},
        {"model": "Paper Ref: SVM RBF", "accuracy_pct": 84.99, "sensitivity_pct": 77.68,
         "specificity_pct": 86.24, "balanced_acc_pct": 81.96, "f1_positive": np.nan},
    ])
    cls_df = pd.DataFrame(cls_rows)

    regressors = {
        "Dummy (Train Mean)": DummyRegressor(strategy="mean"),
        "SVR Linear (C=4, eps=90)": SVR(kernel="linear", C=4.0, epsilon=90.0),
        "SVR RBF (Paper: C=50, eps=45, g=0.4)": SVR(kernel="rbf", C=50.0, epsilon=45.0, gamma=0.4),
        "SVR RBF (Reg: C=100, eps=30, g=0.1)": SVR(kernel="rbf", C=100.0, epsilon=30.0, gamma=0.1),
    }
    reg_rows = []
    for name, reg in regressors.items():
        y_pred = run_loso_predict(X, y_reg, subjects, reg)
        reg_rows.append({"model": name, **evaluate_regression(y_reg, y_pred)})
        preds_df[f"pred_reg_{name}"] = y_pred

    reg_rows.extend([
        {"model": "Paper Ref: SVR Linear", "rmse_ms": 113.30, "mae_ms": np.nan, "pcc": 0.6021},
        {"model": "Paper Ref: SVR RBF", "rmse_ms": 105.84, "mae_ms": np.nan, "pcc": 0.6681},
    ])
    reg_df = pd.DataFrame(reg_rows)

    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    cls_df.to_csv(STAGE2_DIR / "classification_metrics.csv", index=False)
    reg_df.to_csv(STAGE2_DIR / "regression_metrics.csv", index=False)
    preds_df.to_csv(STAGE2_DIR / "loso_predictions.csv", index=False)
    return cls_df, reg_df, preds_df


# ---------------------------------------------------------------------------
# 3. Stage 4 — Multi-Class Fatigue, Modality Ablation & Multimodal Fusion
# ---------------------------------------------------------------------------

def load_combined_dataset():
    """Merge Stage 2 ocular (105) and Stage 3 EEG+EOG (90) tables -> 3,064 x 195 features."""
    oc_df = features.load_ocular_dataset(rebuild=False)
    psg_df = features.load_eeg_eog_dataset(rebuild=False)

    assert np.array_equal(oc_df["subject"].to_numpy(), psg_df["subject"].to_numpy())
    assert np.array_equal(oc_df["session"].to_numpy(), psg_df["session"].to_numpy())
    assert np.allclose(oc_df["stimulus_time_s"].to_numpy(), psg_df["stimulus_time_s"].to_numpy())

    eye_cols = features.get_ocular_feature_names()
    eeg_cols = features.get_eeg_feature_names()
    eog_cols = features.get_eog_feature_names()

    combined = pd.concat([oc_df, psg_df[eeg_cols + eog_cols]], axis=1).copy()
    combined["fatigue_level"] = assign_3class_fatigue(combined["post_1min_mean_rt_ms"].to_numpy())
    r_cols = [f"w60s_eeg_{ch}_ratio_theta_alpha_beta" for ch in config.EEG_CHANNELS]
    combined["eeg_R_mean"] = combined[r_cols].mean(axis=1)

    feature_groups = {
        "Eyelids (105)": eye_cols,
        "EEG (74)": eeg_cols,
        "EOG (16)": eog_cols,
        "Early Fusion (195)": eye_cols + eeg_cols + eog_cols,
    }
    return combined, feature_groups


def run_late_fusion(probs_list):
    """Average out-of-fold probability matrices across modalities (Late Fusion)."""
    avg_probs = np.mean(probs_list, axis=0)
    return avg_probs, np.argmax(avg_probs, axis=1)


def evaluate_li_et_al_r_baselines(df, y_true, n_classes):
    """Benchmark Li et al. (2019) single-metric EEG R thresholds (raw & personal baseline)."""
    r_raw = df["eeg_R_mean"].to_numpy()
    first_ses = df.groupby("subject")["session"].transform("min")
    subj_base = df[df["session"] == first_ses].groupby("subject")["eeg_R_mean"].median()
    r_personal = r_raw / df["subject"].map(subj_base).to_numpy()

    rows = []
    for label_name, r_vals in [
        ("Li et al. R-only (Raw >=1.45)", r_raw),
        ("Li et al. R-only (Personal >=1.45)", r_personal),
    ]:
        y_pred = (r_vals >= 1.45).astype(int) if n_classes == 2 else np.where(r_vals >= 1.45, 2, np.where(r_vals >= 1.15, 1, 0))
        rows.append({"classifier": "Rule-based", "modality": label_name, **evaluate_predictions(y_true, y_pred, n_classes)})
    return rows, r_personal


def compute_feature_importance(df, all_feature_cols, target_col="fatigue_level"):
    """Compute Random Forest feature importances across all 195 features with modality tags."""
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(df[all_feature_cols].to_numpy(dtype=float), df[target_col].to_numpy(dtype=int))

    def _tag(col):
        return "EEG" if "_eeg_" in col else ("EOG" if "_eog_" in col else "Eyelids")

    return pd.DataFrame({
        "feature": all_feature_cols,
        "modality": [_tag(c) for c in all_feature_cols],
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def _run_ablation_suite(df, feature_groups, target_col, n_classes):
    """Compare Dummy, Li et al. R rules, SVM-RBF, and RandomForest across 5 modality setups."""
    y = df[target_col].to_numpy(dtype=int)
    subjects = df["subject"].to_numpy(dtype=int)
    all_cols = feature_groups["Early Fusion (195)"]

    dummy_probs = run_loso_proba(df[all_cols].to_numpy(), y, subjects, DummyClassifier(strategy="most_frequent"), n_classes)
    results = [{"classifier": "Dummy", "modality": "Majority Class", **evaluate_predictions(y, np.argmax(dummy_probs, axis=1), n_classes)}]

    li_rows, r_personal = evaluate_li_et_al_r_baselines(df, y, n_classes)
    results.extend(li_rows)

    clf_specs = {
        "SVM-RBF": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=42),
            cv=3,
            ensemble=False,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    saved_probs = {}
    for clf_name, clf in clf_specs.items():
        single_probs = {}
        for mod_name, cols in feature_groups.items():
            probs = run_loso_proba(df[cols].to_numpy(dtype=float), y, subjects, clf, n_classes)
            results.append({"classifier": clf_name, "modality": mod_name, **evaluate_predictions(y, np.argmax(probs, axis=1), n_classes)})
            saved_probs[(clf_name, mod_name)] = probs
            if mod_name in ("Eyelids (105)", "EEG (74)", "EOG (16)"):
                single_probs[mod_name] = probs

        late_probs, late_preds = run_late_fusion(list(single_probs.values()))
        results.append({"classifier": clf_name, "modality": "Late Fusion (Avg Proba)", **evaluate_predictions(y, late_preds, n_classes)})
        saved_probs[(clf_name, "Late Fusion (Avg Proba)")] = late_probs

    return pd.DataFrame(results), saved_probs, r_personal


def run_multimodal_experiments():
    """Execute full Stage 4 binary & 3-class ablation/fusion study and save outputs."""
    STAGE4_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_groups = load_combined_dataset()
    all_cols = feature_groups["Early Fusion (195)"]

    binary_df, _, r_personal = _run_ablation_suite(df, feature_groups, "label", n_classes=2)
    multi_df, multi_probs, _ = _run_ablation_suite(df, feature_groups, "fatigue_level", n_classes=3)
    imp_df = compute_feature_importance(df, all_cols, target_col="fatigue_level")

    binary_df.to_csv(STAGE4_DIR / "binary_ablation.csv", index=False)
    multi_df.to_csv(STAGE4_DIR / "multiclass_ablation.csv", index=False)
    imp_df.to_csv(STAGE4_DIR / "feature_importance.csv", index=False)

    preds_df = df[["subject", "session", "stimulus_time_s", "post_1min_mean_rt_ms", "label", "fatigue_level", "kss"]].copy()
    preds_df["eeg_R_raw"] = df["eeg_R_mean"]
    preds_df["eeg_R_personal"] = r_personal
    for (clf_name, mod_name), probs in multi_probs.items():
        tag = f"{clf_name}_{mod_name}".replace(" ", "_").replace("(", "").replace(")", "")
        preds_df[f"pred3_{tag}"] = np.argmax(probs, axis=1)
        preds_df[f"prob3_sev_{tag}"] = probs[:, 2]
    preds_df.to_csv(STAGE4_DIR / "stage4_predictions.csv", index=False)

    return binary_df, multi_df, imp_df, preds_df


# ---------------------------------------------------------------------------
# 4. Stage 5 — Compact Camera-Only Product Detector (App Model Trainer)
# ---------------------------------------------------------------------------

class DriverFatigueDetector:
    """Trains and exports the 7-feature camera model used by ``app_fatigue_algorithm``."""

    def __init__(self):
        self.pipeline = make_pipeline(
            MinMaxScaler(),
            RandomForestClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
            ),
        )
        self.is_fitted = False

    def fit(self, compact_df=None):
        """Train the compact camera-only detector on DROZY (3,064 windows)."""
        if compact_df is None:
            compact_df = features.build_compact_camera_dataset()
        X = compact_df[app_alg.FEATURE_ORDER].to_numpy(dtype=float)
        y = compact_df["fatigue_level_3class"].to_numpy(dtype=int)
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def save_model(self, path=app_alg.MODEL_PATH):
        """Export the trained pipeline so the driving app runs without DROZY."""
        if not self.is_fitted:
            raise RuntimeError("Call detector.fit() before saving the model.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path, compress=3)
        return path

    def predict_from_metrics(self, eye_metrics, driver_profile=None):
        """Predict 5-level fatigue using the shared ``app_fatigue_algorithm`` logic."""
        if not self.is_fitted:
            raise RuntimeError("Call detector.fit() before predicting.")
        return app_alg.calculate_driver_fatigue(eye_metrics, driver_profile=driver_profile, model=self.pipeline)

    def predict_from_series(self, eye_opening_window, driver_profile, fps=30.0):
        """End-to-end prediction from a raw camera eye-opening window + saved profile."""
        metrics = features.extract_eye_metrics_from_window(eye_opening_window, driver_profile, fps=fps)
        return self.predict_from_metrics(metrics, driver_profile=driver_profile)


def validate_compact_detector_loso(compact_df=None):
    """Compare Compact 6 vs Compact 7 (+personal blink) vs Full 105 features in LOSO CV."""
    if compact_df is None:
        compact_df = features.build_compact_camera_dataset()

    subjects = compact_df["subject"].to_numpy(dtype=int)
    y_bin = compact_df["label_binary"].to_numpy(dtype=int)
    y_3cls = compact_df["fatigue_level_3class"].to_numpy(dtype=int)

    no_base_cols = [c for c in app_alg.FEATURE_ORDER if c != "blink_dur_ratio"]
    oc_df = features.load_ocular_dataset(rebuild=False)
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1)

    configs = [
        ("Compact Camera (6 metrics, no blink baseline)", compact_df[no_base_cols].to_numpy(dtype=float)),
        ("Compact Camera (7 metrics + personal blink baseline)", compact_df[app_alg.FEATURE_ORDER].to_numpy(dtype=float)),
        ("Full Eyelids Baseline (105 features, Stage 2)", oc_df[features.get_ocular_feature_names()].to_numpy(dtype=float)),
    ]

    rows = []
    for name, X in configs:
        for task_name, y, n_cls in [("Binary (>=500 ms)", y_bin, 2), ("3-Class (Alert/Mild/Severe)", y_3cls, 3)]:
            probs = run_loso_proba(X, y, subjects, rf, n_classes=n_cls)
            preds = np.argmax(probs, axis=1)
            rows.append({
                "model": name,
                "task": task_name,
                "accuracy_pct": round(accuracy_score(y, preds) * 100.0, 2),
                "balanced_acc_pct": round(balanced_accuracy_score(y, preds) * 100.0, 2),
                "macro_f1": round(f1_score(y, preds, average="macro", zero_division=0), 4),
            })
    return pd.DataFrame(rows)


def run_on_camera_json(input_json_path, output_json_path=None, detector=None):
    """Read camera JSON input, predict 5-level fatigue per window, and optionally save output."""
    payload = json.loads(config.Path(input_json_path).read_text(encoding="utf-8"))
    model = detector.pipeline if detector is not None else app_alg.load_pretrained_model()
    profile = payload.get("driver_profile", {})

    results = []
    for win in payload["windows"]:
        decision = app_alg.calculate_driver_fatigue(win["eye_metrics"], driver_profile=profile, model=model)
        results.append({
            "window_id": win["window_id"],
            "window_duration_s": win.get("window_duration_s", 60.0),
            **decision,
        })

    app_output = {
        "driver_id": payload.get("driver_id", "unknown"),
        "fatigue_scale": list(app_alg.FATIGUE_5LEVEL_SCALE),
        "results": results,
    }
    if output_json_path is not None:
        config.Path(output_json_path).write_text(json.dumps(app_output, indent=2), encoding="utf-8")
    return app_output


def run_product_detector_pipeline():
    """Validate compact detector in LOSO CV, export .joblib model, and save summary CSVs."""
    STAGE5_DIR.mkdir(parents=True, exist_ok=True)
    compact_df = features.build_compact_camera_dataset()
    val_df = validate_compact_detector_loso(compact_df)
    val_df.to_csv(STAGE5_DIR / "compact_detector_loso.csv", index=False)

    thresh_rows = [
        {
            "metric": k,
            "mild_threshold": v["mild"],
            "severe_threshold": v["severe"],
            "direction": v["direction"],
            "unit": EYE_METRIC_UNITS[k],
        }
        for k, v in app_alg.EYE_THRESHOLDS.items()
    ]
    pd.DataFrame(thresh_rows).to_csv(STAGE5_DIR / "eye_thresholds_table.csv", index=False)

    detector = DriverFatigueDetector().fit(compact_df)
    detector.save_model()

    examples_dir = config.REPO_ROOT / "tal_drozy_analysis" / "examples"
    sample_in = examples_dir / "sample_camera_input.json"
    sample_out = examples_dir / "sample_app_output.json"
    app_output = run_on_camera_json(sample_in, sample_out, detector=detector)
    return val_df, app_output


if __name__ == "__main__":
    print("Running Stage 2 baseline...")
    run_baseline_experiments()
    print("Running Stage 4 multimodal ablation...")
    run_multimodal_experiments()
    print("Running Stage 5 compact camera detector...")
    val_df, _ = run_product_detector_pipeline()
    print(val_df.to_string(index=False))
