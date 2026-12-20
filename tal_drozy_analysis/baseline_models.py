"""Stage 2 (Part 2): Leave-One-Subject-Out (LOSO) SVM & SVR baseline models.

Reproduces the classification and regression benchmarks from Massoz et al. (2016),
Sections 5.5-5.6, and compares them against trivial Dummy baselines.
All [0, 1] feature scaling is fit strictly inside each LOSO training fold to
prevent data leakage.

Run from the repository root:
    python -m tal_drozy_analysis.baseline_models
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC, SVR

from . import config, ocular_features

OUTPUT_DIR = config.OUTPUTS_DIR / "stage2_baseline"


def run_loso_cv(X, y, subjects, model):
    """Run Leave-One-Subject-Out CV with leak-free [0, 1] scaling inside each fold."""
    logo = LeaveOneGroupOut()
    predictions = np.empty(len(y), dtype=float)

    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        # Fit MinMaxScaler ONLY on training subjects, then transform held-out subject
        pipeline = make_pipeline(MinMaxScaler(), model)
        pipeline.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = pipeline.predict(X[test_idx])

    return predictions


def evaluate_classification(y_true, y_pred):
    """Compute Accuracy, Sensitivity, Specificity, Balanced Accuracy, and F1."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy_pct": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "sensitivity_pct": round(sensitivity * 100.0, 2),
        "specificity_pct": round(specificity * 100.0, 2),
        "balanced_acc_pct": round(balanced_accuracy_score(y_true, y_pred) * 100.0, 2),
        "f1_positive": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def evaluate_regression(y_true, y_pred):
    """Compute RMSE (ms), MAE (ms), and Pearson correlation coefficient (PCC)."""
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    # Constant predictions (DummyRegressor) have zero variance -> PCC = 0.0
    pcc = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 else 0.0

    return {
        "rmse_ms": round(float(rmse), 2),
        "mae_ms": round(float(mae), 2),
        "pcc": round(pcc, 4),
    }


def run_baseline_experiments():
    """Run all Stage 2 classification and regression models and save results."""
    df = ocular_features.load_ocular_dataset(rebuild=False)
    feature_cols = ocular_features.get_feature_names()

    X = df[feature_cols].to_numpy(dtype=float)
    y_cls = df["label"].to_numpy(dtype=int)
    y_reg = df["post_1min_mean_rt_ms"].to_numpy(dtype=float)
    subjects = df["subject"].to_numpy(dtype=int)

    preds_df = df[["subject", "session", "stimulus_time_s", "post_1min_mean_rt_ms", "label"]].copy()

    # --- 1. Binary classification (post-1-min mean RT >= 500 ms) ---
    classifiers = {
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),
        "SVM Linear (C=0.34)": SVC(kernel="linear", C=0.34, class_weight="balanced"),
        "SVM RBF (Paper: C=1500, g=0.15)": SVC(kernel="rbf", C=1500.0, gamma=0.15, class_weight="balanced"),
        "SVM RBF (Reg: C=1, g=scale)": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
    }

    cls_rows = []
    for name, clf in classifiers.items():
        y_pred = run_loso_cv(X, y_cls, subjects, clf).astype(int)
        metrics = evaluate_classification(y_cls, y_pred)
        metrics["model"] = name
        cls_rows.append(metrics)
        preds_df[f"pred_cls_{name}"] = y_pred

    # Paper reference rows (Massoz et al., 2016, Section 5.6)
    cls_rows.extend([
        {"model": "Paper Ref: SVM Linear", "accuracy_pct": 78.46, "sensitivity_pct": 79.02,
         "specificity_pct": 78.36, "balanced_acc_pct": 78.69, "f1_positive": np.nan},
        {"model": "Paper Ref: SVM RBF", "accuracy_pct": 84.99, "sensitivity_pct": 77.68,
         "specificity_pct": 86.24, "balanced_acc_pct": 81.96, "f1_positive": np.nan},
    ])
    cls_df = pd.DataFrame(cls_rows)[
        ["model", "accuracy_pct", "sensitivity_pct", "specificity_pct", "balanced_acc_pct", "f1_positive"]
    ]

    # --- 2. Regression (predict post-1-min mean RT in ms) ---
    regressors = {
        "Dummy (Train Mean)": DummyRegressor(strategy="mean"),
        "SVR Linear (C=4, eps=90)": SVR(kernel="linear", C=4.0, epsilon=90.0),
        "SVR RBF (Paper: C=50, eps=45, g=0.4)": SVR(kernel="rbf", C=50.0, epsilon=45.0, gamma=0.4),
        "SVR RBF (Reg: C=100, eps=30, g=0.1)": SVR(kernel="rbf", C=100.0, epsilon=30.0, gamma=0.1),
    }

    reg_rows = []
    for name, reg in regressors.items():
        y_pred = run_loso_cv(X, y_reg, subjects, reg)
        metrics = evaluate_regression(y_reg, y_pred)
        metrics["model"] = name
        reg_rows.append(metrics)
        preds_df[f"pred_reg_{name}"] = y_pred

    reg_rows.extend([
        {"model": "Paper Ref: SVR Linear", "rmse_ms": 113.30, "mae_ms": np.nan, "pcc": 0.6021},
        {"model": "Paper Ref: SVR RBF", "rmse_ms": 105.84, "mae_ms": np.nan, "pcc": 0.6681},
    ])
    reg_df = pd.DataFrame(reg_rows)[["model", "rmse_ms", "mae_ms", "pcc"]]

    # Save tables and predictions
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cls_df.to_csv(OUTPUT_DIR / "classification_metrics.csv", index=False)
    reg_df.to_csv(OUTPUT_DIR / "regression_metrics.csv", index=False)
    preds_df.to_csv(OUTPUT_DIR / "loso_predictions.csv", index=False)

    print("=== Stage 2 Classification (LOSO CV, 3064 examples) ===")
    print(cls_df.to_string(index=False))
    print("\n=== Stage 2 Regression (LOSO CV, 3064 examples) ===")
    print(reg_df.to_string(index=False))

    return cls_df, reg_df, preds_df


if __name__ == "__main__":
    run_baseline_experiments()
