"""Stage 5: Camera-only driver fatigue detector & data-driven eye thresholds.

=============================================================================
PRODUCT DESIGN — FIRST-MINUTE BASELINE CALIBRATION & SAVED DRIVER PROFILE
=============================================================================
The final driving application monitors the driver using ONLY a dashboard
camera (no EEG/EOG electrodes in a real car).

1. First-Minute Calibration (configurable, default = 60 seconds):
   During the first minute of a driver's trip (while alert), the app measures
   two personal baseline values for that driver:
   - ``baseline_eye_opening``: normal open-eye distance (in mm or pixels)
   - ``baseline_blink_dur_s``: normal alert blink duration (in seconds)
   If more stability is needed, ``calibration_window_s`` can be increased
   (e.g., 90 or 120 seconds).
   In the production app, this driver profile is theoretically saved locally
   so future trips by the same driver start immediately with their personal
   calibration.

2. Single-Window ("Frozen-in-Time") Fatigue Assessment:
   Given a driver's camera eye-movement metrics at a point in time (typically
   summarized over a 60 s window) plus their saved profile, the detector
   combines:
   - Transparent, data-driven eye thresholds derived from DROZY (3,064 windows)
   - A compact Random Forest trained on 7 camera eye metrics (validated in LOSO CV)
   and outputs one of the 5 fatigue levels aligned with Li et al. (2019,
   PMC6636224) for the team's music-tempo intervention engine:
       ``awake`` | ``low_fatigue`` | ``medium_fatigue`` | ``high_fatigue`` | ``sleep``
=============================================================================

Run from the repository root to validate in LOSO CV, generate the Stage 5 plot,
and print sample product outputs:
    python -m tal_drozy_analysis.driver_fatigue_detector
"""

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from . import config, multimodal_models, ocular_features

OUTPUT_DIR = config.OUTPUTS_DIR / "stage5_detector"

# 7 compact camera-only metrics (6 raw window metrics + 1 personal blink ratio)
COMPACT_EYE_FEATURES = [
    "percent_closed",
    "mean_eye_opening_ratio",
    "mean_blink_dur_s",
    "blink_dur_ratio",
    "mean_closure_dur_s",
    "mean_closed_dur_s",
    "n_microsleeps",
]

# Data-driven eye thresholds derived from DROZY (3,064 windows: Alert / Mild / Severe medians)
# Direction "high" means larger values indicate more fatigue; "low" means smaller values do.
EYE_THRESHOLDS = {
    "percent_closed": {"mild": 0.06, "severe": 0.10, "direction": "high", "unit": "fraction (s <= 0.4)"},
    "mean_eye_opening_ratio": {"mild": 0.86, "severe": 0.82, "direction": "low", "unit": "ratio (0-1)"},
    "mean_blink_dur_s": {"mild": 0.35, "severe": 0.45, "direction": "high", "unit": "s"},
    "blink_dur_ratio": {"mild": 1.15, "severe": 1.40, "direction": "high", "unit": "x personal baseline"},
    "mean_closure_dur_s": {"mild": 0.11, "severe": 0.125, "direction": "high", "unit": "s"},
    "mean_closed_dur_s": {"mild": 0.045, "severe": 0.095, "direction": "high", "unit": "s"},
    "n_microsleeps": {"mild": 3.0, "severe": 6.0, "direction": "high", "unit": "count / 60 s"},
}

DEFAULT_BLINK_BASELINE_S = 0.30
FATIGUE_5LEVEL_NAMES = ["awake", "low_fatigue", "medium_fatigue", "high_fatigue", "sleep"]


def calibrate_driver_baseline(eye_opening_series, fps=30.0, calibration_window_s=60.0):
    """Measure a driver's personal alert baseline from the first minute of driving.

    In the real product app, the returned dictionary is saved to the driver's profile
    and reused on future trips (``calibration_window_s`` can be increased if desired).

    Parameters
    ----------
    eye_opening_series : array-like
        Raw eye opening signal (in mm or pixels) recorded while the driver is alert.
    fps : float, default 30.0
        Camera sampling rate (frames per second).
    calibration_window_s : float, default 60.0
        Duration (seconds) of the calibration period (uses all samples if shorter).

    Returns
    -------
    dict
        ``{"baseline_eye_opening": float, "baseline_blink_dur_s": float,
           "calibration_window_s": float}``
    """
    signal = np.asarray(eye_opening_series, dtype=float)
    n_cal = min(len(signal), int(round(calibration_window_s * fps)))
    cal_seg = signal[:n_cal]

    # 90th percentile robustly captures open-eye baseline without being pulled down by blinks
    baseline_eye_opening = float(np.percentile(cal_seg, 90))
    if baseline_eye_opening <= 0:
        raise ValueError("Calibration eye opening must be positive.")

    s_cal = cal_seg / baseline_eye_opening
    blinks_df = ocular_features.detect_blinks(s_cal, fps=fps)

    if len(blinks_df) >= 3:
        baseline_blink_dur_s = float(blinks_df["blink_dur"].median())
    else:
        baseline_blink_dur_s = DEFAULT_BLINK_BASELINE_S

    return {
        "baseline_eye_opening": round(baseline_eye_opening, 4),
        "baseline_blink_dur_s": round(baseline_blink_dur_s, 4),
        "calibration_window_s": float(n_cal / fps),
    }


def extract_eye_metrics_from_window(eye_opening_window, driver_profile, fps=30.0):
    """Compute the 7 compact eye-movement metrics from a raw camera eye-opening window."""
    signal = np.asarray(eye_opening_window, dtype=float)
    base_open = float(driver_profile["baseline_eye_opening"])
    base_blink = float(driver_profile.get("baseline_blink_dur_s", DEFAULT_BLINK_BASELINE_S))

    s_win = np.clip(signal / base_open, 0.0, 1.2)
    blinks_df = ocular_features.detect_blinks(s_win, fps=fps)

    percent_closed = float(np.mean(s_win <= 0.4))
    mean_open_ratio = float(np.mean(np.clip(s_win, 0.0, 1.0)))

    if len(blinks_df) > 0:
        mean_blink_dur = float(blinks_df["blink_dur"].mean())
        mean_closure_dur = float(blinks_df["closure_dur"].mean())
        mean_closed_dur = float(blinks_df["closed_dur"].mean())
        n_microsleeps = int(np.sum(blinks_df["blink_dur"] >= config.MICROSLEEP_MIN_S))
    else:
        mean_blink_dur = base_blink
        mean_closure_dur = 0.0
        mean_closed_dur = 0.0
        n_microsleeps = 0

    return {
        "percent_closed": round(percent_closed, 4),
        "mean_eye_opening_ratio": round(mean_open_ratio, 4),
        "mean_blink_dur_s": round(mean_blink_dur, 4),
        "blink_dur_ratio": round(mean_blink_dur / max(base_blink, 1e-6), 4),
        "mean_closure_dur_s": round(mean_closure_dur, 4),
        "mean_closed_dur_s": round(mean_closed_dur, 4),
        "n_microsleeps": n_microsleeps,
    }


def check_eye_thresholds(eye_metrics):
    """Return clean names of crossed DROZY thresholds (without echoing raw camera numbers)."""
    triggered = []
    for metric, rule in EYE_THRESHOLDS.items():
        val = float(eye_metrics[metric])
        if rule["direction"] == "high":
            if val >= rule["severe"]:
                triggered.append(f"{metric}_severe")
            elif val >= rule["mild"]:
                triggered.append(f"{metric}_mild")
        else:
            if val <= rule["severe"]:
                triggered.append(f"{metric}_severe")
            elif val <= rule["mild"]:
                triggered.append(f"{metric}_mild")
    return triggered


def map_score_to_5levels(fatigue_score):
    """Map continuous fatigue score [0, 1] onto the 5 Li et al. (2019) fatigue levels."""
    score = round(float(fatigue_score), 3)
    if score < 0.20:
        return "awake"
    if score < 0.40:
        return "low_fatigue"
    if score < 0.60:
        return "medium_fatigue"
    if score < 0.80:
        return "high_fatigue"
    return "sleep"


def build_compact_camera_dataset():
    """Extract the 7 compact camera metrics across all 3,064 DROZY windows.

    Computes each driver's personal ``baseline_blink_dur_s`` from their earliest
    (alert) session, simulating the saved first-minute driver profile.
    """
    oc_df = ocular_features.load_ocular_dataset(rebuild=False).copy()
    hist_cols = [f"w60s_hist_bin_{b}" for b in range(10)]
    bin_centers = np.linspace(0.05, 0.95, 10)

    # Personal alert blink baseline per subject (earliest available session)
    first_ses = oc_df.groupby("subject")["session"].transform("min")
    subj_blink_base = (
        oc_df[oc_df["session"] == first_ses]
        .groupby("subject")["w60s_blink_dur"]
        .median()
    )

    compact_df = pd.DataFrame({
        "subject": oc_df["subject"],
        "session": oc_df["session"],
        "stimulus_time_s": oc_df["stimulus_time_s"],
        "post_1min_mean_rt_ms": oc_df["post_1min_mean_rt_ms"],
        "label_binary": oc_df["label"],
        "fatigue_level_3class": multimodal_models.assign_3class_fatigue(oc_df["post_1min_mean_rt_ms"]),
        "percent_closed": (
            oc_df["w60s_hist_bin_0"] + oc_df["w60s_hist_bin_1"]
            + oc_df["w60s_hist_bin_2"] + oc_df["w60s_hist_bin_3"]
        ),
        "mean_eye_opening_ratio": oc_df[hist_cols].to_numpy() @ bin_centers,
        "mean_blink_dur_s": oc_df["w60s_blink_dur"],
        "blink_dur_ratio": oc_df["w60s_blink_dur"] / oc_df["subject"].map(subj_blink_base),
        "mean_closure_dur_s": oc_df["w60s_closure_dur"],
        "mean_closed_dur_s": oc_df["w60s_closed_dur"],
        "n_microsleeps": oc_df["w60s_n_microsleeps"],
    })
    return compact_df


class DriverFatigueDetector:
    """Standalone camera-only fatigue detector returning Li et al. 5 fatigue levels."""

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
            compact_df = build_compact_camera_dataset()
        X = compact_df[COMPACT_EYE_FEATURES].to_numpy(dtype=float)
        y = compact_df["fatigue_level_3class"].to_numpy(dtype=int)
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def save_model(self, path=None):
        """Export the trained pipeline to disk so the app can run without DROZY."""
        if not self.is_fitted:
            raise RuntimeError("Call detector.fit() before saving the model.")
        if path is None:
            path = config.REPO_ROOT / "tal_drozy_analysis" / "models" / "camera_fatigue_model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path, compress=3)
        return path

    def predict_from_metrics(self, eye_metrics, driver_profile=None):
        """Predict 5-level fatigue from a single snapshot of camera eye metrics.

        Parameters
        ----------
        eye_metrics : dict
            Must contain: ``percent_closed``, ``mean_eye_opening_ratio``, ``mean_blink_dur_s``,
            ``mean_closure_dur_s``, ``mean_closed_dur_s``, ``n_microsleeps``
            (and optionally ``blink_dur_ratio``; computed from ``driver_profile`` if omitted).
        driver_profile : dict, optional
            Saved baseline profile from ``calibrate_driver_baseline(...)``.

        Returns
        -------
        dict
            ``fatigue_level`` (5-level Li et al. label), ``fatigue_score`` (0-1),
            ``confidence_score`` (0-1), ``triggered_thresholds``, and ``input_metrics``.
        """
        if not self.is_fitted:
            raise RuntimeError("Call detector.fit() before predicting.")

        metrics = dict(eye_metrics)
        if "blink_dur_ratio" not in metrics:
            base_blink = (
                float(driver_profile["baseline_blink_dur_s"])
                if driver_profile and "baseline_blink_dur_s" in driver_profile
                else DEFAULT_BLINK_BASELINE_S
            )
            metrics["blink_dur_ratio"] = round(
                float(metrics["mean_blink_dur_s"]) / max(base_blink, 1e-6), 4
            )

        x_row = np.array([[float(metrics[col]) for col in COMPACT_EYE_FEATURES]])
        probs = self.pipeline.predict_proba(x_row)[0]

        # Smooth 0-1 fatigue score: 0.0*P(alert) + 0.5*P(mild) + 1.0*P(severe)
        fatigue_score = round(float(0.5 * probs[1] + 1.0 * probs[2]), 3)
        confidence_score = round(float(np.max(probs)), 3)

        return {
            "fatigue_level": map_score_to_5levels(fatigue_score),
            "fatigue_score": fatigue_score,
            "confidence_score": confidence_score,
            "triggered_thresholds": check_eye_thresholds(metrics),
            "input_metrics": {k: metrics[k] for k in COMPACT_EYE_FEATURES},
        }

    def predict_from_series(self, eye_opening_window, driver_profile, fps=30.0):
        """End-to-end prediction from a raw camera eye-opening window + saved driver profile."""
        metrics = extract_eye_metrics_from_window(eye_opening_window, driver_profile, fps=fps)
        return self.predict_from_metrics(metrics, driver_profile=driver_profile)


def validate_compact_detector_loso(compact_df=None):
    """Validate the compact camera-only detector in leak-free 14-subject LOSO CV.

    Compares:
    1. Compact 6 raw camera metrics (no personal blink baseline)
    2. Compact 7 camera metrics (+ personal first-minute blink baseline)
    3. Full 105-feature Stage 2 Eyelids model (reference)
    """
    if compact_df is None:
        compact_df = build_compact_camera_dataset()

    subjects = compact_df["subject"].to_numpy(dtype=int)
    y_bin = compact_df["label_binary"].to_numpy(dtype=int)
    y_3cls = compact_df["fatigue_level_3class"].to_numpy(dtype=int)
    logo = LeaveOneGroupOut()

    no_base_cols = [c for c in COMPACT_EYE_FEATURES if c != "blink_dur_ratio"]
    oc_df = ocular_features.load_ocular_dataset(rebuild=False)
    full_105_cols = ocular_features.get_feature_names()

    configs = [
        ("Compact Camera (6 metrics, no blink baseline)", compact_df[no_base_cols].to_numpy(dtype=float)),
        ("Compact Camera (7 metrics + personal blink baseline)", compact_df[COMPACT_EYE_FEATURES].to_numpy(dtype=float)),
        ("Full Eyelids Baseline (105 features, Stage 2)", oc_df[full_105_cols].to_numpy(dtype=float)),
    ]

    rows = []
    for name, X in configs:
        for task_name, y in [("Binary (>=500 ms)", y_bin), ("3-Class (Alert/Mild/Severe)", y_3cls)]:
            preds = np.empty(len(y), dtype=int)
            for tr, te in logo.split(X, y, groups=subjects):
                pipe = make_pipeline(
                    MinMaxScaler(),
                    RandomForestClassifier(
                        n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
                    ),
                )
                pipe.fit(X[tr], y[tr])
                preds[te] = pipe.predict(X[te])

            rows.append({
                "model": name,
                "task": task_name,
                "accuracy_pct": round(accuracy_score(y, preds) * 100.0, 2),
                "balanced_acc_pct": round(balanced_accuracy_score(y, preds) * 100.0, 2),
                "macro_f1": round(f1_score(y, preds, average="macro", zero_division=0), 4),
            })

    return pd.DataFrame(rows)


def plot_thresholds_and_validation(compact_df, val_df, save_path):
    """Generate Stage 5 visual summary: data-driven eye thresholds + LOSO comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    levels = [0, 1, 2]
    lvl_labels = ["Alert\n(<400 ms)", "Mild\n(400-500 ms)", "Severe\n(>=500 ms)"]
    lvl_colors = ["#2ca02c", "#ff7f0e", "crimson"]

    # Panel 1: Personalized blink duration ratio across fatigue levels + thresholds
    med_ratio = [compact_df[compact_df["fatigue_level_3class"] == lv]["blink_dur_ratio"].median() for lv in levels]
    q25_ratio = [compact_df[compact_df["fatigue_level_3class"] == lv]["blink_dur_ratio"].quantile(0.25) for lv in levels]
    q75_ratio = [compact_df[compact_df["fatigue_level_3class"] == lv]["blink_dur_ratio"].quantile(0.75) for lv in levels]
    axes[0].bar(levels, med_ratio, color=lvl_colors, alpha=0.85, edgecolor="black", linewidth=0.7)
    axes[0].errorbar(levels, med_ratio, yerr=[np.array(med_ratio) - q25_ratio, np.array(q75_ratio) - med_ratio],
                     fmt="none", ecolor="black", capsize=5)
    axes[0].axhline(1.15, color="#ff7f0e", linestyle="--", linewidth=1.4, label="Mild threshold (1.15x)")
    axes[0].axhline(1.40, color="crimson", linestyle="--", linewidth=1.4, label="Severe threshold (1.40x)")
    axes[0].set_xticks(levels)
    axes[0].set_xticklabels(lvl_labels)
    axes[0].set_ylabel("Blink Duration / Personal Baseline")
    axes[0].set_title("Personal Blink Ratio (Median & IQR)\n& Data-Driven Thresholds", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Microsleeps per 60 s across fatigue levels + thresholds
    med_ms = [compact_df[compact_df["fatigue_level_3class"] == lv]["n_microsleeps"].median() for lv in levels]
    q25_ms = [compact_df[compact_df["fatigue_level_3class"] == lv]["n_microsleeps"].quantile(0.25) for lv in levels]
    q75_ms = [compact_df[compact_df["fatigue_level_3class"] == lv]["n_microsleeps"].quantile(0.75) for lv in levels]
    axes[1].bar(levels, med_ms, color=lvl_colors, alpha=0.85, edgecolor="black", linewidth=0.7)
    axes[1].errorbar(levels, med_ms, yerr=[np.array(med_ms) - q25_ms, np.array(q75_ms) - med_ms],
                     fmt="none", ecolor="black", capsize=5)
    axes[1].axhline(3.0, color="#ff7f0e", linestyle="--", linewidth=1.4, label="Mild threshold (>= 3)")
    axes[1].axhline(6.0, color="crimson", linestyle="--", linewidth=1.4, label="Severe threshold (>= 6)")
    axes[1].set_xticks(levels)
    axes[1].set_xticklabels(lvl_labels)
    axes[1].set_ylabel("Microsleeps per 60 s Window")
    axes[1].set_title("Microsleep Count (Median & IQR)\n& Data-Driven Thresholds", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Compact 6 vs Compact 7 (+personal baseline) vs Full 105 in LOSO CV
    short_names = ["Compact 6\n(No Baseline)", "Compact 7\n(+Personal Blink)", "Full 105\n(Stage 2)"]
    bin_vals = val_df[val_df["task"] == "Binary (>=500 ms)"]["balanced_acc_pct"].to_numpy()
    cls3_vals = val_df[val_df["task"] == "3-Class (Alert/Mild/Severe)"]["balanced_acc_pct"].to_numpy()

    x = np.arange(3)
    w = 0.34
    b1 = axes[2].bar(x - w / 2, bin_vals, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Binary Bal Acc (%)")
    b2 = axes[2].bar(x + w / 2, cls3_vals, width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="3-Class Bal Acc (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_names, fontsize=8.5)
    axes[2].set_ylim(0, 90)
    axes[2].set_ylabel("LOSO Balanced Accuracy (%)")
    axes[2].set_title("Compact Product Detector vs Full 105\n(Benefit of Personal Calibration)", fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 5: Camera-Only Product Detector — Eye Thresholds & LOSO Validation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_stage5_summary():
    """Validate compact detector, save thresholds/results/plot, and print demo outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    compact_df = build_compact_camera_dataset()
    val_df = validate_compact_detector_loso(compact_df)
    val_df.to_csv(OUTPUT_DIR / "compact_detector_loso.csv", index=False)

    # Save data-driven threshold table as CSV
    thresh_rows = [
        {"metric": k, "mild_threshold": v["mild"], "severe_threshold": v["severe"],
         "direction": v["direction"], "unit": v["unit"]}
        for k, v in EYE_THRESHOLDS.items()
    ]
    pd.DataFrame(thresh_rows).to_csv(OUTPUT_DIR / "eye_thresholds_table.csv", index=False)

    plot_thresholds_and_validation(
        compact_df, val_df, plots_dir / "fig1_camera_thresholds_and_detector.png"
    )

    # Fit detector, export pre-trained model for the standalone app, and save JSON examples
    detector = DriverFatigueDetector().fit(compact_df)
    model_path = detector.save_model()
    examples_dir = config.REPO_ROOT / "tal_drozy_analysis" / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)

    camera_input_payload = {
        "driver_id": "driver_001",
        "driver_profile": {
            "baseline_eye_opening_mm": 9.8,
            "baseline_blink_dur_s": 0.28,
            "calibration_window_s": 60.0,
            "note": "Measured during the first 60 s of alert driving and saved for future trips.",
        },
        "windows": [
            {
                "window_id": "snapshot_alert",
                "window_duration_s": 60.0,
                "eye_metrics": {
                    "percent_closed": 0.02,
                    "mean_eye_opening_ratio": 0.92,
                    "mean_blink_dur_s": 0.27,
                    "mean_closure_dur_s": 0.095,
                    "mean_closed_dur_s": 0.02,
                    "n_microsleeps": 0,
                },
            },
            {
                "window_id": "snapshot_medium_fatigue",
                "window_duration_s": 60.0,
                "eye_metrics": {
                    "percent_closed": 0.07,
                    "mean_eye_opening_ratio": 0.85,
                    "mean_blink_dur_s": 0.36,
                    "mean_closure_dur_s": 0.115,
                    "mean_closed_dur_s": 0.065,
                    "n_microsleeps": 3,
                },
            },
            {
                "window_id": "snapshot_sleep",
                "window_duration_s": 60.0,
                "eye_metrics": {
                    "percent_closed": 0.16,
                    "mean_eye_opening_ratio": 0.74,
                    "mean_blink_dur_s": 0.54,
                    "mean_closure_dur_s": 0.145,
                    "mean_closed_dur_s": 0.15,
                    "n_microsleeps": 11,
                },
            },
        ],
    }

    camera_json_path = examples_dir / "sample_camera_input.json"
    app_json_path = examples_dir / "sample_app_output.json"
    camera_json_path.write_text(json.dumps(camera_input_payload, indent=2), encoding="utf-8")

    app_output_payload = run_on_camera_json(camera_json_path, app_json_path, detector=detector)
    (OUTPUT_DIR / "sample_product_outputs.json").write_text(
        json.dumps(app_output_payload, indent=2), encoding="utf-8"
    )

    print("=== Stage 5: Compact Camera-Only Detector Validation (14-Subject LOSO CV) ===")
    print(val_df.to_string(index=False))
    print("\n=== Data-Driven Camera Eye Thresholds (Derived from DROZY) ===")
    print(pd.DataFrame(thresh_rows).to_string(index=False))
    print(f"\nSaved camera input example to: {camera_json_path}")
    print(f"Saved app output example to:   {app_json_path}")
    print(f"Saved plot to:                 {plots_dir / 'fig1_camera_thresholds_and_detector.png'}")

    return val_df, app_output_payload


def run_on_camera_json(input_json_path, output_json_path=None, detector=None):
    """Read camera JSON input, predict 5-level fatigue for each window, and write app JSON."""
    payload = json.loads(config.Path(input_json_path).read_text(encoding="utf-8"))
    if detector is None:
        detector = DriverFatigueDetector().fit()

    profile = payload.get("driver_profile", {})
    predictions = []
    for win in payload["windows"]:
        pred = detector.predict_from_metrics(win["eye_metrics"], driver_profile=profile)
        predictions.append({
            "window_id": win["window_id"],
            "window_duration_s": win["window_duration_s"],
            "fatigue_level": pred["fatigue_level"],
            "fatigue_score": pred["fatigue_score"],
            "confidence_score": pred["confidence_score"],
            "triggered_rules": pred["triggered_thresholds"],
        })

    app_output = {
        "driver_id": payload.get("driver_id", "unknown"),
        "fatigue_scale": FATIGUE_5LEVEL_NAMES,
        "results": predictions,
    }
    if output_json_path is not None:
        config.Path(output_json_path).write_text(json.dumps(app_output, indent=2), encoding="utf-8")
    return app_output


if __name__ == "__main__":
    run_stage5_summary()
