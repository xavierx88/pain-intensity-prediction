"""Reference artefacts recovered from the original capstone analysis."""

from __future__ import annotations

from collections import Counter


ECG_HRV_FEATURES = {
    "mean_nni",
    "sdnn",
    "sdsd",
    "nni_50",
    "pnni_50",
    "nni_20",
    "pnni_20",
    "rmssd",
    "median_nni",
    "range_nni",
    "cvsd",
    "cvnni",
    "mean_hr",
    "max_hr",
    "min_hr",
    "std_hr",
}

ORIGINAL_BACKWARD_SELECTION_FEATURES = (
    "p2pmv_ecg",
    "rms_ecg",
    "mlocminv_ecg",
    "mav_ecg",
    "mavfdn_ecg",
    "mean_nni",
    "sdnn",
    "nni_50",
    "pnni_50",
    "nni_20",
    "pnni_20",
    "mavfdn_eda",
    "var_eda",
    "mavfd_emg_cor",
    "mavsd_emg_cor",
    "mavsdn_emg_cor",
    "zc_emg_cor",
    "aprox_emg_cor",
    "mavsdn_emg_trap",
    "zc_emg_trap",
    "aprox_emg_trap",
    "peak_emg_zygo",
    "mavfd_emg_zygo",
    "mavsd_emg_zygo",
    "mavsdn_emg_zygo",
    "zc_emg_zygo",
    "aprox_emg_zygo",
)

ORIGINAL_BACKWARD_MODEL_RESULTS = (
    {
        "feature_set": "backward_selection",
        "model": "KNN",
        "training_cv_accuracy": 0.2190,
        "validation_accuracy": 0.2256,
        "f1_score": 0.2318,
    },
    {
        "feature_set": "backward_selection",
        "model": "Naive Bayes",
        "training_cv_accuracy": 0.2364,
        "validation_accuracy": 0.2326,
        "f1_score": 0.2020,
    },
    {
        "feature_set": "backward_selection",
        "model": "Decision Tree",
        "training_cv_accuracy": 0.2537,
        "validation_accuracy": 0.2656,
        "f1_score": 0.2672,
    },
    {
        "feature_set": "backward_selection",
        "model": "Bagging",
        "training_cv_accuracy": 0.2705,
        "validation_accuracy": 0.2665,
        "f1_score": 0.2766,
    },
    {
        "feature_set": "backward_selection",
        "model": "AdaBoost",
        "training_cv_accuracy": 0.2588,
        "validation_accuracy": 0.2786,
        "f1_score": 0.2807,
    },
    {
        "feature_set": "backward_selection",
        "model": "Gradient Boosting",
        "training_cv_accuracy": 0.2801,
        "validation_accuracy": 0.3033,
        "f1_score": 0.3080,
    },
    {
        "feature_set": "backward_selection",
        "model": "Random Forest",
        "training_cv_accuracy": 0.2710,
        "validation_accuracy": 0.2619,
        "f1_score": 0.2723,
    },
    {
        "feature_set": "backward_selection",
        "model": "SVM",
        "training_cv_accuracy": 0.2294,
        "validation_accuracy": 0.1963,
        "f1_score": 0.1724,
    },
    {
        "feature_set": "backward_selection_with_age_gender",
        "model": "Gradient Boosting",
        "training_cv_accuracy": 0.2894,
        "validation_accuracy": 0.3065,
        "f1_score": 0.3067,
    },
    {
        "feature_set": "backward_selection_with_age_gender",
        "model": "Random Forest",
        "training_cv_accuracy": 0.2883,
        "validation_accuracy": 0.3009,
        "f1_score": 0.3043,
    },
)


def feature_signal(feature_name: str) -> str:
    if feature_name in ECG_HRV_FEATURES or feature_name.endswith("_ecg"):
        return "ecg"
    if feature_name.endswith("_eda"):
        return "eda"
    if feature_name.endswith("_emg_trap"):
        return "emg_trapezius"
    if feature_name.endswith("_emg_cor"):
        return "emg_corrugator"
    if feature_name.endswith("_emg_zygo"):
        return "emg_zygomaticus"
    return "unknown"


def backward_feature_counts_by_signal() -> dict[str, int]:
    counts = Counter(feature_signal(feature) for feature in ORIGINAL_BACKWARD_SELECTION_FEATURES)
    return dict(counts)


def best_original_result() -> dict[str, float | str]:
    return max(ORIGINAL_BACKWARD_MODEL_RESULTS, key=lambda row: float(row["f1_score"]))
