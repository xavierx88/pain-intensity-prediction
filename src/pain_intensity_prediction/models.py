from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pain_intensity_prediction.config import METADATA_COLUMNS


class MajorityClassClassifier:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityClassClassifier":
        values, counts = np.unique(y, return_counts=True)
        self.majority_class_ = values[np.argmax(counts)]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.majority_class_)


class NearestCentroidClassifier:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestCentroidClassifier":
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack([X[y == label].mean(axis=0) for label in self.classes_])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        distances = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(distances, axis=1)]


class KNearestNeighborsClassifier:
    def __init__(self, k: int = 5) -> None:
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighborsClassifier":
        self.X_ = X.copy()
        self.y_ = y.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = []
        k = min(self.k, self.X_.shape[0])
        for row in X:
            distances = ((self.X_ - row) ** 2).sum(axis=1)
            nearest = self.y_[np.argsort(distances)[:k]]
            labels, counts = np.unique(nearest, return_counts=True)
            predictions.append(labels[np.argmax(counts)])
        return np.asarray(predictions)


class GaussianNaiveBayesClassifier:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayesClassifier":
        self.classes_ = np.unique(y)
        self.means_ = np.vstack([X[y == label].mean(axis=0) for label in self.classes_])
        self.vars_ = np.vstack([X[y == label].var(axis=0) + 1e-6 for label in self.classes_])
        self.priors_ = np.asarray([np.mean(y == label) for label in self.classes_])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for mean, variance, prior in zip(self.means_, self.vars_, self.priors_):
            likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * variance))
            likelihood -= 0.5 * np.sum(((X - mean) ** 2) / variance, axis=1)
            log_probs.append(np.log(prior) + likelihood)
        stacked = np.vstack(log_probs).T
        return self.classes_[np.argmax(stacked, axis=1)]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[[], Any]


def _native_model_specs() -> list[ModelSpec]:
    return [
        ModelSpec("MajorityClass", MajorityClassClassifier),
        ModelSpec("NearestCentroid", NearestCentroidClassifier),
        ModelSpec("KNN_native", lambda: KNearestNeighborsClassifier(k=5)),
        ModelSpec("GaussianNB_native", GaussianNaiveBayesClassifier),
    ]


def _optional_sklearn_model_specs(random_state: int) -> list[ModelSpec]:
    try:
        from sklearn.ensemble import (
            AdaBoostClassifier,
            BaggingClassifier,
            GradientBoostingClassifier,
            RandomForestClassifier,
        )
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return []

    return [
        ModelSpec("KNN", lambda: KNeighborsClassifier(n_neighbors=5)),
        ModelSpec("DecisionTree", lambda: DecisionTreeClassifier(random_state=random_state)),
        ModelSpec("Bagging", lambda: BaggingClassifier(random_state=random_state)),
        ModelSpec(
            "RandomForest",
            lambda: RandomForestClassifier(
                n_estimators=120,
                random_state=random_state,
                class_weight="balanced_subsample",
            ),
        ),
        ModelSpec("AdaBoost", lambda: AdaBoostClassifier(random_state=random_state)),
        ModelSpec("GradientBoosting", lambda: GradientBoostingClassifier(random_state=random_state)),
        ModelSpec("NaiveBayes", GaussianNB),
        ModelSpec("SVM", lambda: SVC(kernel="rbf", C=3.0, gamma="scale")),
    ]


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    scores = []
    for label in labels:
        true_positive = np.sum((y_true == label) & (y_pred == label))
        false_positive = np.sum((y_true != label) & (y_pred == label))
        false_negative = np.sum((y_true == label) & (y_pred != label))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(float(2 * precision * recall / (precision + recall)))
    return float(np.mean(scores)) if scores else 0.0


def _prepare_feature_matrix(
    feature_table: pd.DataFrame,
    *,
    target_col: str = "pain_level",
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if feature_columns is None:
        excluded = set(METADATA_COLUMNS) | {target_col}
        feature_columns = [
            column
            for column in feature_table.columns
            if column not in excluded and pd.api.types.is_numeric_dtype(feature_table[column])
        ]
    else:
        missing = [column for column in feature_columns if column not in feature_table.columns]
        non_numeric = [
            column
            for column in feature_columns
            if column in feature_table.columns and not pd.api.types.is_numeric_dtype(feature_table[column])
        ]
        if missing:
            raise ValueError(f"Selected feature columns are missing: {', '.join(missing)}")
        if non_numeric:
            raise ValueError(f"Selected feature columns are not numeric: {', '.join(non_numeric)}")

    if not feature_columns:
        raise ValueError("No numeric feature columns available")

    matrix = (
        feature_table[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    target = feature_table[target_col].to_numpy()
    return matrix, target, feature_columns


def _stratified_split(
    y: np.ndarray,
    *,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)
        n_test = int(round(label_indices.size * test_size))
        if label_indices.size > 1:
            n_test = min(max(1, n_test), label_indices.size - 1)
        else:
            n_test = 0
        test_indices.extend(label_indices[:n_test].tolist())
        train_indices.extend(label_indices[n_test:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return np.asarray(train_indices, dtype=int), np.asarray(test_indices, dtype=int)


def stratified_train_test_indices(
    y: np.ndarray,
    *,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the stratified split used by the benchmark."""

    return _stratified_split(y, test_size=test_size, random_state=random_state)


def _standardize(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def _fit_predict(
    spec: ModelSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    model = spec.factory()
    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_test))


def _stratified_folds(
    y: np.ndarray,
    *,
    n_folds: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(random_state)
    test_folds = [list() for _ in range(n_folds)]
    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            test_folds[offset % n_folds].append(int(index))

    all_indices = np.arange(y.size)
    folds = []
    for fold in test_folds:
        if not fold:
            continue
        test = np.asarray(sorted(fold), dtype=int)
        folds.append((np.setdiff1d(all_indices, test), test))
    return folds


def leave_one_subject_out_indices(
    subject_ids: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return one (train, test) index pair per subject.

    Each held-out trial comes from a participant never seen during training, which
    is the property the original random cross-validation lacked.
    """

    all_indices = np.arange(subject_ids.size)
    folds = []
    for subject in np.unique(subject_ids):
        test = all_indices[subject_ids == subject]
        train = all_indices[subject_ids != subject]
        if train.size and test.size:
            folds.append((train, test))
    return folds


def _evaluate_folds(
    spec: ModelSpec,
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    pooled: bool,
) -> tuple[float, float]:
    """Score a model over pre-computed folds.

    ``pooled=True`` scores the concatenation of every held-out prediction, which is
    the convention for subject-independent evaluation: averaging per-fold scores
    would let a single subject's handful of trials dominate the result.
    """

    accuracies = []
    f1_scores = []
    held_out_true = []
    held_out_pred = []

    for train, test in folds:
        X_train, X_test = _standardize(X[train], X[test])
        y_pred = _fit_predict(spec, X_train, y[train], X_test)
        if pooled:
            held_out_true.append(y[test])
            held_out_pred.append(y_pred)
        else:
            accuracies.append(_accuracy(y[test], y_pred))
            f1_scores.append(_macro_f1(y[test], y_pred))

    if pooled:
        if not held_out_true:
            return 0.0, 0.0
        y_true = np.concatenate(held_out_true)
        y_all = np.concatenate(held_out_pred)
        return _accuracy(y_true, y_all), _macro_f1(y_true, y_all)

    if not accuracies:
        return 0.0, 0.0
    return float(np.mean(accuracies)), float(np.mean(f1_scores))


def evaluate_models(
    feature_table: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    include_optional_models: bool = True,
    random_state: int = 42,
    test_size: float = 0.30,
    cv_folds: int = 5,
    subject_col: str | None = "subject_id",
) -> pd.DataFrame:
    """Evaluate available classifiers and return a metrics table.

    Three evaluation regimes are reported side by side: a single stratified holdout,
    stratified k-fold, and leave-one-subject-out. The LOSO columns are the
    generalisation estimate; the others are optimistic because held-out trials share
    a participant with the training data.
    """

    X, y, feature_columns = _prepare_feature_matrix(
        feature_table,
        feature_columns=feature_columns,
    )
    train_idx, test_idx = _stratified_split(y, test_size=test_size, random_state=random_state)
    if test_idx.size == 0:
        raise ValueError("Not enough labelled rows to create a test split")

    X_train, X_test = _standardize(X[train_idx], X[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    specs = _native_model_specs()
    if include_optional_models:
        specs.extend(_optional_sklearn_model_specs(random_state=random_state))

    _, class_counts = np.unique(y, return_counts=True)
    usable_folds = int(min(cv_folds, class_counts.min()))
    usable_folds = max(2, usable_folds) if class_counts.min() >= 2 else 0
    cv_splits = (
        _stratified_folds(y, n_folds=usable_folds, random_state=random_state)
        if usable_folds >= 2
        else []
    )

    loo_splits: list[tuple[np.ndarray, np.ndarray]] = []
    n_loo_subjects = 0
    if subject_col is not None and subject_col in feature_table.columns:
        subjects = feature_table[subject_col].to_numpy()
        loo_splits = leave_one_subject_out_indices(subjects)
        n_loo_subjects = len(loo_splits)

    rows = []
    for spec in specs:
        y_pred = _fit_predict(spec, X_train, y_train, X_test)
        cv_accuracy, cv_macro_f1 = _evaluate_folds(spec, X, y, cv_splits, pooled=False)
        loo_accuracy, loo_macro_f1 = _evaluate_folds(spec, X, y, loo_splits, pooled=True)

        rows.append(
            {
                "model": spec.name,
                "n_rows": int(feature_table.shape[0]),
                "n_features": int(len(feature_columns)),
                "test_accuracy": round(_accuracy(y_test, y_pred), 4),
                "test_macro_f1": round(_macro_f1(y_test, y_pred), 4),
                "cv_accuracy": round(cv_accuracy, 4),
                "cv_macro_f1": round(cv_macro_f1, 4),
                "loso_accuracy": round(loo_accuracy, 4),
                "loso_macro_f1": round(loo_macro_f1, 4),
                "loso_folds": n_loo_subjects,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["loso_macro_f1", "test_macro_f1"], ascending=False)
        .reset_index(drop=True)
    )
