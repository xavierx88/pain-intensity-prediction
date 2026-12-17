from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pain_intensity_prediction.data import load_trials_from_manifest
from pain_intensity_prediction.features import extract_feature_table
from pain_intensity_prediction.models import evaluate_models, stratified_train_test_indices
from pain_intensity_prediction.selection import rank_features_by_f_score
from pain_intensity_prediction.synthetic import generate_synthetic_trials


def _benchmark_feature_sets(
    features: pd.DataFrame,
    *,
    include_optional_models: bool,
    random_state: int,
    selected_top_k: int = 31,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    full_metrics = evaluate_models(
        features,
        include_optional_models=include_optional_models,
        random_state=random_state,
    )
    full_metrics.insert(0, "feature_set", "all_features")

    # Rank on a stratified subset so the selected set is not chosen from the full
    # table; the LOSO benchmark in evaluate_models still scores out-of-subject.
    train_idx, _ = stratified_train_test_indices(
        features["pain_level"].to_numpy(),
        random_state=random_state,
    )
    ranking = rank_features_by_f_score(features.iloc[train_idx].reset_index(drop=True))
    selected_columns = ranking["feature"].head(selected_top_k).tolist()
    selected_metrics = evaluate_models(
        features,
        feature_columns=selected_columns,
        include_optional_models=include_optional_models,
        random_state=random_state,
    )
    selected_metrics.insert(0, "feature_set", f"top_{len(selected_columns)}_f_score")

    metrics = (
        pd.concat([full_metrics, selected_metrics], ignore_index=True)
        .sort_values(["test_macro_f1", "test_accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    return ranking, metrics


def _write_outputs(
    *,
    output_dir: Path,
    features: pd.DataFrame,
    ranking: pd.DataFrame,
    metrics: pd.DataFrame,
    source: str,
) -> dict[str, str | int | float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "demo_features.csv" if source == "synthetic" else output_dir / "features.csv"
    ranking_path = (
        output_dir / "demo_feature_ranking.csv"
        if source == "synthetic"
        else output_dir / "feature_ranking.csv"
    )
    metrics_path = output_dir / "demo_metrics.csv" if source == "synthetic" else output_dir / "metrics.csv"
    summary_path = output_dir / "demo_summary.json" if source == "synthetic" else output_dir / "summary.json"

    features.to_csv(features_path, index=False)
    ranking.to_csv(ranking_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    best = metrics.iloc[0].to_dict()
    summary = {
        "source": source,
        "n_trials": int(features.shape[0]),
        "n_subjects": int(features["subject_id"].nunique())
        if "subject_id" in features.columns
        else None,
        "n_features": int(best["n_features"]),
        "best_model": str(best["model"]),
        "best_loso_accuracy": float(best["loso_accuracy"]),
        "best_loso_macro_f1": float(best["loso_macro_f1"]),
        "best_test_accuracy": float(best["test_accuracy"]),
        "best_test_macro_f1": float(best["test_macro_f1"]),
        "optimism_gap_macro_f1": round(
            float(best["test_macro_f1"]) - float(best["loso_macro_f1"]), 4
        ),
        "features_path": str(features_path),
        "feature_ranking_path": str(ranking_path),
        "metrics_path": str(metrics_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def run_demo(
    output_dir: str | Path = "reports/demo",
    *,
    n_subjects: int = 18,
    trials_per_level: int = 2,
    duration_seconds: float = 8.0,
    random_state: int = 42,
    include_optional_models: bool = True,
) -> dict[str, str | int | float]:
    trials = generate_synthetic_trials(
        n_subjects=n_subjects,
        trials_per_level=trials_per_level,
        duration_seconds=duration_seconds,
        random_state=random_state,
    )
    features = extract_feature_table(trials)
    ranking, metrics = _benchmark_feature_sets(
        features,
        include_optional_models=include_optional_models,
        random_state=random_state,
    )
    return _write_outputs(
        output_dir=Path(output_dir),
        features=features,
        ranking=ranking,
        metrics=metrics,
        source="synthetic",
    )


def run_manifest(
    manifest_path: str | Path,
    output_dir: str | Path = "reports/biovid",
    *,
    limit: int | None = None,
    random_state: int = 42,
    include_optional_models: bool = True,
) -> dict[str, str | int | float]:
    trials = load_trials_from_manifest(manifest_path, limit=limit)
    features = extract_feature_table(trials)
    ranking, metrics = _benchmark_feature_sets(
        features,
        include_optional_models=include_optional_models,
        random_state=random_state,
    )
    return _write_outputs(
        output_dir=Path(output_dir),
        features=features,
        ranking=ranking,
        metrics=metrics,
        source="manifest",
    )
