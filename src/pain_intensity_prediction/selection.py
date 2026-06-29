from __future__ import annotations

import numpy as np
import pandas as pd

from pain_intensity_prediction.config import METADATA_COLUMNS


def _candidate_feature_columns(
    feature_table: pd.DataFrame,
    *,
    target_col: str = "pain_level",
) -> list[str]:
    excluded = set(METADATA_COLUMNS) | {target_col}
    return [
        column
        for column in feature_table.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(feature_table[column])
    ]


def rank_features_by_f_score(
    feature_table: pd.DataFrame,
    *,
    target_col: str = "pain_level",
) -> pd.DataFrame:
    """Rank numeric features with a one-way ANOVA-style F statistic."""

    feature_columns = _candidate_feature_columns(feature_table, target_col=target_col)
    if not feature_columns:
        raise ValueError("No numeric feature columns available for ranking")

    y = feature_table[target_col].to_numpy()
    labels = np.unique(y)
    rows = []
    for column in feature_columns:
        values = (
            feature_table[column]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        overall_mean = float(values.mean())
        ss_between = 0.0
        ss_within = 0.0
        for label in labels:
            group = values[y == label]
            if group.size == 0:
                continue
            group_mean = float(group.mean())
            ss_between += group.size * (group_mean - overall_mean) ** 2
            ss_within += float(np.sum((group - group_mean) ** 2))

        df_between = max(1, labels.size - 1)
        df_within = max(1, values.size - labels.size)
        f_score = (ss_between / df_between) / max(ss_within / df_within, 1e-12)
        rows.append(
            {
                "feature": column,
                "f_score": round(float(f_score), 6),
                "missing_fraction": round(float(feature_table[column].isna().mean()), 6),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["f_score", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def select_top_feature_table(
    feature_table: pd.DataFrame,
    ranking: pd.DataFrame,
    *,
    top_k: int = 31,
) -> pd.DataFrame:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    selected = ranking["feature"].head(top_k).tolist()
    metadata = [column for column in METADATA_COLUMNS if column in feature_table.columns]
    return feature_table[metadata + selected].copy()
