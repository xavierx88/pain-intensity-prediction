import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pain_intensity_prediction.models import (
    evaluate_models,
    leave_one_subject_out_indices,
)


def _toy_feature_table(n_subjects: int = 4, trials_per_level: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for subject in range(1, n_subjects + 1):
        # A per-subject offset that a leaky split can exploit but LOSO cannot.
        offset = subject * 3.0
        for level in range(5):
            for _ in range(trials_per_level):
                rows.append(
                    {
                        "subject_id": f"S{subject:03d}",
                        "trial_id": f"S{subject:03d}_P{level}",
                        "pain_level": level,
                        "signal_a": offset + level + rng.normal(0, 0.05),
                        "signal_b": rng.normal(0, 1.0),
                    }
                )
    return pd.DataFrame(rows)


class LeaveOneSubjectOutTests(unittest.TestCase):
    def test_every_subject_is_held_out_exactly_once(self):
        subjects = np.array(["A", "A", "B", "B", "C"])
        folds = leave_one_subject_out_indices(subjects)
        self.assertEqual(len(folds), 3)

        held_out = np.concatenate([test for _, test in folds])
        self.assertEqual(sorted(held_out.tolist()), [0, 1, 2, 3, 4])

    def test_no_test_subject_appears_in_train(self):
        subjects = np.array(["A", "A", "B", "B", "C", "C"])
        for train, test in leave_one_subject_out_indices(subjects):
            self.assertEqual(set(subjects[train]) & set(subjects[test]), set())

    def test_single_subject_dataset_yields_no_folds(self):
        folds = leave_one_subject_out_indices(np.array(["A", "A", "A"]))
        self.assertEqual(folds, [])

    def test_evaluate_models_reports_loso_columns(self):
        metrics = evaluate_models(
            _toy_feature_table(),
            include_optional_models=False,
            cv_folds=3,
        )
        for column in ("loso_accuracy", "loso_macro_f1", "loso_folds"):
            self.assertIn(column, metrics.columns)
        self.assertTrue((metrics["loso_folds"] == 4).all())

    def test_loso_is_no_more_optimistic_than_the_holdout(self):
        # The per-subject offset is only separable when the same subject is in
        # train and test, so LOSO must score at or below the leaky holdout.
        metrics = evaluate_models(
            _toy_feature_table(),
            include_optional_models=False,
            cv_folds=3,
        )
        best = metrics.sort_values("test_macro_f1", ascending=False).iloc[0]
        self.assertLessEqual(best["loso_macro_f1"], best["test_macro_f1"])

    def test_loso_disabled_when_subject_column_absent(self):
        table = _toy_feature_table().drop(columns=["subject_id"])
        metrics = evaluate_models(
            table,
            include_optional_models=False,
            cv_folds=3,
        )
        self.assertTrue((metrics["loso_folds"] == 0).all())
        self.assertTrue((metrics["loso_macro_f1"] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
