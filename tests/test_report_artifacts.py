import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pain_intensity_prediction.report_artifacts import (
    ORIGINAL_BACKWARD_SELECTION_FEATURES,
    backward_feature_counts_by_signal,
    best_original_result,
)


class OriginalReportArtifactTests(unittest.TestCase):
    def test_backward_feature_set_matches_report_count(self):
        self.assertEqual(len(ORIGINAL_BACKWARD_SELECTION_FEATURES), 27)

    def test_backward_feature_counts_match_report_distribution(self):
        self.assertEqual(
            backward_feature_counts_by_signal(),
            {
                "ecg": 11,
                "eda": 2,
                "emg_corrugator": 5,
                "emg_trapezius": 3,
                "emg_zygomaticus": 6,
            },
        )

    def test_best_original_result_is_gradient_boosting(self):
        result = best_original_result()
        self.assertEqual(result["model"], "Gradient Boosting")
        self.assertEqual(result["feature_set"], "backward_selection")
        self.assertEqual(result["validation_accuracy"], 0.3033)
        self.assertEqual(result["f1_score"], 0.3080)


if __name__ == "__main__":
    unittest.main()
