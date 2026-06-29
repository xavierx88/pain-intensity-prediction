import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pain_intensity_prediction.pipeline import run_demo


class PipelineTests(unittest.TestCase):
    def test_demo_pipeline_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_demo(
                output_dir=tmp,
                n_subjects=3,
                trials_per_level=1,
                duration_seconds=3.0,
                random_state=21,
                include_optional_models=False,
            )

            features_path = Path(summary["features_path"])
            ranking_path = Path(summary["feature_ranking_path"])
            metrics_path = Path(summary["metrics_path"])
            summary_path = Path(summary["summary_path"])

            self.assertTrue(features_path.exists())
            self.assertTrue(ranking_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(summary_path.exists())

            metrics = pd.read_csv(metrics_path)
            self.assertGreaterEqual(len(metrics), 4)
            self.assertIn("test_macro_f1", metrics.columns)


if __name__ == "__main__":
    unittest.main()
