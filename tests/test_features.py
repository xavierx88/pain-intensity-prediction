import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pain_intensity_prediction.features import detect_ecg_r_peaks, extract_feature_table
from pain_intensity_prediction.synthetic import generate_synthetic_trials


class FeatureExtractionTests(unittest.TestCase):
    def test_feature_table_contains_expected_columns(self):
        trials = generate_synthetic_trials(
            n_subjects=2,
            trials_per_level=1,
            duration_seconds=3.0,
            random_state=7,
        )
        table = extract_feature_table(trials)

        self.assertEqual(len(table), 10)
        for column in [
            "subject_id",
            "trial_id",
            "pain_level",
            "ecg_hr_mean_bpm",
            "eda_phasic_peak_count",
            "emg_trapezius_waveform_length",
        ]:
            self.assertIn(column, table.columns)

        numeric = table.select_dtypes(include=["number"])
        self.assertFalse(numeric.isna().any().any())

    def test_ecg_peak_detector_finds_synthetic_peaks(self):
        trial = generate_synthetic_trials(
            n_subjects=1,
            trials_per_level=1,
            duration_seconds=5.0,
            random_state=11,
        )[0]
        peaks = detect_ecg_r_peaks(trial.signals["ecg"], trial.sampling_rate_hz)
        self.assertGreaterEqual(len(peaks), 4)


if __name__ == "__main__":
    unittest.main()
