# Pain Intensity Prediction from Multimodal Physiological Signals

This repository contains a reproducible research pipeline for classifying pain
intensity from physiological signals. The project is based on a Master of Data
Science capstone study using the BioVid Heat Pain Database, with a focus on
ECG, EDA/GSR, and EMG signal processing, feature extraction, feature selection,
and conventional machine learning model comparison.

The BioVid dataset is access-controlled and is not redistributed here. To make
the project easy to inspect and run, the repository includes a synthetic signal
demo that follows the same processing shape as the original work.

## Project Highlights

- Multimodal physiological signal pipeline for ECG, EDA/GSR, and EMG channels.
- Public-safe synthetic data generator for quick end-to-end testing.
- Feature extraction for time-domain, frequency-domain, ECG rhythm, EDA
  response, EMG activity, and Haar-style wavelet energy features.
- Training-split feature ranking and top-31 selected-feature benchmark path.
- Three evaluation regimes per model: stratified holdout, stratified k-fold, and
  leave-one-subject-out, with the optimism gap between them reported explicitly.
- Reference artefacts for the original 27-feature backward-selected report
  result.
- Native baseline classifiers that run with only NumPy and pandas.
- Optional scikit-learn benchmark models for fuller comparisons.
- Manifest-based loader for restricted local BioVid-style signal files.
- Tests and documentation suitable for a portfolio or research application.

## Repository Structure

```text
.
├── data/                         # Local data folders, excluded from git
├── docs/                         # Dataset, methodology, and model notes
├── reports/                      # Local generated outputs, excluded from git
├── scripts/                      # Command-line helpers
├── src/pain_intensity_prediction # Reusable project package
└── tests/                        # Smoke and feature extraction tests
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
python scripts/run_demo.py --output reports/demo
python -m unittest discover -s tests
```

If scikit-learn is available, the demo automatically adds the optional
Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting, Naive
Bayes, KNN, and SVM benchmark models.

## Run Without Installing

```powershell
$env:PYTHONPATH = "src"
python scripts/run_demo.py --output reports/demo
python -m unittest discover -s tests
```

The demo writes:

- `reports/demo/demo_features.csv`
- `reports/demo/demo_feature_ranking.csv`
- `reports/demo/demo_metrics.csv`
- `reports/demo/demo_summary.json`

## Evaluation Regimes

Every model is scored three ways, and the metrics table carries all three:

| Columns | Split | Interpretation |
| --- | --- | --- |
| `test_*` | Stratified holdout | Reproduces the original capstone protocol |
| `cv_*` | Stratified k-fold | Same protocol, less split variance |
| `loso_*` | Leave-one-subject-out | Generalisation to an unseen participant |

Because BioVid records several trials per participant, a random split puts same-
subject trials in both train and test, and physiological signals carry a strong
per-person fingerprint. The LOSO columns are therefore the headline numbers; the
`optimism_gap_macro_f1` field in `summary.json` reports how much the leaky protocol
flattered the top model. See
[docs/evaluation_protocol.md](docs/evaluation_protocol.md) for the full reasoning
and for what the synthetic demo can and cannot show.

## Working With Restricted Data

Create a manifest template:

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_biovid_manifest.py data/raw/biovid_manifest.csv
```

Then populate the generated CSV with local paths to signal files. Supported
signal file formats are `.npy`, `.csv`, and `.txt`. The required channels are:

- `ecg`
- `eda`
- `emg_trapezius`
- `emg_corrugator`
- `emg_zygomaticus`

Run the manifest pipeline:

```powershell
$env:PYTHONPATH = "src"
python -m pain_intensity_prediction.cli manifest data/raw/biovid_manifest.csv --output reports/biovid
```

## License

This project is licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).
Commercial use is not permitted without separate written permission from the
copyright holder.

## Research Context

The original capstone study evaluated pain intensity prediction using
physiological signals from the BioVid Heat Pain Database. The report described
512 Hz signal data, ECG R-peak/QRS-style processing, Butterworth-style
filtering, FFT and wavelet transformations, 114 extracted features, feature
selection down to 27-31 predictors, and comparison of KNN, Decision Tree,
Bagging, Random Forest, AdaBoost, Gradient Boosting, Naive Bayes, and SVM
classifiers.

The report selected Gradient Boosting on the 27-feature backward-selected set as
the main conventional model, with 30.33% validation accuracy and a 0.3080 F1
score. The overall accuracy remained limited, so this project frames
conventional feature-based modelling as a baseline and motivates future work on
stronger time-series representation learning, better feature selection, and
deployment robustness for wearable physiological monitoring. See
`docs/original_report_alignment.md` for the source-aligned feature and metrics
summary.

## Important Notes

- This repository does not include BioVid data or derived private records.
- Synthetic demo results are for engineering validation only.
- Real-data conclusions should be reported only after running the pipeline on
  the authorised dataset with documented preprocessing and split rules.
