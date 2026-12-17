# Methodology

## Objective

The objective is to classify pain intensity from multimodal physiological
signals using a reproducible feature-based machine learning pipeline.

## Pipeline

1. Load trial-level ECG, EDA/GSR, and EMG signal segments.
2. Apply channel-specific preprocessing.
3. Extract interpretable features from each channel.
4. Build a trial-level feature table.
5. Rank numeric features on the training split with a one-way F-statistic filter.
6. Compare all-feature and top-31 selected-feature model runs.
7. Evaluate under three regimes: a single stratified holdout, stratified k-fold,
   and leave-one-subject-out.
8. Benchmark baseline and conventional classifiers.
9. Save feature tables, ranking tables, metrics, and experiment summaries.

## Evaluation Regimes

`evaluate_models` reports three numbers per model rather than one, because they
answer different questions:

| Columns | Split | What it measures |
|---|---|---|
| `test_accuracy`, `test_macro_f1` | Single stratified holdout | Reproducibility of one fixed split |
| `cv_accuracy`, `cv_macro_f1` | Stratified k-fold, averaged per fold | Variance reduction over the same leaky regime |
| `loso_accuracy`, `loso_macro_f1` | Leave-one-subject-out, pooled | **Generalisation to an unseen participant** |

The first two are optimistic whenever repeated trials come from the same
participant: a held-out trial usually has a same-subject twin in training, and
per-participant offsets in ECG heart rate, EDA tonic level, and EMG amplitude are
large enough to identify the twin. LOSO removes that shortcut by construction.

LOSO scores the **pooled** set of held-out predictions rather than averaging
per-fold scores. With one subject per fold, a fold holds only a handful of trials,
so per-fold macro-F1 is dominated by whether that subject happened to contain every
class. Pooling gives every trial equal weight.

`summary.json` additionally reports `optimism_gap_macro_f1`, the difference between
the leaky holdout and the subject-independent score for the top-ranked model. Rows
are sorted by `loso_macro_f1` first, so the headline model is the one that transfers,
not the one that memorised the participants.

See [evaluation_protocol.md](./evaluation_protocol.md) for the reasoning and the
limits of the synthetic demo.

## Feature Families

The current implementation extracts:

- Basic time-domain statistics: mean, standard deviation, median, IQR, RMS,
  skewness, kurtosis, and zero-crossing rate.
- Frequency-domain FFT band-power features.
- Haar-style wavelet energy features.
- ECG rhythm features based on approximate R-peak detection and RR intervals.
- EDA response features based on derivative activity and phasic peaks.
- EMG activity features including waveform length, mean absolute value, and
  burst-rate proxies.

## Model Families

The lightweight pipeline includes native implementations of:

- Majority-class baseline
- Nearest centroid
- K-nearest neighbours
- Gaussian naive Bayes

When scikit-learn is installed, the pipeline also benchmarks:

- Decision Tree
- Bagging
- Random Forest
- AdaBoost
- Gradient Boosting
- KNN
- Naive Bayes
- SVM

## Relation To The Original Report

The original report described 114 extracted features, forward selection,
backward selection, PCA, attempted ABC analysis, and a final selected feature
set of 27 predictors without age/gender or 31 predictors with age/gender.
Gradient Boosting on the 27-feature backward-selected set was identified as the
main conventional classifier, with 30.33% validation accuracy and a 0.3080 F1
score. Low overall accuracy motivated deeper representation learning and
stronger real-world validation as future work.

This repository preserves the same engineering structure and makes it runnable
without redistributing restricted data.
