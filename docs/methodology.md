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
7. Split data with class stratification.
8. Benchmark baseline and conventional classifiers.
9. Save feature tables, ranking tables, metrics, and experiment summaries.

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
