# Original Report Alignment

This project is aligned with the original capstone report, "The Pain Intensity
Prediction Using Biophysiological Data." The source dataset and local processed
tables are not redistributed.

## Dataset Basis

- Dataset: BioVid Heat Pain Database.
- Signals: ECG, EDA/GSR, EMG trapezius, EMG corrugator, and EMG zygomaticus.
- Sampling rate used in the report: 512 Hz.
- The report describes 90 total participants, with filtered Part A and Part B
  subsets containing 87 and 86 participants respectively.
- Part B was used for supervised pain intensity prediction.

## Original Feature Extraction

The original feature table contained 114 predictors:

- 34 ECG features.
- 20 EDA/GSR features.
- 20 EMG trapezius features.
- 20 EMG corrugator features.
- 20 EMG zygomaticus features.

Feature families included amplitude statistics, first- and second-difference
features, entropy features, frequency features, zero-crossing features, ECG RR
interval and heart-rate-variability features, FFT-based review, and
wavelet/delineation work.

## Original Feature Selection

The report compared forward selection, backward selection, PCA, and attempted
ABC analysis. Backward selection was chosen as the most useful conventional
feature-selection route because it reduced the feature table while keeping the
best reported model performance.

Backward selection reduced the original 114 predictors to:

- 27 features without age and gender.
- 31 features with age and gender.

The 27-feature no-demographic set is available in
`pain_intensity_prediction.report_artifacts.ORIGINAL_BACKWARD_SELECTION_FEATURES`.
Its source distribution is:

- ECG: 11 features.
- EDA/GSR: 2 features.
- EMG trapezius: 3 features.
- EMG corrugator: 5 features.
- EMG zygomaticus: 6 features.

## Original Model Results

For the 27-feature backward-selected set, the report selected Gradient Boosting
as the best conventional classifier:

| Feature set | Model | Validation accuracy | F1 score |
| --- | --- | ---: | ---: |
| Backward selection | Gradient Boosting | 30.33% | 0.3080 |
| Backward selection | AdaBoost | 27.86% | 0.2807 |
| Backward selection | Bagging | 26.65% | 0.2766 |
| Backward selection | Random Forest | 26.19% | 0.2723 |
| Backward selection | Decision Tree | 26.56% | 0.2672 |
| Backward selection | KNN | 22.56% | 0.2318 |
| Backward selection | Naive Bayes | 23.26% | 0.2020 |
| Backward selection | SVM | 19.63% | 0.1724 |

The report also found that adding age and gender improved the strongest
validation accuracy slightly:

| Feature set | Model | Validation accuracy | F1 score |
| --- | --- | ---: | ---: |
| Backward selection with age/gender | Gradient Boosting | 30.65% | 0.3067 |
| Backward selection with age/gender | Random Forest | 30.09% | 0.3043 |

The report still treated the 27-feature no-demographic Gradient Boosting result
as the main solution because it was parsimonious and avoided demographic
predictors.

## Public Repository Scope

This repository does not include the BioVid files, local generated feature
tables, participant media, or private processed signal tables. The included
synthetic demo exists to validate the engineering pipeline and should not be
treated as a biomedical result.
