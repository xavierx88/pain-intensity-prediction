# Portfolio Summary

## Short Description

Built a reproducible machine learning pipeline for pain intensity prediction
from multimodal physiological signals, including ECG, EDA/GSR, and EMG streams.
The project demonstrates biosignal preprocessing, feature extraction, feature
selection framing, and conventional classifier benchmarking while respecting
restricted dataset access.

## Technical Summary

- Implemented trial-level loading for ECG, EDA/GSR, and three EMG channels.
- Added a synthetic signal generator so the project can be run publicly without
  redistributing restricted BioVid data.
- Extracted time-domain, frequency-domain, ECG rhythm, EDA response, EMG
  activity, and Haar-style wavelet energy features.
- Benchmarked native baseline models and optional scikit-learn classifiers.
- Documented dataset constraints, model limitations, and appropriate use.

## Future Work

- Re-run the full benchmark on authorised BioVid data with fixed participant
  split rules.
- Add nested cross-validation and formal feature-selection experiments.
- Compare feature-based models with compact time-series deep learning models.
- Evaluate robustness across participants, sessions, and sensor noise profiles.
