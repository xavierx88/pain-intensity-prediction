# Dataset Notes

## Source Dataset

The research project is based on the BioVid Heat Pain Database, a multimodal
physiological dataset used for pain recognition and pain intensity analysis.
The source dataset is not included in this repository because access is
restricted.

## Signals

The project expects five signal channels for each trial:

- ECG
- EDA/GSR
- EMG trapezius
- EMG corrugator
- EMG zygomaticus

The original report worked with 512 Hz signal data and labelled pain intensity
levels. The report described 90 total participants, with filtered Part A and
Part B subsets containing 87 and 86 participants respectively.

## Manifest Schema

Use `scripts/prepare_biovid_manifest.py` to create a template. The manifest
uses one row per labelled trial segment:

```text
subject_id,trial_id,pain_level,sampling_rate_hz,ecg_path,eda_path,emg_trapezius_path,emg_corrugator_path,emg_zygomaticus_path
```

Paths may be absolute or relative to the manifest file. Supported signal files
are `.npy`, `.csv`, and `.txt`.

## Public Demo Data

The synthetic generator in `src/pain_intensity_prediction/synthetic.py` creates
ECG-like pulse trains, EDA-like tonic/phasic responses, and EMG-like activity
signals. This data is intended only to validate the project pipeline and should
not be interpreted as biomedical evidence.
