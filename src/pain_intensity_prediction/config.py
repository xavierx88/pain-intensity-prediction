from pathlib import Path


DEFAULT_SAMPLING_RATE_HZ = 512

SIGNAL_CHANNELS = (
    "ecg",
    "eda",
    "emg_trapezius",
    "emg_corrugator",
    "emg_zygomaticus",
)

PAIN_LEVELS = (0, 1, 2, 3, 4)

METADATA_COLUMNS = (
    "subject_id",
    "trial_id",
    "pain_level",
    "sampling_rate_hz",
    "segment_duration_s",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
