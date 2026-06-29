from __future__ import annotations

import numpy as np

from pain_intensity_prediction.config import DEFAULT_SAMPLING_RATE_HZ, PAIN_LEVELS
from pain_intensity_prediction.data import BiosignalTrial


def _gaussian_pulses(
    time: np.ndarray,
    centers: np.ndarray,
    *,
    width: float,
    amplitude: float,
) -> np.ndarray:
    signal = np.zeros_like(time)
    for center in centers:
        signal += amplitude * np.exp(-0.5 * ((time - center) / width) ** 2)
    return signal


def _make_ecg(
    time: np.ndarray,
    sampling_rate_hz: int,
    pain_level: int,
    subject_offset: float,
    rng: np.random.Generator,
) -> np.ndarray:
    heart_rate_bpm = 68 + subject_offset + 7.5 * pain_level + rng.normal(0, 1.5)
    rr_interval = 60.0 / max(45.0, heart_rate_bpm)
    first_peak = 0.35 + rng.uniform(-0.05, 0.05)
    peaks = np.arange(first_peak, time[-1], rr_interval)
    jitter = rng.normal(0, 0.015, size=peaks.size)
    peaks = peaks + jitter

    qrs = _gaussian_pulses(time, peaks, width=0.018, amplitude=1.3 + 0.05 * pain_level)
    t_wave = _gaussian_pulses(time, peaks + 0.22, width=0.055, amplitude=0.22)
    baseline = 0.04 * np.sin(2 * np.pi * 0.33 * time)
    noise = rng.normal(0, 0.045 + 0.006 * pain_level, size=time.size)
    return baseline + qrs + t_wave + noise


def _make_eda(
    time: np.ndarray,
    pain_level: int,
    subject_offset: float,
    rng: np.random.Generator,
) -> np.ndarray:
    tonic = 0.55 + 0.03 * subject_offset + 0.09 * pain_level
    slow_drift = 0.03 * np.sin(2 * np.pi * 0.05 * time + rng.uniform(0, np.pi))
    response_start = 1.0 + rng.uniform(-0.2, 0.35)
    response = np.maximum(time - response_start, 0)
    phasic = (0.12 + 0.08 * pain_level) * response * np.exp(-response / 1.8)
    noise = rng.normal(0, 0.015, size=time.size)
    return tonic + slow_drift + phasic + noise


def _make_emg(
    time: np.ndarray,
    pain_level: int,
    rng: np.random.Generator,
    *,
    base_frequency: float,
    channel_gain: float,
) -> np.ndarray:
    amplitude = channel_gain * (0.18 + 0.075 * pain_level)
    carrier = (
        np.sin(2 * np.pi * base_frequency * time + rng.uniform(0, 2 * np.pi))
        + 0.35 * np.sin(2 * np.pi * (base_frequency * 1.8) * time)
    )
    envelope = 1.0 + 0.25 * np.sin(2 * np.pi * 0.65 * time + rng.uniform(0, np.pi))
    bursts = rng.normal(0, 0.08 + 0.02 * pain_level, size=time.size)
    return amplitude * envelope * carrier + bursts


def generate_synthetic_trials(
    *,
    n_subjects: int = 18,
    trials_per_level: int = 2,
    duration_seconds: float = 8.0,
    sampling_rate_hz: int = DEFAULT_SAMPLING_RATE_HZ,
    random_state: int = 42,
) -> list[BiosignalTrial]:
    """Create a public-safe synthetic dataset with BioVid-like structure."""

    if n_subjects < 1:
        raise ValueError("n_subjects must be at least 1")
    if trials_per_level < 1:
        raise ValueError("trials_per_level must be at least 1")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")

    rng = np.random.default_rng(random_state)
    n_samples = int(round(duration_seconds * sampling_rate_hz))
    time = np.arange(n_samples, dtype=float) / sampling_rate_hz

    trials: list[BiosignalTrial] = []
    for subject_idx in range(1, n_subjects + 1):
        subject_id = f"S{subject_idx:03d}"
        subject_offset = float(rng.normal(0, 4.0))
        channel_gain = float(np.clip(rng.normal(1.0, 0.12), 0.75, 1.35))

        for pain_level in PAIN_LEVELS:
            for repeat_idx in range(1, trials_per_level + 1):
                trial_id = f"{subject_id}_P{pain_level}_T{repeat_idx:02d}"
                signals = {
                    "ecg": _make_ecg(
                        time,
                        sampling_rate_hz,
                        pain_level,
                        subject_offset,
                        rng,
                    ),
                    "eda": _make_eda(time, pain_level, subject_offset, rng),
                    "emg_trapezius": _make_emg(
                        time,
                        pain_level,
                        rng,
                        base_frequency=38.0,
                        channel_gain=channel_gain,
                    ),
                    "emg_corrugator": _make_emg(
                        time,
                        pain_level,
                        rng,
                        base_frequency=52.0,
                        channel_gain=channel_gain * 1.12,
                    ),
                    "emg_zygomaticus": _make_emg(
                        time,
                        pain_level,
                        rng,
                        base_frequency=67.0,
                        channel_gain=channel_gain * 0.92,
                    ),
                }
                trial = BiosignalTrial(
                    subject_id=subject_id,
                    trial_id=trial_id,
                    pain_level=int(pain_level),
                    sampling_rate_hz=sampling_rate_hz,
                    signals=signals,
                )
                trial.validate()
                trials.append(trial)

    return trials
