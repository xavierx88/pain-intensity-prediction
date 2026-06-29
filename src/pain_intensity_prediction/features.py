from __future__ import annotations

import numpy as np
import pandas as pd

from pain_intensity_prediction.config import SIGNAL_CHANNELS
from pain_intensity_prediction.data import BiosignalTrial
from pain_intensity_prediction.preprocessing import as_float_array, preprocess_channel


EPSILON = 1e-12


def _safe_float(value: float | np.floating) -> float:
    return float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))


def _zero_crossing_rate(values: np.ndarray) -> float:
    centered = values - float(values.mean())
    crossings = np.where(np.diff(np.signbit(centered)))[0]
    return float(crossings.size / max(1, values.size - 1))


def _stats_features(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = as_float_array(values)
    mean = float(values.mean())
    std = float(values.std())
    centered = values - mean
    q75, q25 = np.percentile(values, [75, 25])
    if std > 0:
        skew = float(np.mean(centered**3) / (std**3))
        kurtosis = float(np.mean(centered**4) / (std**4))
    else:
        skew = 0.0
        kurtosis = 0.0

    return {
        f"{prefix}_mean": _safe_float(mean),
        f"{prefix}_std": _safe_float(std),
        f"{prefix}_median": _safe_float(np.median(values)),
        f"{prefix}_min": _safe_float(values.min()),
        f"{prefix}_max": _safe_float(values.max()),
        f"{prefix}_iqr": _safe_float(q75 - q25),
        f"{prefix}_rms": _safe_float(np.sqrt(np.mean(values**2))),
        f"{prefix}_mad": _safe_float(np.mean(np.abs(values - mean))),
        f"{prefix}_skew": _safe_float(skew),
        f"{prefix}_kurtosis": _safe_float(kurtosis),
        f"{prefix}_zero_crossing_rate": _safe_float(_zero_crossing_rate(values)),
    }


def _spectral_features(
    prefix: str,
    values: np.ndarray,
    sampling_rate_hz: int,
) -> dict[str, float]:
    values = as_float_array(values)
    if values.size < 4:
        return {
            f"{prefix}_spectral_centroid_hz": 0.0,
            f"{prefix}_bandpower_0_4_hz": 0.0,
            f"{prefix}_bandpower_4_15_hz": 0.0,
            f"{prefix}_bandpower_15_40_hz": 0.0,
            f"{prefix}_bandpower_40_100_hz": 0.0,
        }

    windowed = (values - values.mean()) * np.hanning(values.size)
    freqs = np.fft.rfftfreq(values.size, d=1.0 / sampling_rate_hz)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    total_power = float(power.sum() + EPSILON)

    features = {
        f"{prefix}_spectral_centroid_hz": _safe_float(
            float(np.sum(freqs * power) / total_power)
        )
    }
    bands = {
        "0_4": (0.0, 4.0),
        "4_15": (4.0, 15.0),
        "15_40": (15.0, 40.0),
        "40_100": (40.0, min(100.0, sampling_rate_hz / 2.0)),
    }
    for name, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs < high)
        features[f"{prefix}_bandpower_{name}_hz"] = _safe_float(
            float(power[mask].sum() / total_power)
        )
    return features


def _haar_wavelet_energy_features(prefix: str, values: np.ndarray, levels: int = 3) -> dict[str, float]:
    values = as_float_array(values)
    current = values.copy()
    total_energy = float(np.sum(current**2) + EPSILON)
    features: dict[str, float] = {}

    for level in range(1, levels + 1):
        if current.size < 2:
            features[f"{prefix}_haar_detail_l{level}_energy"] = 0.0
            continue
        if current.size % 2 == 1:
            current = current[:-1]
        approx = (current[0::2] + current[1::2]) / np.sqrt(2.0)
        detail = (current[0::2] - current[1::2]) / np.sqrt(2.0)
        features[f"{prefix}_haar_detail_l{level}_energy"] = _safe_float(
            float(np.sum(detail**2) / total_energy)
        )
        current = approx

    features[f"{prefix}_haar_approx_energy"] = _safe_float(
        float(np.sum(current**2) / total_energy)
    )
    return features


def detect_ecg_r_peaks(
    ecg_signal: np.ndarray,
    sampling_rate_hz: int,
    *,
    threshold_quantile: float = 0.88,
) -> np.ndarray:
    """Approximate R-peak detector for feature extraction."""

    values = preprocess_channel("ecg", ecg_signal, sampling_rate_hz)
    if values.size < 3:
        return np.array([], dtype=int)

    threshold = max(0.8, float(np.quantile(values, threshold_quantile)))
    candidates = np.where(
        (values[1:-1] > values[:-2])
        & (values[1:-1] >= values[2:])
        & (values[1:-1] > threshold)
    )[0] + 1
    if candidates.size == 0:
        return np.array([], dtype=int)

    min_distance = max(1, int(0.3 * sampling_rate_hz))
    ordered = candidates[np.argsort(values[candidates])[::-1]]
    selected: list[int] = []
    for candidate in ordered:
        if all(abs(candidate - existing) >= min_distance for existing in selected):
            selected.append(int(candidate))

    return np.array(sorted(selected), dtype=int)


def _ecg_features(signal: np.ndarray, sampling_rate_hz: int) -> dict[str, float]:
    processed = preprocess_channel("ecg", signal, sampling_rate_hz)
    features = {}
    features.update(_stats_features("ecg", processed))
    features.update(_spectral_features("ecg", processed, sampling_rate_hz))
    features.update(_haar_wavelet_energy_features("ecg", processed))

    peaks = detect_ecg_r_peaks(signal, sampling_rate_hz)
    duration_minutes = processed.size / sampling_rate_hz / 60.0
    rr_intervals = np.diff(peaks) / sampling_rate_hz if peaks.size >= 2 else np.array([])
    heart_rates = 60.0 / rr_intervals if rr_intervals.size else np.array([])

    features.update(
        {
            "ecg_r_peak_count": _safe_float(peaks.size),
            "ecg_r_peak_rate_per_min": _safe_float(peaks.size / max(duration_minutes, EPSILON)),
            "ecg_rr_mean_s": _safe_float(rr_intervals.mean() if rr_intervals.size else 0.0),
            "ecg_rr_std_s": _safe_float(rr_intervals.std() if rr_intervals.size else 0.0),
            "ecg_hr_mean_bpm": _safe_float(heart_rates.mean() if heart_rates.size else 0.0),
            "ecg_hr_std_bpm": _safe_float(heart_rates.std() if heart_rates.size else 0.0),
            "ecg_rmssd_ms": _safe_float(
                np.sqrt(np.mean(np.diff(rr_intervals) ** 2)) * 1000.0
                if rr_intervals.size > 1
                else 0.0
            ),
        }
    )
    return features


def _eda_features(signal: np.ndarray, sampling_rate_hz: int) -> dict[str, float]:
    raw = as_float_array(signal)
    processed = preprocess_channel("eda", raw, sampling_rate_hz)
    derivative = np.diff(processed)
    threshold = float(np.quantile(processed, 0.9))
    peaks = np.where(
        (processed[1:-1] > processed[:-2])
        & (processed[1:-1] >= processed[2:])
        & (processed[1:-1] > threshold)
    )[0]

    features = {}
    features.update(_stats_features("eda", processed))
    features.update(_spectral_features("eda", processed, sampling_rate_hz))
    features.update(_haar_wavelet_energy_features("eda", processed))
    features.update(
        {
            "eda_raw_mean": _safe_float(raw.mean()),
            "eda_raw_slope": _safe_float((raw[-1] - raw[0]) / max(1, raw.size - 1)),
            "eda_derivative_mean_abs": _safe_float(np.mean(np.abs(derivative)) if derivative.size else 0.0),
            "eda_phasic_peak_count": _safe_float(peaks.size),
        }
    )
    return features


def _emg_features(channel: str, signal: np.ndarray, sampling_rate_hz: int) -> dict[str, float]:
    processed = preprocess_channel(channel, signal, sampling_rate_hz)
    rectified = np.abs(processed)
    differences = np.diff(processed)
    burst_threshold = float(np.quantile(rectified, 0.85))
    burst_rate = float(np.mean(rectified > burst_threshold))

    prefix = channel
    features = {}
    features.update(_stats_features(prefix, processed))
    features.update(_spectral_features(prefix, processed, sampling_rate_hz))
    features.update(_haar_wavelet_energy_features(prefix, processed))
    features.update(
        {
            f"{prefix}_mean_absolute_value": _safe_float(rectified.mean()),
            f"{prefix}_waveform_length": _safe_float(np.sum(np.abs(differences))),
            f"{prefix}_slope_change_rate": _safe_float(_zero_crossing_rate(differences) if differences.size else 0.0),
            f"{prefix}_burst_rate": _safe_float(burst_rate),
        }
    )
    return features


def extract_trial_features(trial: BiosignalTrial) -> dict[str, float | int | str]:
    trial.validate()
    first_signal = as_float_array(trial.signals[SIGNAL_CHANNELS[0]])
    features: dict[str, float | int | str] = {
        "subject_id": trial.subject_id,
        "trial_id": trial.trial_id,
        "pain_level": int(trial.pain_level),
        "sampling_rate_hz": int(trial.sampling_rate_hz),
        "segment_duration_s": _safe_float(first_signal.size / trial.sampling_rate_hz),
    }

    features.update(_ecg_features(trial.signals["ecg"], trial.sampling_rate_hz))
    features.update(_eda_features(trial.signals["eda"], trial.sampling_rate_hz))

    for channel in ("emg_trapezius", "emg_corrugator", "emg_zygomaticus"):
        features.update(_emg_features(channel, trial.signals[channel], trial.sampling_rate_hz))

    return features


def extract_feature_table(trials: list[BiosignalTrial]) -> pd.DataFrame:
    if not trials:
        raise ValueError("No trials provided")
    return pd.DataFrame([extract_trial_features(trial) for trial in trials])
