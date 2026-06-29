from __future__ import annotations

import numpy as np


def as_float_array(signal: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(signal, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Signal is empty after removing non-finite values")
    return values


def zscore(signal: np.ndarray) -> np.ndarray:
    values = as_float_array(signal)
    scale = float(values.std())
    if scale == 0:
        return values - float(values.mean())
    return (values - float(values.mean())) / scale


def moving_average(signal: np.ndarray, window_samples: int) -> np.ndarray:
    values = as_float_array(signal)
    if window_samples <= 1:
        return values.copy()
    window_samples = min(int(window_samples), values.size)
    kernel = np.ones(window_samples, dtype=float) / window_samples
    return np.convolve(values, kernel, mode="same")


def detrend_linear(signal: np.ndarray) -> np.ndarray:
    values = as_float_array(signal)
    if values.size < 3:
        return values - float(values.mean())
    x = np.arange(values.size, dtype=float)
    slope, intercept = np.polyfit(x, values, deg=1)
    return values - (slope * x + intercept)


def preprocess_channel(
    channel: str,
    signal: np.ndarray,
    sampling_rate_hz: int,
) -> np.ndarray:
    """Apply lightweight channel-specific preprocessing."""

    values = as_float_array(signal)

    if channel == "eda":
        smoothed = moving_average(values, max(3, int(0.25 * sampling_rate_hz)))
        return zscore(detrend_linear(smoothed))

    if channel == "ecg":
        smoothed = moving_average(values, max(3, int(0.015 * sampling_rate_hz)))
        return zscore(detrend_linear(smoothed))

    if channel.startswith("emg"):
        return zscore(detrend_linear(values))

    return zscore(detrend_linear(values))
