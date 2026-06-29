from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from pain_intensity_prediction.config import DEFAULT_SAMPLING_RATE_HZ, SIGNAL_CHANNELS


@dataclass(frozen=True)
class BiosignalTrial:
    """One labelled multimodal physiological signal segment."""

    subject_id: str
    trial_id: str
    pain_level: int
    sampling_rate_hz: int
    signals: Mapping[str, np.ndarray]

    def validate(self) -> None:
        missing = [channel for channel in SIGNAL_CHANNELS if channel not in self.signals]
        if missing:
            raise ValueError(f"Missing required signal channels: {', '.join(missing)}")

        lengths = {
            channel: np.asarray(self.signals[channel]).reshape(-1).size
            for channel in SIGNAL_CHANNELS
        }
        if any(length == 0 for length in lengths.values()):
            empty = [channel for channel, length in lengths.items() if length == 0]
            raise ValueError(f"Empty signal channels: {', '.join(empty)}")

        if len(set(lengths.values())) != 1:
            raise ValueError(f"Signal channels have inconsistent lengths: {lengths}")

        if self.sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be positive")


def load_signal_file(path: str | Path) -> np.ndarray:
    """Load a one-dimensional signal from .npy, .csv, or .txt."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".npy":
        values = np.load(path)
    else:
        try:
            values = np.loadtxt(path, delimiter=",")
        except ValueError:
            frame = pd.read_csv(path)
            numeric = frame.select_dtypes(include=["number"])
            if numeric.empty:
                raise ValueError(f"No numeric signal columns found in {path}") from None
            values = numeric.iloc[:, -1].to_numpy()

    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values
    if 1 in values.shape:
        return values.reshape(-1)
    return values[:, -1].reshape(-1)


def load_trials_from_manifest(
    manifest_path: str | Path,
    *,
    limit: int | None = None,
) -> list[BiosignalTrial]:
    """Load BioVid-style trials from a local manifest CSV."""

    manifest_path = Path(manifest_path)
    frame = pd.read_csv(manifest_path)
    required = {
        "subject_id",
        "trial_id",
        "pain_level",
        "sampling_rate_hz",
        *{f"{channel}_path" for channel in SIGNAL_CHANNELS},
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Manifest is missing columns: {', '.join(missing)}")

    if limit is not None:
        frame = frame.head(limit)

    base_dir = manifest_path.parent
    trials: list[BiosignalTrial] = []
    for _, row in frame.iterrows():
        signals = {}
        for channel in SIGNAL_CHANNELS:
            signal_path = Path(str(row[f"{channel}_path"]))
            if not signal_path.is_absolute():
                signal_path = base_dir / signal_path
            signals[channel] = load_signal_file(signal_path)

        sampling_rate = int(row.get("sampling_rate_hz", DEFAULT_SAMPLING_RATE_HZ))
        trial = BiosignalTrial(
            subject_id=str(row["subject_id"]),
            trial_id=str(row["trial_id"]),
            pain_level=int(row["pain_level"]),
            sampling_rate_hz=sampling_rate,
            signals=signals,
        )
        trial.validate()
        trials.append(trial)

    return trials


def write_manifest_template(path: str | Path) -> Path:
    """Write an empty manifest template with the required schema."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "subject_id",
        "trial_id",
        "pain_level",
        "sampling_rate_hz",
        *[f"{channel}_path" for channel in SIGNAL_CHANNELS],
    ]
    pd.DataFrame(columns=columns).to_csv(path, index=False)
    return path
