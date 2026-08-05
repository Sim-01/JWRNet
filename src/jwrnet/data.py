"""Data preparation helpers for the bundled Marmousi2 subset."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .wavelet import stationary_operator


def make_marmousi2_windows(
    data_file: str | Path,
    seed: int = 20260731,
    true_frequency_hz: float = 35.0,
    snr_db: float = 25.0,
    window_length: int = 256,
) -> dict[str, np.ndarray]:
    raw = np.load(Path(data_file))
    reflectivity_full = raw["reflectivity_raw"].astype(np.float32)[:1536, :512]
    operator = stationary_operator(window_length, true_frequency_hz)
    rng = np.random.default_rng(seed)
    records = []
    windows_per_trace = reflectivity_full.shape[0] // window_length
    for trace in range(reflectivity_full.shape[1]):
        for block in range(windows_per_trace):
            start = block * window_length
            reflectivity = reflectivity_full[start : start + window_length, trace]
            noise_free = operator @ reflectivity
            signal_power = float(np.mean(noise_free**2))
            if signal_power > 1e-15:
                noise_power = signal_power / (10.0 ** (snr_db / 10.0))
                noisy = noise_free + rng.normal(
                    0.0, math.sqrt(noise_power), window_length
                ).astype(np.float32)
            else:
                noisy = noise_free.copy()
            scale = max(float(np.max(np.abs(noisy))), 1e-6)
            records.append(
                (trace, block, noisy / scale, noise_free / scale, reflectivity / scale, scale)
            )
    return {
        "trace": np.array([item[0] for item in records], dtype=np.int32),
        "block": np.array([item[1] for item in records], dtype=np.int32),
        "seismic": np.stack([item[2] for item in records]).astype(np.float32),
        "noise_free": np.stack([item[3] for item in records]).astype(np.float32),
        "reflectivity": np.stack([item[4] for item in records]).astype(np.float32),
        "scale": np.array([item[5] for item in records], dtype=np.float32),
        "operator_true": operator,
    }


def split_marmousi2(dataset: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    trace = dataset["trace"]
    return {
        "train": np.where(trace < 256)[0],
        "validation": np.where((trace >= 256) & (trace < 320))[0],
        "test": np.where(trace >= 320)[0],
    }
