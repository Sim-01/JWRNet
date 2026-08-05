"""Windowed label-free deployment for locally licensed field sections."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .model import JWRNet, inverse_softplus, soft_threshold
from .wavelet import DT_DEFAULT, stationary_operator


def _logit(probability: float) -> float:
    probability = min(max(float(probability), 1e-8), 1.0 - 1e-8)
    return math.log(probability / (1.0 - probability))


def configure_field_model(n_samples: int = 256) -> JWRNet:
    """Create the fixed-stage field configuration reported in the manuscript."""
    model = JWRNet(
        mode="stationary",
        n_samples=n_samples,
        n_blocks=9,
        proximal_steps=1,
        coupled_step=True,
    )
    thresholds = np.geomspace(0.01, 0.001, 9).astype(np.float32)
    with torch.no_grad():
        model.alpha_raw.fill_(_logit(0.99 / 1.5))
        model.lambda_raw.copy_(
            torch.tensor(
                [[inverse_softplus(float(value))] for value in thresholds],
                dtype=torch.float32,
            )
        )
        model.eta_raw.fill_(_logit(0.5 / 0.9))
    return model


def window_starts(
    n_samples: int, window_length: int = 256, hop_length: int = 128
) -> list[int]:
    """Return starts that cover the section and always include its final sample."""
    if n_samples <= 0 or window_length <= 0 or hop_length <= 0:
        raise ValueError("sample and window lengths must be positive")
    if n_samples <= window_length:
        return [0]
    starts = list(range(0, n_samples - window_length + 1, hop_length))
    final_start = n_samples - window_length
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def load_section(path: str | Path, array_key: str | None = None) -> np.ndarray:
    """Load a samples-by-traces array from ``.npy`` or ``.npz``."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        section = np.load(path)
    elif path.suffix.lower() == ".npz":
        with np.load(path) as archive:
            if array_key is not None:
                if array_key not in archive.files:
                    raise KeyError(
                        f"array key {array_key!r} not found; available keys: "
                        f"{archive.files}"
                    )
                section = archive[array_key]
            elif len(archive.files) == 1:
                section = archive[archive.files[0]]
            else:
                raise ValueError(
                    "NPZ input contains multiple arrays; pass --array-key. "
                    f"Available keys: {archive.files}"
                )
    else:
        raise ValueError("field input must be a .npy or .npz file")
    section = np.asarray(section, dtype=np.float32)
    if section.ndim != 2:
        raise ValueError(
            f"expected a 2-D [samples, traces] array, received {section.shape}"
        )
    if not np.isfinite(section).all():
        raise ValueError("field input contains NaN or infinite values")
    return section


@torch.no_grad()
def select_initial_frequency(
    model: JWRNet,
    seismic: torch.Tensor,
    candidates_hz: Iterable[float],
    sparsity_weight: float = 1e-4,
) -> float:
    """Select a frequency by a reduced fixed-wavelet reconstruction objective."""
    analysis, correction, thresholds, _ = model.stage_parameters()
    best_score = float("inf")
    best_frequency: float | None = None
    for candidate in candidates_hz:
        theta = torch.tensor(
            [float(candidate)], dtype=seismic.dtype, device=seismic.device
        )
        operator, _ = model.operator_generator.matrix(theta, "stationary")
        lipschitz = model.spectral_lipschitz(operator)
        back_projection = (operator.T @ seismic) / lipschitz
        normalized_gram = (operator.T @ operator) / lipschitz
        reflectivity = torch.zeros_like(seismic)
        for block in range(model.n_blocks):
            latent = (
                reflectivity
                + analysis[block, 0] * back_projection
                - correction[block, 0] * (normalized_gram @ reflectivity)
            )
            reflectivity = soft_threshold(
                latent, thresholds[block, 0] / lipschitz
            )
        reconstruction = operator @ reflectivity
        score = F.mse_loss(reconstruction, seismic) + sparsity_weight * torch.mean(
            torch.abs(reflectivity)
        )
        score_value = float(score)
        if score_value < best_score:
            best_score = score_value
            best_frequency = float(candidate)
    if best_frequency is None:
        raise ValueError("at least one initial-frequency candidate is required")
    return best_frequency


def infer_field_section(
    section: np.ndarray,
    *,
    window_length: int = 256,
    hop_length: int = 128,
    initial_frequencies_hz: Iterable[float] = tuple(range(20, 61, 5)),
    bank_trace_count: int = 32,
    target_frequency_hz: float = 50.0,
    dt: float = DT_DEFAULT,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Apply fixed-stage JWRNet with overlap-add fusion to a field section."""
    section = np.asarray(section, dtype=np.float32)
    if section.ndim != 2 or not np.isfinite(section).all():
        raise ValueError("section must be a finite 2-D [samples, traces] array")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    n_samples, n_traces = section.shape
    starts = window_starts(n_samples, window_length, hop_length)
    padded_length = max(n_samples, window_length)
    padded = np.zeros((padded_length, n_traces), dtype=np.float32)
    padded[:n_samples] = section

    model = configure_field_model(window_length).to(device).eval()
    target_operator = stationary_operator(
        window_length, target_frequency_hz, dt=dt
    )
    taper = np.hanning(window_length + 2)[1:-1].astype(np.float32)[:, None]
    reflectivity_sum = np.zeros_like(padded)
    reconstruction_sum = np.zeros_like(padded)
    enhanced_sum = np.zeros_like(padded)
    weight_sum = np.zeros((padded_length, 1), dtype=np.float32)
    initial_frequency = []
    estimated_frequency = []

    candidates = tuple(float(value) for value in initial_frequencies_hz)
    if not candidates:
        raise ValueError("initial_frequencies_hz must not be empty")
    bank_count = min(max(int(bank_trace_count), 1), n_traces)
    bank_traces = np.unique(
        np.rint(np.linspace(0, n_traces - 1, bank_count)).astype(int)
    )

    for start in starts:
        stop = start + window_length
        window = padded[start:stop]
        scale = np.maximum(np.max(np.abs(window), axis=0, keepdims=True), 1e-6)
        normalized = window / scale
        normalized_tensor = torch.tensor(
            normalized, dtype=torch.float32, device=device
        )
        bank_tensor = normalized_tensor[:, bank_traces]
        theta_start = select_initial_frequency(model, bank_tensor, candidates)
        with torch.no_grad():
            reflectivity, reconstruction, _, _, theta, _ = model(
                normalized_tensor,
                torch.tensor([theta_start], dtype=torch.float32, device=device),
            )
        reflectivity_np = reflectivity.cpu().numpy() * scale
        reconstruction_np = reconstruction.cpu().numpy() * scale
        enhanced_np = target_operator @ reflectivity_np
        reflectivity_sum[start:stop] += reflectivity_np * taper
        reconstruction_sum[start:stop] += reconstruction_np * taper
        enhanced_sum[start:stop] += enhanced_np * taper
        weight_sum[start:stop] += taper
        initial_frequency.append(theta_start)
        estimated_frequency.append(float(theta[0].cpu()))

    denominator = np.maximum(weight_sum, 1e-8)
    return {
        "reflectivity": (reflectivity_sum / denominator)[:n_samples],
        "reconstruction": (reconstruction_sum / denominator)[:n_samples],
        "enhanced_seismic": (enhanced_sum / denominator)[:n_samples],
        "window_start": np.asarray(starts, dtype=np.int32),
        "initial_peak_frequency_hz": np.asarray(initial_frequency, dtype=np.float32),
        "estimated_peak_frequency_hz": np.asarray(
            estimated_frequency, dtype=np.float32
        ),
        "target_peak_frequency_hz": np.asarray(target_frequency_hz, dtype=np.float32),
        "sample_interval_s": np.asarray(dt, dtype=np.float32),
    }
