"""Physical zero-phase wavelet generators and convolution operators."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch

DT_DEFAULT = 0.002
HALF_SUPPORT = 36
FREQ_MIN = 15.0
FREQ_MAX = 80.0


def ricker(frequency_hz: float, lags_s: np.ndarray) -> np.ndarray:
    """Evaluate a zero-phase Ricker wavelet on prescribed time lags."""
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    a = (math.pi * frequency_hz * np.asarray(lags_s, dtype=np.float64)) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float32)


def peak_normalize(wavelet: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a wavelet to unit peak amplitude."""
    wavelet = np.asarray(wavelet, dtype=np.float32)
    return wavelet / max(float(np.max(np.abs(wavelet))), eps)


def stationary_operator(
    n_samples: int,
    frequency_hz: float,
    dt: float = DT_DEFAULT,
    half_support: int = HALF_SUPPORT,
) -> np.ndarray:
    """Build a centered peak-normalized Ricker convolution matrix."""
    path = np.full(n_samples, float(frequency_hz), dtype=np.float32)
    return local_frequency_operator(path, dt=dt, half_support=half_support)


def local_frequency_operator(
    frequency_path_hz: np.ndarray,
    dt: float = DT_DEFAULT,
    half_support: int = HALF_SUPPORT,
) -> np.ndarray:
    """Build an operator whose column-wise local wavelet follows a frequency path."""
    path = np.asarray(frequency_path_hz, dtype=np.float32).ravel()
    n_samples = path.size
    lags = np.arange(-half_support, half_support + 1, dtype=np.float32) * dt
    local_wavelets = np.stack([peak_normalize(ricker(float(f), lags)) for f in path])
    operator = np.zeros((n_samples, n_samples), dtype=np.float32)
    for col in range(n_samples):
        for lag_index, lag in enumerate(range(-half_support, half_support + 1)):
            row = col + lag
            if 0 <= row < n_samples:
                operator[row, col] = local_wavelets[col, lag_index]
    return operator


class DifferentiableFrequencyOperator:
    """Differentiable low-dimensional zero-phase operator used by JWRNet.

    The operator uses a smooth interpolation over peak-normalized Ricker bases
    from 15 to 80 Hz. In stationary mode one frequency is learned. In endpoint
    mode two endpoint frequencies define a linearly varying path.
    """

    def __init__(
        self,
        n_samples: int = 256,
        dt: float = DT_DEFAULT,
        half_support: int = HALF_SUPPORT,
        interpolation_sigma_hz: float = 2.5,
    ) -> None:
        self.n_samples = int(n_samples)
        self.dt = float(dt)
        self.half_support = int(half_support)
        self.interpolation_sigma_hz = float(interpolation_sigma_hz)
        grid = np.arange(FREQ_MIN, FREQ_MAX + 0.1, 5.0, dtype=np.float32)
        lags = np.arange(-half_support, half_support + 1, dtype=np.float32) * dt
        basis = np.stack([peak_normalize(ricker(float(f), lags)) for f in grid])
        self.grid = torch.tensor(grid, dtype=torch.float32)
        self.basis = torch.tensor(basis, dtype=torch.float32)

        rows = torch.arange(self.n_samples).view(-1, 1)
        cols = torch.arange(self.n_samples).view(1, -1)
        lag = rows - cols + self.half_support
        self.valid = (lag >= 0) & (lag < 2 * self.half_support + 1)
        self.lag_index = lag.clamp(0, 2 * self.half_support).long()
        self.column_index = cols.expand(self.n_samples, self.n_samples).long()

    def frequency_path(
        self, theta: torch.Tensor, mode: Literal["stationary", "endpoint"]
    ) -> torch.Tensor:
        if mode == "stationary":
            return theta[0].expand(self.n_samples)
        if mode == "endpoint":
            x = torch.linspace(0.0, 1.0, self.n_samples, dtype=theta.dtype, device=theta.device)
            return theta[0] * (1.0 - x) + theta[1] * x
        raise ValueError(f"Unsupported mode: {mode}")

    def matrix(
        self, theta: torch.Tensor, mode: Literal["stationary", "endpoint"]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.frequency_path(theta, mode)
        grid = self.grid.to(theta.device)
        basis = self.basis.to(theta.device)
        sigma = self.interpolation_sigma_hz
        weights = torch.softmax(-0.5 * ((path[:, None] - grid[None, :]) / sigma) ** 2, dim=1)
        wavelets = weights @ basis
        wavelets = wavelets / (torch.amax(torch.abs(wavelets), dim=1, keepdim=True) + 1e-8)
        operator = wavelets[
            self.column_index.to(theta.device), self.lag_index.to(theta.device)
        ] * self.valid.to(theta.device, dtype=wavelets.dtype)
        return operator, path
