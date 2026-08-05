"""Classic tied-weight LISTA baseline."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(value: np.ndarray | float) -> np.ndarray:
    value = np.maximum(np.asarray(value, dtype=np.float64), 1e-8)
    return np.log(np.expm1(value)).astype(np.float32)


class ClassicLISTA(nn.Module):
    def __init__(self, operator: np.ndarray, n_stages: int = 9, sparse_lambda: float = 0.005):
        super().__init__()
        operator_tensor = torch.tensor(operator, dtype=torch.float32)
        lipschitz = 1.01 * torch.linalg.matrix_norm(operator_tensor, ord=2).square()
        step = 1.0 / lipschitz
        self.analysis = nn.Parameter(step * operator_tensor.T)
        self.recurrence = nn.Parameter(
            torch.eye(operator.shape[1], dtype=torch.float32)
            - step * (operator_tensor.T @ operator_tensor)
        )
        threshold = torch.full((operator.shape[1],), float(sparse_lambda * step))
        self.threshold_raw = nn.Parameter(torch.tensor(inverse_softplus(threshold.numpy())))
        self.register_buffer("operator", operator_tensor)
        self.n_stages = int(n_stages)

    @property
    def threshold(self) -> torch.Tensor:
        return F.softplus(self.threshold_raw)

    def forward(self, seismic: torch.Tensor) -> torch.Tensor:
        reflectivity = torch.zeros_like(seismic)
        for _ in range(self.n_stages):
            latent = F.linear(seismic, self.analysis) + F.linear(
                reflectivity, self.recurrence
            )
            reflectivity = torch.sign(latent) * torch.relu(
                torch.abs(latent) - self.threshold
            )
        return reflectivity
