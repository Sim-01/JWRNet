"""Physics-informed self-supervised joint wavelet-reflectivity network."""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet import DifferentiableFrequencyOperator, FREQ_MAX, FREQ_MIN


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(float(value), 1e-8)))


def soft_threshold(value: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.relu(torch.abs(value) - threshold)


class JWRNet(nn.Module):
    """Nine-block joint wavelet-reflectivity reconstruction model.

    Parameters
    ----------
    mode:
        ``stationary`` estimates one peak frequency; ``endpoint`` estimates two
        endpoint peak frequencies for a linearly varying local wavelet.
    n_blocks:
        Number of alternating reflectivity-wavelet blocks (Q in the paper).
    proximal_steps:
        Number of reflectivity proximal updates inside each block (J).
    coupled_step:
        When True, the back-projection and Gram-correction step sizes are tied.
    """

    def __init__(
        self,
        mode: Literal["stationary", "endpoint"] = "stationary",
        n_samples: int = 256,
        n_blocks: int = 9,
        proximal_steps: int = 1,
        coupled_step: bool = True,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.n_blocks = int(n_blocks)
        self.proximal_steps = int(proximal_steps)
        self.coupled_step = bool(coupled_step)
        self.operator_generator = DifferentiableFrequencyOperator(n_samples=n_samples)

        # a is initialized at 1.0 and bounded to (0, 1.5).
        a0 = math.log(1.0 / (1.5 - 1.0))
        self.alpha_raw = nn.Parameter(
            torch.full((self.n_blocks, self.proximal_steps), a0)
        )
        if self.coupled_step:
            self.delta_raw = None
        else:
            self.delta_raw = nn.Parameter(
                torch.full((self.n_blocks, self.proximal_steps), a0)
            )

        schedule = torch.tensor(
            __import__("numpy").geomspace(0.01, 0.001, self.n_blocks * self.proximal_steps)
            .reshape(self.n_blocks, self.proximal_steps),
            dtype=torch.float32,
        )
        self.lambda_raw = nn.Parameter(
            torch.tensor(
                [[inverse_softplus(float(v)) for v in row] for row in schedule],
                dtype=torch.float32,
            )
        )
        self.eta_raw = nn.Parameter(
            torch.full((self.n_blocks,), math.log(0.45 / (1.0 - 0.45)))
        )

    def stage_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        analysis = 1.5 * torch.sigmoid(self.alpha_raw)
        correction = (
            analysis
            if self.delta_raw is None
            else 1.5 * torch.sigmoid(self.delta_raw)
        )
        threshold = F.softplus(self.lambda_raw)
        wavelet_step = 0.9 * torch.sigmoid(self.eta_raw)
        return analysis, correction, threshold, wavelet_step

    @staticmethod
    @torch.no_grad()
    def spectral_lipschitz(operator: torch.Tensor, iterations: int = 10) -> torch.Tensor:
        vector = torch.ones(operator.shape[1], 1, dtype=operator.dtype, device=operator.device)
        vector /= torch.linalg.vector_norm(vector)
        for _ in range(iterations):
            vector = operator.T @ (operator @ vector)
            vector /= torch.linalg.vector_norm(vector) + 1e-8
        return torch.sum((operator @ vector) ** 2).clamp_min(1e-6)

    @torch.no_grad()
    def gauss_newton_delta(
        self,
        seismic: torch.Tensor,
        reflectivity: torch.Tensor,
        theta: torch.Tensor,
        damping: float | None = None,
        finite_difference_hz: float = 0.5,
        max_delta_hz: float = 3.0,
    ) -> torch.Tensor:
        if damping is None:
            damping = 3e-3 if self.mode == "stationary" else 6e-3
        operator, _ = self.operator_generator.matrix(theta, self.mode)
        residual = (seismic - operator @ reflectivity).reshape(-1).double()
        columns = []
        for index in range(theta.numel()):
            theta_plus = theta.clone()
            theta_minus = theta.clone()
            theta_plus[index] += finite_difference_hz
            theta_minus[index] -= finite_difference_hz
            operator_plus, _ = self.operator_generator.matrix(theta_plus, self.mode)
            operator_minus, _ = self.operator_generator.matrix(theta_minus, self.mode)
            derivative = (
                (operator_plus - operator_minus) @ reflectivity
            ) / (2.0 * finite_difference_hz)
            columns.append(derivative.reshape(-1).double())
        jacobian = torch.stack(columns, dim=1)
        scale = max(residual.numel(), 1)
        normal = jacobian.T @ jacobian / scale
        rhs = jacobian.T @ residual / scale
        mu = damping * (torch.trace(normal) / max(theta.numel(), 1) + 1e-8)
        delta = torch.linalg.solve(
            normal + mu * torch.eye(theta.numel(), dtype=normal.dtype, device=normal.device),
            rhs,
        ).float()
        return torch.clamp(delta, -max_delta_hz, max_delta_hz)

    def forward(
        self,
        seismic: torch.Tensor,
        theta0: torch.Tensor,
        return_history: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
        """Run fixed-depth joint reconstruction.

        ``seismic`` follows the column-vector convention ``[samples, traces]``.
        """
        analysis, correction, threshold, wavelet_step = self.stage_parameters()
        theta = theta0.clone()
        reflectivity = torch.zeros_like(seismic)
        history: list = []

        for block in range(self.n_blocks):
            operator, frequency_path = self.operator_generator.matrix(theta, self.mode)
            lipschitz = self.spectral_lipschitz(operator)
            back_projection = (operator.T @ seismic) / lipschitz
            normalized_gram = (operator.T @ operator) / lipschitz

            for inner in range(self.proximal_steps):
                latent = (
                    reflectivity
                    + analysis[block, inner] * back_projection
                    - correction[block, inner] * (normalized_gram @ reflectivity)
                )
                reflectivity = soft_threshold(
                    latent, threshold[block, inner] / lipschitz
                )

            delta = self.gauss_newton_delta(
                seismic.detach(), reflectivity.detach(), theta.detach()
            )
            theta = torch.clamp(
                theta + wavelet_step[block] * delta, FREQ_MIN, FREQ_MAX
            )
            if return_history:
                history.append(
                    {
                        "block": block + 1,
                        "theta": theta.detach().cpu().numpy().copy(),
                        "delta": delta.detach().cpu().numpy().copy(),
                    }
                )

        operator, frequency_path = self.operator_generator.matrix(theta, self.mode)
        reconstruction = operator @ reflectivity
        return reflectivity, reconstruction, operator, frequency_path, theta, history


def self_supervised_loss(
    reconstruction: torch.Tensor,
    seismic: torch.Tensor,
    reflectivity: torch.Tensor,
    sparsity_weight: float = 1e-4,
) -> torch.Tensor:
    return F.mse_loss(reconstruction, seismic) + sparsity_weight * torch.mean(
        torch.abs(reflectivity)
    )
