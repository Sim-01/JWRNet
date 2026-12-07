"""Classic tied-weight LISTA baseline for seismic sparse deconvolution.

The implementation follows the LISTA parameterization of Gregor & LeCun (2010):

    y^{k+1} = S_theta(B x + S y^k),
    B_0 = W^T / L,
    S_0 = I - W^T W / L,
    L > ||W^T W||_2.

The LISTA parameters B, S and theta are shared across all unfolded stages.
For seismic use, the model is trained offline on synthetic seismic/reflectivity
pairs generated with a fixed Ricker-Toeplitz dictionary, then applied to a
synthetic benchmark or a field section. Both estimated reflectivity and the
fixed-wavelet reconstructed seismic section W @ r_hat are saved.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ricker(peak_frequency: float, dt: float) -> np.ndarray:
    """Return the same centered Ricker definition used in the PSIN code."""
    if peak_frequency <= 0 or dt <= 0:
        raise ValueError("peak_frequency and dt must be positive")
    nw = int(2 * math.floor((2.2 / peak_frequency / dt) / 2) + 1)
    nc = nw // 2
    k = np.arange(1, nw + 1)
    alpha = (nc - k + 1) * peak_frequency * dt * np.pi
    beta = alpha**2
    return ((1.0 - 2.0 * beta) * np.exp(-beta)).astype(np.float32)


def toeplitz_wavelet(n_samples: int, peak_frequency: float, dt: float) -> np.ndarray:
    """Build an n x n centered convolution matrix s = W r."""
    wavelet = ricker(peak_frequency, dt)
    half = int(np.ceil(len(wavelet) / 2))
    operator = np.zeros((n_samples, n_samples), dtype=np.float32)
    for column in range(n_samples):
        operator[column, column] = wavelet[half - 1]
        for offset in range(1, half):
            if column - offset >= 0:
                operator[column - offset, column] = wavelet[half - offset - 1]
            if column + offset < n_samples:
                operator[column + offset, column] = wavelet[half + offset - 1]
    return operator


def inverse_softplus(value: np.ndarray | float) -> np.ndarray:
    value_array = np.asarray(value, dtype=np.float64)
    value_array = np.maximum(value_array, 1e-8)
    return np.log(np.expm1(value_array)).astype(np.float32)


def soft_threshold(value: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.relu(torch.abs(value) - threshold)


class ClassicLISTA(nn.Module):
    """Tied-weight LISTA with ISTA-consistent initialization."""

    def __init__(
        self,
        operator: np.ndarray,
        n_stages: int = 6,
        sparse_lambda: float = 0.01,
        lipschitz_safety: float = 1.01,
    ) -> None:
        super().__init__()
        if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
            raise ValueError("operator must be a square matrix")
        if n_stages < 1:
            raise ValueError("n_stages must be at least 1")
        if sparse_lambda <= 0:
            raise ValueError("sparse_lambda must be positive")

        operator_tensor = torch.tensor(operator, dtype=torch.float32)
        # L = ||W^T W||_2 = ||W||_2^2. A small safety factor makes eta < 1/L.
        spectral_norm = torch.linalg.matrix_norm(operator_tensor, ord=2)
        lipschitz = lipschitz_safety * spectral_norm.square()
        step = 1.0 / lipschitz

        analysis = step * operator_tensor.T
        recurrence = torch.eye(operator.shape[1], dtype=torch.float32) - step * (
            operator_tensor.T @ operator_tensor
        )
        threshold = torch.full(
            (operator.shape[1],),
            fill_value=float(sparse_lambda * step),
            dtype=torch.float32,
        )

        # F.linear(x, weight) = x @ weight.T. These matrices therefore realize
        # the row-vector equivalents of Bx and Sy in the column formulation.
        self.analysis = nn.Parameter(analysis)
        self.recurrence = nn.Parameter(recurrence)
        self.threshold_raw = nn.Parameter(torch.tensor(inverse_softplus(threshold.numpy())))
        self.register_buffer("operator", operator_tensor)
        self.n_stages = int(n_stages)
        self.initial_lipschitz = float(lipschitz.item())
        self.initial_step = float(step.item())

    @property
    def threshold(self) -> torch.Tensor:
        return F.softplus(self.threshold_raw)

    def forward(self, seismic: torch.Tensor) -> torch.Tensor:
        reflectivity = torch.zeros_like(seismic)
        threshold = self.threshold
        for _ in range(self.n_stages):
            hidden = F.linear(seismic, self.analysis) + F.linear(
                reflectivity, self.recurrence
            )
            reflectivity = soft_threshold(hidden, threshold)
        return reflectivity

    def reconstruct(self, reflectivity: torch.Tensor) -> torch.Tensor:
        # Row-vector form of s = W r.
        return reflectivity @ self.operator.T


@dataclass
class TrainingConfig:
    n_stages: int
    sparse_lambda: float
    learning_rate: float
    epochs: int
    batch_size: int
    patience: int


@dataclass
class TrainingResult:
    config: TrainingConfig
    best_epoch: int
    best_validation_mse: float
    best_validation_nrmse: float
    history: list[dict[str, float]]
    state_dict: dict[str, torch.Tensor]


def make_sparse_reflectivity(
    rng: np.random.Generator,
    n_examples: int,
    n_samples: int,
    spike_probability: float,
) -> np.ndarray:
    reflectivity = np.zeros((n_examples, n_samples), dtype=np.float32)
    mask = rng.random((n_examples, n_samples)) < spike_probability
    amplitudes = rng.normal(0.0, 0.6, size=int(mask.sum())).astype(np.float32)
    reflectivity[mask] = amplitudes

    # Add 1-4 stronger events per trace to avoid training only on tiny spikes.
    for row in range(n_examples):
        count = int(rng.integers(1, 5))
        indices = rng.choice(n_samples, size=count, replace=False)
        reflectivity[row, indices] += rng.uniform(-1.0, 1.0, size=count).astype(np.float32)
    return reflectivity


def add_noise_at_snr(
    rng: np.random.Generator,
    clean: np.ndarray,
    snr_db_low: float,
    snr_db_high: float,
) -> np.ndarray:
    noisy = clean.copy()
    for index in range(clean.shape[0]):
        snr_db = float(rng.uniform(snr_db_low, snr_db_high))
        signal_power = float(np.mean(clean[index] ** 2))
        if signal_power <= 1e-12:
            continue
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noisy[index] += rng.normal(
            0.0, math.sqrt(noise_power), size=clean.shape[1]
        ).astype(np.float32)
    return noisy


def scale_pairs(seismic: np.ndarray, reflectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale each pair by max|seismic| while preserving s = W r scaling."""
    scale = np.max(np.abs(seismic), axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-6)
    return (seismic / scale).astype(np.float32), (reflectivity / scale).astype(np.float32)


def generate_training_pairs(
    operator: np.ndarray,
    n_examples: int,
    spike_probability: float,
    snr_db_low: float,
    snr_db_high: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    reflectivity = make_sparse_reflectivity(
        rng, n_examples, operator.shape[0], spike_probability
    )
    clean = reflectivity @ operator.T
    seismic = add_noise_at_snr(rng, clean, snr_db_low, snr_db_high)
    return scale_pairs(seismic, reflectivity)


def nrmse_tensor(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = torch.linalg.vector_norm(estimate - target)
    denominator = torch.linalg.vector_norm(target).clamp_min(1e-12)
    return numerator / denominator


def train_one_configuration(
    operator: np.ndarray,
    train_pair: tuple[np.ndarray, np.ndarray],
    validation_pair: tuple[np.ndarray, np.ndarray],
    config: TrainingConfig,
    device: torch.device,
    seed: int,
) -> TrainingResult:
    set_seed(seed)
    model = ClassicLISTA(
        operator=operator,
        n_stages=config.n_stages,
        sparse_lambda=config.sparse_lambda,
    ).to(device)

    train_x, train_y = train_pair
    val_x, val_y = validation_pair
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )
    val_x_tensor = torch.from_numpy(val_x).to(device)
    val_y_tensor = torch.from_numpy(val_y).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_nrmse = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        count = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            estimate = model(batch_x)
            loss = F.mse_loss(estimate, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running += float(loss.detach().item()) * batch_x.shape[0]
            count += batch_x.shape[0]

        model.eval()
        with torch.no_grad():
            val_estimate = model(val_x_tensor)
            val_mse = float(F.mse_loss(val_estimate, val_y_tensor).item())
            val_nrmse = float(nrmse_tensor(val_estimate, val_y_tensor).item())
        train_mse = running / max(count, 1)
        history.append(
            {
                "epoch": float(epoch),
                "train_mse": train_mse,
                "validation_mse": val_mse,
                "validation_nrmse": val_nrmse,
                "mean_threshold": float(model.threshold.mean().detach().cpu().item()),
            }
        )

        if val_mse < best_val - 1e-9:
            best_val = val_mse
            best_nrmse = val_nrmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break

    return TrainingResult(
        config=config,
        best_epoch=best_epoch,
        best_validation_mse=best_val,
        best_validation_nrmse=best_nrmse,
        history=history,
        state_dict=best_state,
    )


def parse_number_list(value: str, cast) -> list:
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            result.append(cast(item))
    if not result:
        raise argparse.ArgumentTypeError("list must contain at least one value")
    return result


def scale_field_traces(section: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale each field trace by its own max absolute amplitude."""
    scale = np.max(np.abs(section), axis=0, keepdims=True)
    scale = np.maximum(scale, 1e-6)
    return (section / scale).astype(np.float32), scale.astype(np.float32)


def load_test_section(args: argparse.Namespace, operator: np.ndarray) -> dict[str, np.ndarray | None]:
    if args.input_dat:
        raw = np.fromfile(args.input_dat, dtype=np.float32)
        expected = args.rows * args.cols
        if raw.size != expected:
            raise ValueError(
                f"input contains {raw.size} values, but rows*cols={expected}"
            )
        section = raw.reshape((args.rows, args.cols))
        # Convention: rows=samples and cols=traces unless --transpose-input is given.
        if args.transpose_input:
            section = section.T
        if section.shape[0] != operator.shape[0]:
            raise ValueError(
                f"section has {section.shape[0]} samples, operator expects {operator.shape[0]}"
            )
        scaled, scale = scale_field_traces(section)
        return {
            "seismic": scaled,
            "reflectivity": None,
            "scale": scale,
            "name": np.array(Path(args.input_dat).stem),
        }

    if args.input_npz:
        dataset = np.load(args.input_npz)
        seismic = dataset["seismic"].astype(np.float32)
        truth = dataset["reflectivity"].astype(np.float32) if "reflectivity" in dataset else None
        if seismic.shape[0] != operator.shape[0]:
            raise ValueError(
                f"NPZ seismic has {seismic.shape[0]} samples, operator expects {operator.shape[0]}"
            )
        # Regenerate a physically consistent benchmark from supplied reflectivity when available.
        if truth is not None and args.regenerate_npz_seismic:
            clean = operator @ truth
            rng = np.random.default_rng(args.seed + 9000)
            signal_power = np.mean(clean**2, axis=0, keepdims=True)
            noise_power = signal_power / (10.0 ** (args.test_snr_db / 10.0))
            seismic = clean + rng.normal(0.0, 1.0, size=clean.shape).astype(np.float32) * np.sqrt(
                np.maximum(noise_power, 0.0)
            ).astype(np.float32)
        scale = np.max(np.abs(seismic), axis=0, keepdims=True)
        scale = np.maximum(scale, 1e-6)
        seismic_scaled = (seismic / scale).astype(np.float32)
        truth_scaled = (truth / scale).astype(np.float32) if truth is not None else None
        return {
            "seismic": seismic_scaled,
            "reflectivity": truth_scaled,
            "scale": scale.astype(np.float32),
            "name": np.array(Path(args.input_npz).stem),
        }

    raise ValueError("either --input-dat or --input-npz is required")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    numerator = float(np.sum(a * b))
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return numerator / max(denominator, 1e-12)


def nrmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def save_history_csv(path: Path, history: Iterable[dict[str, float]]) -> None:
    rows = list(history)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def symmetric_limit(array: np.ndarray, percentile: float = 99.5) -> float:
    value = float(np.percentile(np.abs(array), percentile))
    return max(value, 1e-6)


def save_section_pdf(
    path: Path,
    section: np.ndarray,
    title: str,
    xlabel: str = "Trace",
    ylabel: str = "Sample",
) -> None:
    limit = symmetric_limit(section)
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    image = ax.imshow(
        section,
        cmap="gray",
        aspect="auto",
        interpolation="nearest",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def save_diagnostic_pdf(
    path: Path,
    seismic: np.ndarray,
    estimate: np.ndarray,
    reconstructed: np.ndarray,
    truth: np.ndarray | None,
    history: list[dict[str, float]],
    title_prefix: str,
) -> None:
    columns = 4 if truth is not None else 3
    fig, axes = plt.subplots(2, columns, figsize=(4.2 * columns, 7.2))
    if columns == 3:
        axes = np.asarray(axes).reshape(2, 3)

    panels: list[tuple[str, np.ndarray]] = [("Input seismic", seismic)]
    if truth is not None:
        panels.append(("True reflectivity", truth))
    panels.extend(
        [
            ("LISTA reflectivity", estimate),
            ("LISTA reconstructed seismic", reconstructed),
        ]
    )

    for index, (panel_title, panel_data) in enumerate(panels):
        ax = axes[0, index]
        limit = symmetric_limit(panel_data)
        image = ax.imshow(
            panel_data,
            cmap="gray",
            aspect="auto",
            interpolation="nearest",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_title(panel_title)
        ax.set_xlabel("Trace")
        ax.set_ylabel("Sample")
        fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)

    # Hide any unused top-row panels.
    for index in range(len(panels), columns):
        axes[0, index].axis("off")

    epoch = [row["epoch"] for row in history]
    axes[1, 0].plot(epoch, [row["train_mse"] for row in history], label="train")
    axes[1, 0].plot(epoch, [row["validation_mse"] for row in history], label="validation")
    axes[1, 0].set_title("Supervised sparse-code loss")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("MSE")
    axes[1, 0].legend()

    center_trace = seismic.shape[1] // 2
    axes[1, 1].plot(seismic[:, center_trace], label="input")
    axes[1, 1].plot(reconstructed[:, center_trace], label="reconstructed")
    axes[1, 1].set_title(f"Center trace {center_trace}")
    axes[1, 1].set_xlabel("Sample")
    axes[1, 1].legend()

    axes[1, 2].plot(estimate[:, center_trace], label="estimated reflectivity")
    if truth is not None:
        axes[1, 2].plot(truth[:, center_trace], label="true reflectivity", alpha=0.8)
    axes[1, 2].set_title("Reflectivity trace")
    axes[1, 2].set_xlabel("Sample")
    axes[1, 2].legend()

    if columns == 4:
        residual = seismic - reconstructed
        axes[1, 3].plot(residual[:, center_trace])
        axes[1, 3].set_title("Reconstruction residual")
        axes[1, 3].set_xlabel("Sample")
    fig.suptitle(title_prefix)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate classic tied LISTA.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dat", type=Path, help="Raw float32 seismic section.")
    source.add_argument("--input-npz", type=Path, help="NPZ with seismic and optional reflectivity.")
    parser.add_argument("--rows", type=int, default=352, help="DAT first reshape dimension.")
    parser.add_argument("--cols", type=int, default=240, help="DAT second reshape dimension.")
    parser.add_argument(
        "--transpose-input",
        action="store_true",
        help="Transpose the DAT section after reshape.",
    )
    parser.add_argument("--frequency", type=float, default=50.0, help="Fixed Ricker peak frequency.")
    parser.add_argument("--dt", type=float, default=0.002, help="Sampling interval in seconds.")
    parser.add_argument("--layers-grid", default="3,6,9", help="Comma-separated LISTA depths.")
    parser.add_argument("--lambda-grid", default="0.005,0.01,0.02", help="Comma-separated sparse lambdas.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--n-validation", type=int, default=1000)
    parser.add_argument("--spike-probability", type=float, default=0.025)
    parser.add_argument("--train-snr-low", type=float, default=15.0)
    parser.add_argument("--train-snr-high", type=float, default=35.0)
    parser.add_argument("--test-snr-db", type=float, default=25.0)
    parser.add_argument(
        "--regenerate-npz-seismic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Regenerate NPZ seismic from its reflectivity using the chosen fixed wavelet.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--torch-threads", type=int, default=1, help="CPU thread count; 1 avoids small-matrix oversubscription.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lista_classic"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.torch_threads < 1:
        raise ValueError("--torch-threads must be at least 1")
    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

    # Determine number of time samples before constructing the dictionary.
    if args.input_dat:
        shape = (args.rows, args.cols)
        n_samples = shape[1] if args.transpose_input else shape[0]
    else:
        with np.load(args.input_npz) as dataset:
            n_samples = int(dataset["seismic"].shape[0])

    operator = toeplitz_wavelet(n_samples, args.frequency, args.dt)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_pair = generate_training_pairs(
        operator,
        n_examples=args.n_train,
        spike_probability=args.spike_probability,
        snr_db_low=args.train_snr_low,
        snr_db_high=args.train_snr_high,
        seed=args.seed,
    )
    validation_pair = generate_training_pairs(
        operator,
        n_examples=args.n_validation,
        spike_probability=args.spike_probability,
        snr_db_low=args.train_snr_low,
        snr_db_high=args.train_snr_high,
        seed=args.seed + 1,
    )

    layers_grid = parse_number_list(args.layers_grid, int)
    lambda_grid = parse_number_list(args.lambda_grid, float)
    search_rows: list[dict[str, float | int]] = []
    best: TrainingResult | None = None

    for n_stages in layers_grid:
        for sparse_lambda in lambda_grid:
            config = TrainingConfig(
                n_stages=n_stages,
                sparse_lambda=sparse_lambda,
                learning_rate=args.learning_rate,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
            )
            print(f"Training K={n_stages}, lambda={sparse_lambda:g} on {device}...")
            result = train_one_configuration(
                operator,
                train_pair,
                validation_pair,
                config,
                device,
                seed=args.seed + 100 * n_stages + int(1e5 * sparse_lambda),
            )
            search_rows.append(
                {
                    "n_stages": n_stages,
                    "sparse_lambda": sparse_lambda,
                    "best_epoch": result.best_epoch,
                    "validation_mse": result.best_validation_mse,
                    "validation_nrmse": result.best_validation_nrmse,
                }
            )
            if best is None or result.best_validation_mse < best.best_validation_mse:
                best = result

    assert best is not None
    with (args.output_dir / "hyperparameter_search.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(search_rows[0].keys()))
        writer.writeheader()
        writer.writerows(search_rows)

    model = ClassicLISTA(
        operator,
        n_stages=best.config.n_stages,
        sparse_lambda=best.config.sparse_lambda,
    ).to(device)
    model.load_state_dict(best.state_dict)
    model.eval()

    test = load_test_section(args, operator)
    seismic = np.asarray(test["seismic"], dtype=np.float32)
    truth = test["reflectivity"]
    truth_array = np.asarray(truth, dtype=np.float32) if truth is not None else None
    seismic_rows = torch.from_numpy(seismic.T).to(device)
    with torch.no_grad():
        estimate_rows = model(seismic_rows)
        reconstructed_rows = model.reconstruct(estimate_rows)
    estimate = estimate_rows.cpu().numpy().T
    reconstructed = reconstructed_rows.cpu().numpy().T

    # Inference is performed on trace-wise scaled data for numerical stability.
    # Restore the original per-trace amplitudes before saving and plotting so
    # lateral amplitude relationships are not hidden by preprocessing.
    trace_scale = np.asarray(test["scale"], dtype=np.float32)
    seismic_physical = seismic * trace_scale
    estimate_physical = estimate * trace_scale
    reconstructed_physical = reconstructed * trace_scale

    metrics: dict[str, float | int | str | dict] = {
        "method": "classic tied supervised LISTA",
        "fixed_peak_frequency_hz": args.frequency,
        "dt_seconds": args.dt,
        "selected_config": asdict(best.config),
        "best_epoch": best.best_epoch,
        "validation_mse": best.best_validation_mse,
        "validation_nrmse": best.best_validation_nrmse,
        "initial_lipschitz": model.initial_lipschitz,
        "initial_step": model.initial_step,
        "learned_mean_threshold": float(model.threshold.mean().detach().cpu().item()),
        "reconstruction_nrmse": nrmse(reconstructed, seismic),
        "reconstruction_cosine": cosine_similarity(reconstructed, seismic),
    }
    if truth_array is not None:
        metrics["reflectivity_nrmse"] = nrmse(estimate, truth_array)
        metrics["reflectivity_cosine"] = cosine_similarity(estimate, truth_array)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "operator": operator,
            "metrics": metrics,
        },
        args.output_dir / "classic_lista_model.pt",
    )
    np.savez_compressed(
        args.output_dir / "classic_lista_outputs.npz",
        input_seismic=seismic_physical,
        estimated_reflectivity=estimate_physical,
        reconstructed_seismic=reconstructed_physical,
        input_seismic_scaled=seismic,
        estimated_reflectivity_scaled=estimate,
        reconstructed_seismic_scaled=reconstructed,
        trace_scale=trace_scale,
        true_reflectivity=(truth_array * trace_scale) if truth_array is not None else np.array([], dtype=np.float32),
        true_reflectivity_scaled=truth_array if truth_array is not None else np.array([], dtype=np.float32),
        fixed_operator=operator,
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_history_csv(args.output_dir / "training_history.csv", best.history)

    save_section_pdf(
        args.output_dir / "LISTA_reconstructed_seismic.pdf",
        reconstructed_physical,
        f"Classic LISTA reconstructed seismic ({args.frequency:g} Hz fixed Ricker)",
    )
    save_section_pdf(
        args.output_dir / "LISTA_estimated_reflectivity.pdf",
        estimate_physical,
        "Classic LISTA estimated reflectivity",
    )
    save_diagnostic_pdf(
        args.output_dir / "LISTA_diagnostic_comparison.pdf",
        seismic_physical,
        estimate_physical,
        reconstructed_physical,
        (truth_array * trace_scale) if truth_array is not None else None,
        best.history,
        f"Classic tied LISTA benchmark - K={best.config.n_stages}, lambda={best.config.sparse_lambda:g}",
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Outputs saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
