"""Evaluation metrics used in the manuscript experiments."""
from __future__ import annotations

import numpy as np


def gain_align(estimate: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    estimate = np.asarray(estimate, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    gain = float(np.sum(estimate * target) / (np.sum(estimate**2) + 1e-12))
    return gain * estimate, gain


def aligned_nrmse(estimate: np.ndarray, target: np.ndarray) -> float:
    aligned, _ = gain_align(estimate, target)
    return float(np.linalg.norm(aligned - target) / (np.linalg.norm(target) + 1e-12))


def relative_nrmse(estimate: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(estimate - target) / (np.linalg.norm(target) + 1e-12))


def correlation(estimate: np.ndarray, target: np.ndarray) -> float:
    estimate = np.asarray(estimate).ravel().astype(np.float64)
    target = np.asarray(target).ravel().astype(np.float64)
    estimate -= estimate.mean()
    target -= target.mean()
    return float(
        np.dot(estimate, target)
        / (np.linalg.norm(estimate) * np.linalg.norm(target) + 1e-12)
    )


def support_recovery_f1(
    estimate: np.ndarray,
    target: np.ndarray,
    tolerance_samples: int = 1,
    truth_threshold: float = 0.005,
) -> float:
    """Support-recovery F1 score used in the manuscript experiments.

    For each trace, the number of selected estimated events equals the number
    of target events exceeding ``truth_threshold``. Matching uses a +/- one
    sample tolerance by default.

    The original top-k definition is retained. When magnitudes tie at the
    cutoff (typically exact zeros), argpartition does not guarantee the
    same indices on every NumPy version. See REPRODUCIBILITY.md.
    """
    estimate = np.asarray(estimate)
    target = np.asarray(target)
    if estimate.ndim == 1:
        estimate = estimate[:, None]
        target = target[:, None]
    values = []
    for trace in range(target.shape[1]):
        target_index = np.where(np.abs(target[:, trace]) >= truth_threshold)[0]
        if len(target_index) == 0:
            continue
        count = len(target_index)
        estimate_index = np.argpartition(
            np.abs(estimate[:, trace]), -min(count, len(estimate[:, trace]))
        )[-min(count, len(estimate[:, trace])) :]
        used: set[int] = set()
        matches = 0
        for event in sorted(estimate_index, key=lambda q: -abs(estimate[q, trace])):
            candidates = [
                target_event
                for target_event in target_index
                if int(target_event) not in used
                and abs(int(target_event) - int(event)) <= tolerance_samples
            ]
            if candidates:
                selected = min(candidates, key=lambda q: abs(int(q) - int(event)))
                used.add(int(selected))
                matches += 1
        precision = matches / max(len(estimate_index), 1)
        recall = matches / max(len(target_index), 1)
        values.append(2.0 * precision * recall / (precision + recall + 1e-12))
    return float(np.mean(values)) if values else 0.0
