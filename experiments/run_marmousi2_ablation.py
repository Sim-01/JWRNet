"""Reproduce the compact Marmousi2 ablation table from bundled checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jwrnet.data import make_marmousi2_windows, split_marmousi2
from jwrnet.metrics import aligned_nrmse, correlation, relative_nrmse, support_recovery_f1, gain_align
from skimage.metrics import structural_similarity as structural_similarity
from jwrnet.model import JWRNet, soft_threshold


def spectral_lipschitz(operator: torch.Tensor) -> torch.Tensor:
    return JWRNet.spectral_lipschitz(operator)


@torch.no_grad()
def proximal_step(seismic, reflectivity, operator, step, threshold):
    lipschitz = spectral_lipschitz(operator)
    back = operator.T @ seismic / lipschitz
    gram = operator.T @ operator / lipschitz
    latent = reflectivity + step * back - step * (gram @ reflectivity)
    return soft_threshold(latent, threshold / lipschitz)


@torch.no_grad()
def infer_variant(model, theta0, seismic, variant):
    theta = theta0.clone()
    reflectivity = torch.zeros_like(seismic)
    analysis, _, thresholds, wavelet_steps = model.stage_parameters()
    if variant == "full":
        return model(seismic, theta0)[:5]
    if variant == "fixed_wavelet":
        for block in range(9):
            operator, path = model.operator_generator.matrix(theta, model.mode)
            reflectivity = proximal_step(seismic, reflectivity, operator, float(analysis[block, 0]), float(thresholds[block, 0]))
        operator, path = model.operator_generator.matrix(theta, model.mode)
        return reflectivity, operator @ reflectivity, operator, path, theta
    if variant == "sequential":
        for block in range(9):
            operator, path = model.operator_generator.matrix(theta, model.mode)
            reflectivity = proximal_step(seismic, reflectivity, operator, float(analysis[block, 0]), float(thresholds[block, 0]))
        delta = model.gauss_newton_delta(seismic, reflectivity, theta)
        theta = torch.clamp(theta + torch.mean(wavelet_steps) * delta, 15.0, 80.0)
        operator, path = model.operator_generator.matrix(theta, model.mode)
        return reflectivity, operator @ reflectivity, operator, path, theta
    if variant == "fixed_params":
        schedule = np.geomspace(0.01, 0.001, 9)
        for block in range(9):
            operator, path = model.operator_generator.matrix(theta, model.mode)
            reflectivity = proximal_step(seismic, reflectivity, operator, 0.99, float(schedule[block]))
            delta = model.gauss_newton_delta(seismic, reflectivity, theta)
            theta = torch.clamp(theta + 0.5 * delta, 15.0, 80.0)
        operator, path = model.operator_generator.matrix(theta, model.mode)
        return reflectivity, operator @ reflectivity, operator, path, theta
    raise ValueError(variant)



def assemble_section(values, selected_indices, dataset, first_test_trace=320):
    section = np.zeros((1536, 192), dtype=np.float32)
    for row, dataset_index in enumerate(selected_indices):
        trace = int(dataset["trace"][dataset_index] - first_test_trace)
        block = int(dataset["block"][dataset_index])
        section[block * 256 : (block + 1) * 256, trace] = (
            values[row] * dataset["scale"][dataset_index]
        )
    return section


def section_ssim(estimate, target):
    aligned, _ = gain_align(estimate, target)
    limit = max(float(np.percentile(np.abs(target), 99.7)), 1e-8)
    estimate_norm = (np.clip(aligned, -limit, limit) + limit) / (2.0 * limit)
    target_norm = (np.clip(target, -limit, limit) + limit) / (2.0 * limit)
    return float(structural_similarity(target_norm, estimate_norm, data_range=1.0))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    variants = [
        ("Fixed wavelet", "fixed_wavelet"),
        ("Sequential terminal update", "sequential"),
        ("Joint update, fixed stage parameters", "fixed_params"),
        ("Full JWRNet", "full"),
    ]
    rows = []
    for seed in (20260731, 20260732, 20260733):
        dataset = make_marmousi2_windows("data/marmousi2/marmousi2_reflectivity_subset_512traces.npz", seed=seed)
        test_index = split_marmousi2(dataset)["test"]
        checkpoint = torch.load(f"checkpoints/jwrnet/JWRNet_Marmousi2_seed{seed}.pt", map_location="cpu", weights_only=False)
        model = JWRNet(mode=checkpoint["mode"], n_blocks=checkpoint["M"], proximal_steps=checkpoint["J"], coupled_step=not checkpoint["softsplit"])
        model.load_state_dict(checkpoint["state"])
        model.eval()
        theta0 = torch.tensor(checkpoint["theta0"], dtype=torch.float32)

        for label, variant in variants:
            r_hat = np.zeros_like(dataset["reflectivity"][test_index])
            s_hat = np.zeros_like(dataset["noise_free"][test_index])
            frequencies = []
            wavelet = None
            for block in range(6):
                positions = np.where(dataset["block"][test_index] == block)[0]
                selected = test_index[positions]
                seismic = torch.tensor(dataset["seismic"][selected].T, dtype=torch.float32)
                r, s, operator, _, theta = infer_variant(model, theta0, seismic, variant)
                r_hat[positions] = r.numpy().T
                s_hat[positions] = s.numpy().T
                frequencies.append(float(theta[0]))
                wavelet = operator.numpy()
            target_r = dataset["reflectivity"][test_index]
            section_estimate = assemble_section(r_hat, test_index, dataset)
            section_target = assemble_section(target_r, test_index, dataset)
            rows.append({
                "Method": label,
                "Variant": variant,
                "Seed": seed,
                "Reflectivity_NRMSE": aligned_nrmse(r_hat, target_r),
                "Correlation": correlation(r_hat, target_r),
                "Support_recovery_F1": support_recovery_f1(r_hat.T, target_r.T),
                "SSIM": section_ssim(section_estimate, section_target),
                "Noise_free_seismic_NRMSE": relative_nrmse(s_hat, dataset["noise_free"][test_index]),
                "Wavelet_operator_NRMSE": aligned_nrmse(wavelet, dataset["operator_true"]),
                "Estimated_peak_frequency_Hz": float(np.mean(frequencies)),
                "Peak_frequency_error_Hz": abs(float(np.mean(frequencies)) - 35.0),
            })
    raw = pd.DataFrame(rows)
    mean = raw.groupby(["Method", "Variant"], sort=False).mean(numeric_only=True).reset_index()
    std = raw.groupby(["Method", "Variant"], sort=False).std(numeric_only=True).reset_index()
    raw.to_csv(args.output / "ablation_three_seeds_raw.csv", index=False)
    mean.to_csv(args.output / "ablation_three_seeds_mean.csv", index=False)
    std.to_csv(args.output / "ablation_three_seeds_std.csv", index=False)
    print(mean.to_string(index=False))


if __name__ == "__main__":
    main()
