"""Reproduce the self-supervised Marmousi2 JWRNet result for one seed."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jwrnet.data import make_marmousi2_windows, split_marmousi2
from jwrnet.metrics import aligned_nrmse, correlation, relative_nrmse
from jwrnet.model import JWRNet, self_supervised_loss


def infer_by_depth_block(model, dataset, indices, theta0):
    result_r = np.zeros_like(dataset["reflectivity"][indices])
    result_s = np.zeros_like(dataset["noise_free"][indices])
    frequencies = []
    model.eval()
    for block in range(6):
        positions = np.where(dataset["block"][indices] == block)[0]
        selected = indices[positions]
        seismic = torch.tensor(dataset["seismic"][selected].T, dtype=torch.float32)
        with torch.no_grad():
            reflectivity, reconstruction, _, _, theta, _ = model(seismic, theta0)
        result_r[positions] = reflectivity.numpy().T
        result_s[positions] = reconstruction.numpy().T
        frequencies.append(float(theta[0]))
    return result_r, result_s, float(np.mean(frequencies))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("outputs/marmousi2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data_file = Path("data/marmousi2/marmousi2_reflectivity_subset_512traces.npz")
    dataset = make_marmousi2_windows(data_file, seed=args.seed)
    split = split_marmousi2(dataset)
    rng = np.random.default_rng(args.seed)
    training_index = rng.choice(split["train"], 384, replace=False)
    validation_index = rng.choice(split["validation"], 96, replace=False)

    model = JWRNet(mode="stationary", n_blocks=9, proximal_steps=1, coupled_step=True)
    # Controlled-synthetic initialization supplied by the archived checkpoint.
    checkpoint_path = Path("checkpoints/jwrnet/JWRNet_controlled_stationary_seed1703.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state"])
    theta0 = torch.tensor(checkpoint["theta0"], dtype=torch.float32)

    train_seismic = torch.tensor(dataset["seismic"][training_index].T, dtype=torch.float32)
    val_seismic = torch.tensor(dataset["seismic"][validation_index].T, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        reflectivity, reconstruction, _, _, theta, _ = model(train_seismic, theta0)
        loss = self_supervised_loss(reconstruction, train_seismic, reflectivity)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            r_val, s_val, _, _, theta_val, _ = model(val_seismic, theta0)
            val_loss = self_supervised_loss(s_val, val_seismic, r_val)
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "validation_loss": float(val_loss.detach()), "peak_frequency_hz": float(theta_val[0].detach())})
        if float(val_loss) < best_loss - 1e-9:
            best_loss = float(val_loss)
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 10 and epoch >= 20:
            break
    model.load_state_dict(best_state)

    r_hat, s_hat, frequency = infer_by_depth_block(model, dataset, split["test"], theta0)
    target_r = dataset["reflectivity"][split["test"]]
    target_s = dataset["noise_free"][split["test"]]
    metrics = {
        "seed": args.seed,
        "reflectivity_nrmse": aligned_nrmse(r_hat, target_r),
        "correlation": correlation(r_hat, target_r),
        "noise_free_seismic_nrmse": relative_nrmse(s_hat, target_s),
        "estimated_peak_frequency_hz": frequency,
        "peak_frequency_error_hz": abs(frequency - 35.0),
    }
    pd.DataFrame(history).to_csv(args.output / "training_history.csv", index=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "outputs.npz", reflectivity=r_hat, reconstruction=s_hat)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
