"""Evaluate the bundled fixed-frequency LISTA checkpoints on Marmousi2 validation data."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from jwrnet.data import make_marmousi2_windows, split_marmousi2
from jwrnet.lista import ClassicLISTA
from jwrnet.metrics import aligned_nrmse, correlation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/lista_tuning.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset = make_marmousi2_windows("data/marmousi2/marmousi2_reflectivity_subset_512traces.npz")
    validation = split_marmousi2(dataset)["validation"]
    seismic = torch.tensor(dataset["seismic"][validation], dtype=torch.float32)
    rows = []
    for frequency in range(20, 61, 5):
        checkpoint = torch.load(f"checkpoints/lista/model_fixed_{frequency}Hz.pt", map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {"n_stages": 9, "sparse_lambda": 0.005})
        model = ClassicLISTA(checkpoint["operator"], n_stages=int(config["n_stages"]), sparse_lambda=float(config["sparse_lambda"]))
        model.load_state_dict(checkpoint["state"])
        model.eval()
        with torch.no_grad():
            estimate = model(seismic).numpy()
        rows.append({
            "peak_frequency_hz": frequency,
            "validation_reflectivity_NRMSE": aligned_nrmse(estimate, dataset["reflectivity"][validation]),
            "validation_correlation": correlation(estimate, dataset["reflectivity"][validation]),
        })
    frame = pd.DataFrame(rows).sort_values("validation_reflectivity_NRMSE")
    frame.to_csv(args.output, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
