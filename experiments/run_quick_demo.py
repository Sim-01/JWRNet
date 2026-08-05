"""Small smoke demo that runs without training."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from jwrnet import JWRNet, stationary_operator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/jwrnet/JWRNet_Marmousi2_seed20260731.pt"))
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    reflectivity = np.zeros((256, 16), dtype=np.float32)
    for trace in range(reflectivity.shape[1]):
        indices = rng.choice(256, 8, replace=False)
        reflectivity[indices, trace] = rng.uniform(-1.0, 1.0, len(indices))
    seismic = stationary_operator(256, 35.0) @ reflectivity

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = JWRNet(mode=checkpoint["mode"], n_blocks=checkpoint["M"], proximal_steps=checkpoint["J"], coupled_step=not checkpoint["softsplit"])
    model.load_state_dict(checkpoint["state"])
    model.eval()
    with torch.no_grad():
        estimate, reconstruction, _, _, theta, _ = model(
            torch.tensor(seismic), torch.tensor(checkpoint["theta0"], dtype=torch.float32)
        )
    print(f"input shape: {tuple(seismic.shape)}")
    print(f"reflectivity shape: {tuple(estimate.shape)}")
    print(f"estimated peak frequency: {float(theta[0]):.3f} Hz")
    print(f"relative reconstruction residual: {torch.linalg.vector_norm(reconstruction-torch.tensor(seismic))/torch.linalg.vector_norm(torch.tensor(seismic)):.6f}")


if __name__ == "__main__":
    main()
