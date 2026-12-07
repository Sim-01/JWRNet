"""Reproduce the Marmousi2 comparison and ablation from frozen checkpoints."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/revision"))
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/marmousi2")
    args = parser.parse_args()
    out = args.out.resolve()
    sys.argv = [sys.argv[0], str(out)]
    import render_e5_results as benchmark

    torch.set_num_threads(3)
    benchmark.marm()
    for name in ("marmousi_mean.csv", "ablation_mean.csv"):
        expected = pd.read_csv(ROOT / "results/reference" / name).set_index("method")
        actual = pd.read_csv(out / "supplementary/results" / name).set_index("method")
        actual = actual.loc[expected.index, expected.columns]
        delta = float(np.max(np.abs(actual.to_numpy() - expected.to_numpy())))
        print(f"{name}: maximum difference from reference = {delta:.3g}")
        if not np.allclose(actual, expected, rtol=2e-5, atol=1e-5):
            raise RuntimeError(f"{name} differs from the reference beyond tolerance")
    print("Outputs:", out)


if __name__ == "__main__":
    main()
