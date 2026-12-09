"""Reproduce Tables 2 and 4 (five realizations) and Fig. 3."""

import argparse
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/revision"))
sys.path.insert(0, str(ROOT / "src"))
from compare_replay import compare_csv

SEEDS = tuple(range(20260731, 20260736))
METRICS = ("reflectivity_nrmse", "corr", "f1", "ssim", "clean_nrmse",
           "wavelet_nrmse", "freq_hz", "freq_abs_error")
REFERENCE = ROOT / "results/reference"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/marmousi2")
    args = parser.parse_args()
    out = args.out.resolve()
    sys.argv = [sys.argv[0], str(out)]
    import render_e5_results as benchmark

    torch.set_num_threads(3)
    benchmark.marm(shared_trace_ylim=True, table_seeds=SEEDS)
    results = out / "supplementary/results"
    for tag in ("marmousi", "ablation"):
        df = pd.read_csv(results / f"{tag}_raw.csv")
        raw_name = f"{tag}_five_raw.csv"
        df.to_csv(results / raw_name, index=False)
        compare_csv(results / raw_name, REFERENCE / raw_name)
        summary = []
        for method, group in df.groupby("method", sort=False):
            if tuple(group.seed) != SEEDS:
                raise ValueError(f"{method} is missing a paired realization")
            row = dict(method=method, n=len(group))
            for metric in METRICS:
                row[metric + "_mean"] = mean(group[metric])
                row[metric + "_sd"] = stdev(group[metric])
            summary.append(row)
        summary_name = f"{tag}_five_mean_sd.csv"
        benchmark.write_csv(results / summary_name, summary)
        compare_csv(results / summary_name, REFERENCE / summary_name)
        if tag == "marmousi":
            marm = df
    for name in ("marmousi_trace_metrics.csv", "marmousi_stress.csv"):
        compare_csv(results / name, REFERENCE / name)

    pairs = []
    by_seed = marm.loc[marm.method == "JWRNet"].set_index("seed")
    for method, group in marm.groupby("method", sort=False):
        if method == "JWRNet":
            continue
        for metric in ("reflectivity_nrmse", "corr", "f1", "ssim", "clean_nrmse", "freq_abs_error"):
            delta = by_seed[metric] - group.set_index("seed")[metric]
            pairs.append(dict(baseline=method, metric=metric, mean=mean(delta), sd=stdev(delta),
                              **{str(seed): delta[seed] for seed in SEEDS}))
    pairs_name = "paired_jwrnet_minus_baseline.csv"
    benchmark.write_csv(results / pairs_name, pairs)
    compare_csv(results / pairs_name, REFERENCE / pairs_name)

    val_rows = []
    for seed in SEEDS:
        data = benchmark.make_marmousi2_windows(
            ROOT / "data/marmousi2/marmousi2_reflectivity_subset_512traces.npz", seed=seed)
        x = data["seismic"][benchmark.split_marmousi2(data)["validation"]].T
        rows = []
        for f in range(20, 61, 5):
            r, y = benchmark.ista(x, benchmark.stationary_operator(256, f))
            score = float(np.mean((x-y)**2) + 1e-4*np.abs(r).mean())
            rows.append(dict(seed=seed, frequency_hz=f, score=score))
        best = min(rows, key=lambda row: row["score"])["frequency_hz"]
        if best != 40:
            raise ValueError(f"Expected validation-only frequency of 40 Hz for seed {seed}")
        val_rows.extend(dict(row, selected=row["frequency_hz"] == best) for row in rows)
    val_name = "validation_frequency.csv"
    benchmark.write_csv(results / val_name, val_rows)
    compare_csv(results / val_name, REFERENCE / val_name)
    print("Outputs:", out)


if __name__ == "__main__":
    main()
