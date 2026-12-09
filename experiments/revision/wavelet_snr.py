"""Extend Table S4 with a paired wavelet-by-SNR sweep, with no model refitting."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from diagnostic_helpers import (
    REF, aligned_nrmse, cached_data, flat, model, obs, predict,
    relative_nrmse, support_recovery_f1, wavelet_cases,
)

LEVELS = (15, 20, 25, 30)
METRICS = ("R_NRMSE", "R_raw_NRMSE", "F1", "clean_NRMSE", "obs_NRMSE")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_anchor(rows):
    with (REF / "synthetic_raw.csv").open(newline="") as f:
        archived = {(r["dataset"], r["case"]): r for r in csv.DictReader(f)
                    if r["variant"] == "Original" and r["case"].endswith("_25dB")}
    anchor = {(r["dataset"], r["wavelet"] + "_25dB"): r for r in rows if r["snr_db"] == 25}
    assert len(archived) == len(anchor) == 35 and archived.keys() == anchor.keys()
    diff = max(abs(row[k] - float(archived[key][k])) for key, row in anchor.items()
               for k in METRICS)
    assert diff < 1e-6, f"25-dB replay mismatch: {diff:g}"
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/wavelet_snr")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jm = model()
    ref_data = cached_data()
    # Keep the case indices from S4 to reproduce the archived 25-dB draws.
    wavelets = [(i, name.removesuffix("_25dB"), w)
                for i, (name, w, snr) in enumerate(wavelet_cases()) if snr == 25]
    rows = []
    for i, (dataset, ref) in enumerate(ref_data.items()):
        for j, name, w in wavelets:
            seed = 91001 + 10000*i + 100*j + 25
            for snr in LEVELS:
                # Same standardized draw across SNR within this section and wavelet.
                r0, clean, x, _ = obs(ref, w, snr, seed)
                estimates = [predict("JWRNet", b, 40, jm, None, None) for b in x]
                r, y = (np.stack([p[k] for p in estimates]) for k in (0, 1))
                row = dict(dataset=dataset, wavelet=name, snr_db=snr, noise_seed=seed,
                           R_NRMSE=aligned_nrmse(flat(r), flat(r0)),
                           R_raw_NRMSE=relative_nrmse(flat(r), flat(r0)),
                           F1=support_recovery_f1(flat(r), flat(r0)),
                           clean_NRMSE=relative_nrmse(y, clean),
                           obs_NRMSE=relative_nrmse(y, x))
                assert all(np.isfinite(row[k]) for k in METRICS)
                rows.append(row)
        print(dataset, len(rows), "cases", flush=True)
    assert len(rows) == len(ref_data)*len(wavelets)*len(LEVELS) == 140
    diff = check_anchor(rows)
    summary, paired = [], []
    for _, name, _ in wavelets:
        anchor = {r["dataset"]: r for r in rows if r["wavelet"] == name and r["snr_db"] == 25}
        for snr in LEVELS:
            group = [r for r in rows if r["wavelet"] == name and r["snr_db"] == snr]
            assert len(group) == 5
            common = dict(wavelet=name, snr_db=snr, n_sections=len(group))
            avg = dict(common)
            delta = dict(common)
            for k in METRICS:
                v = [r[k] for r in group]
                avg[k+"_mean"] = float(np.mean(v))
                avg[k+"_sd_sections"] = float(np.std(v, ddof=1))
                d = [r[k] - anchor[r["dataset"]][k] for r in group]
                delta[k+"_mean_delta_vs_25db"] = float(np.mean(d))
                delta[k+"_positive_sections"] = int(sum(value > 0 for value in d))
            summary.append(avg)
            paired.append(delta)
    write_rows(args.out / "wavelet_snr_raw.csv", rows)
    write_rows(args.out / "wavelet_snr_summary.csv", summary)
    write_rows(args.out / "wavelet_snr_paired_vs25.csv", paired)
    from compare_replay import compare_csv
    for name in ("wavelet_snr_raw.csv", "wavelet_snr_summary.csv", "wavelet_snr_paired_vs25.csv"):
        compare_csv(args.out / name, ROOT / "results/reference/Wavelet_SNR" / name)
    print(f"25-dB archive: 35 cases, max absolute difference {diff:.3g}; "
          f"total {time.perf_counter()-t0:.2f} s", flush=True)


if __name__ == "__main__":
    main()
