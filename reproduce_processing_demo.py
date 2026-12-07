"""Apply the field processing chain to a public Marmousi2 example."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/revision"))
sys.path.insert(0, str(ROOT / "src"))

from continue_marmousi_training import load
from verify_native_torch import ista
from jwrnet.field import configure_field_model, load_section, select_initial_frequency, window_starts
from jwrnet.lista import ClassicLISTA
from jwrnet.metrics import aligned_nrmse, correlation
from jwrnet.model import JWRNet
from jwrnet.wavelet import stationary_operator
from preview_thesis_wavelets import ricker, ormsby, rms
from preview_broadband import gain
from render_e4_figures import sp, stat


def demo_section(seed=20260731):
    source = ROOT / "data/marmousi2/marmousi2_reflectivity_subset_512traces.npz"
    with np.load(source) as data:
        reflectivity = data["reflectivity_raw"][:1536, 320:512].astype(np.float32)
    clean = fftconvolve(reflectivity, ricker(35)[:, None], mode="same", axes=0)
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(np.mean(clean**2, axis=0) / 10**2.5)
    noisy = clean + rng.standard_normal(clean.shape) * sigma[None, :]
    return noisy.astype(np.float32), reflectivity


@torch.no_grad()
def process(x):
    checkpoint = load(ROOT / "artifacts/long_training/20260731/epoch_1500.pt")
    net = JWRNet(mode=checkpoint["mode"], n_blocks=checkpoint["M"],
                 proximal_steps=checkpoint["J"], coupled_step=not checkpoint["softsplit"])
    net.load_state_dict(checkpoint["state"])
    net.eval()
    bank_model = configure_field_model().eval()
    candidates = tuple(range(20, 61, 5))
    lista_models = {}
    for f in candidates:
        # Frequencies not used by field comparisons retain their original LISTA weights.
        extended = ROOT / f"artifacts/fair_extension/lista_{f}Hz/best_val.pt"
        path = extended if extended.exists() else ROOT / f"checkpoints/lista/model_fixed_{f}Hz.pt"
        ck = load(path)
        lm = ClassicLISTA(ck["operator"], n_stages=9, sparse_lambda=0.005)
        lm.load_state_dict(ck["state"])
        lista_models[f] = lm.eval()
    n, m = x.shape
    starts = window_starts(n, 256, 128)
    padded = np.pad(x, ((0, max(0, 256 - n)), (0, 0)))
    taper = np.hanning(258)[1:-1, None]
    denominator = np.zeros((len(padded), 1))
    names = ("ISTA", "LISTA", "JWRNet")
    rsum = {name: np.zeros_like(padded, dtype=float) for name in names}
    ysum = {name: np.zeros_like(padded, dtype=float) for name in names}
    ids = np.unique(np.rint(np.linspace(0, m - 1, min(32, m))).astype(int))
    windows = []
    for start in starts:
        sl = slice(start, start + 256)
        segment = padded[sl]
        scale = np.maximum(abs(segment).max(axis=0, keepdims=True), 1e-6)
        z = segment / scale
        t = torch.tensor(z, dtype=torch.float32)
        f = int(select_initial_frequency(bank_model, t[:, ids], candidates))
        ri, yi = ista(z, stationary_operator(256, f))
        lm = lista_models[f]
        rl = lm(t.T.contiguous()).T
        yl = lm.operator @ rl
        rj, yj, _, _, theta, _ = net(t, torch.tensor([float(f)]))
        for name, r, y in (
            ("ISTA", ri, yi),
            ("LISTA", rl.numpy(), yl.numpy()),
            ("JWRNet", rj.numpy(), yj.numpy()),
        ):
            rsum[name][sl] += r * scale * taper
            ysum[name][sl] += y * scale * taper
        denominator[sl] += taper
        windows.append(dict(start_sample=start, initial_grid_hz=f,
                            jwrnet_final_grid_hz=float(theta[0]),
                            initial_cycles_per_sample=f * 0.002,
                            final_cycles_per_sample=float(theta[0]) * 0.002))
    assert np.all(denominator[:n] > 0)
    return ({k: (rsum[k] / denominator)[:n] for k in names},
            {k: (ysum[k] / denominator)[:n] for k in names}, windows)


def analyze(x, estimates, native, out):
    target = ormsby(10, 25, 130, 160)
    common = {"Observed": x}
    common.update({name: fftconvolve(r, target[:, None], mode="same", axes=0)
                   for name, r in estimates.items()})
    display = {}
    rows = []
    for name, z in common.items():
        # Display-only whole-section RMS scaling; native fit uses one LS gain.
        display[name] = z * rms(x) / max(rms(z), 1e-20)
        centroid, lo, hi, bandwidth, high = stat(z)
        row = dict(method=name, centroid_cycles_per_sample=centroid * .002,
                   f05_cycles_per_sample=lo * .002, f95_cycles_per_sample=hi * .002,
                   central90_bandwidth_cycles_per_sample=bandwidth * .002,
                   power_above0p12_percent=high)
        if name in native:
            row.update(native_gain=float(gain(native[name], x)),
                       native_aligned_nrmse=aligned_nrmse(native[name], x),
                       native_correlation=correlation(native[name], x))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "processing_metrics.csv", index=False)
    fig, axes = plt.subplots(1, len(display), figsize=(12, 6), sharey=True,
                             layout="constrained")
    clip = np.percentile(abs(x), 99.5)
    for ax, (name, image) in zip(axes, display.items()):
        ax.imshow(image, cmap="gray", aspect="auto", vmin=-clip, vmax=clip)
        ax.set_title(name)
        ax.set_xlabel("Trace")
    axes[0].set_ylabel("Time sample")
    fig.savefig(out / "common_target_sections.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, z in common.items():
        f, p = sp(z)
        amplitude = np.sqrt(p)
        ax.plot(f * .002, amplitude / max(amplitude.max(), 1e-20), label=name)
    ax.set(xlim=(0, .36), xlabel="Frequency (cycles/sample)", ylabel="Normalized RMS amplitude")
    ax.legend(frameon=False)
    fig.savefig(out / "spectra.png", dpi=200)
    plt.close(fig)
    return common, display


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Optional local samples-by-traces NPY/NPZ array")
    parser.add_argument("--array-key")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/processing_demo")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    if args.input:
        x, truth = load_section(args.input, args.array_key), None
    else:
        x, truth = demo_section()
    estimates, native, windows = process(x)
    common, display = analyze(x, estimates, native, args.out)
    pd.DataFrame(windows).to_csv(args.out / "windows.csv", index=False)
    arrays = {"observed": x}
    if truth is not None:
        arrays["reference_reflectivity"] = truth
    for name in estimates:
        arrays[f"{name}_reflectivity"] = estimates[name]
        arrays[f"{name}_native"] = native[name]
        arrays[f"{name}_common_target"] = common[name]
    np.savez_compressed(args.out / "processing_arrays.npz", **arrays)
    print(f"Processed {x.shape}: {len(windows)} windows. Outputs: {args.out}")


if __name__ == "__main__":
    main()
