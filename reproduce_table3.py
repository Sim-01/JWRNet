"""Re-evaluate the archived SSL-BD and JWRNet comparison."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/revision"))
sys.path.insert(0, str(ROOT / "src"))

from sslbd_fair_marmousi import prepare, shared_phase, Reflectivity, Phase, threshold, conv, spectral_wave
from continue_marmousi_training import load, ssim
from jwrnet.model import JWRNet
from jwrnet.metrics import aligned_nrmse, correlation, support_recovery_f1, relative_nrmse


def metrics(label, r, y, truth, clean, scale):
    rf, tf = np.concatenate(list(r), axis=1), np.concatenate(list(truth), axis=1)
    yf, cf = np.concatenate(list(y), axis=1), np.concatenate(list(clean), axis=1)
    rs = (r * scale[:, None, :]).reshape(-1, r.shape[-1])
    ts = (truth * scale[:, None, :]).reshape(-1, r.shape[-1])
    counts = (np.abs(tf) >= .005).sum(axis=0)
    fewer = int(((rf != 0).sum(axis=0) < counts).sum())
    return dict(method=label, reflectivity_nrmse=aligned_nrmse(rf, tf),
                corr=correlation(rf, tf), f1=support_recovery_f1(rf, tf),
                ssim=float(ssim(rs, ts)), clean_nrmse=relative_nrmse(yf, cf),
                traces_with_zero_fill=fewer)


@torch.no_grad()
def sslbd_infer(x, checkpoint):
    rn, pn = Reflectivity().eval(), Phase(x.shape[1]).eval()
    rn.load_state_dict(checkpoint["reflectivity"])
    pn.load_state_dict(checkpoint["phase"])
    xt = torch.tensor(x)
    allx = np.concatenate(list(x), axis=1)
    w0 = spectral_wave(allx, 101)
    phase, _ = shared_phase(pn, torch.tensor(allx), checkpoint["mode"])
    w = torch.tensor(w0) * torch.cos(phase) + torch.tensor(hilbert(w0).imag.copy()) * torch.sin(phase)
    r = torch.stack([threshold(rn(b[None, None])[0, 0], 0.1) for b in xt])
    y = torch.stack([conv(b, w) for b in r])
    return r.numpy(), y.numpy()


@torch.no_grad()
def jwrnet_infer(x):
    c = load(ROOT / "artifacts/long_training/20260731/epoch_1500.pt")
    net = JWRNet(mode=c["mode"], n_blocks=c["M"], proximal_steps=c["J"],
                 coupled_step=not c["softsplit"])
    net.load_state_dict(c["state"])
    net.eval()
    pairs = [net(torch.tensor(b), torch.tensor([40.0]))[:2] for b in x]
    return tuple(torch.stack([p[i] for p in pairs]).numpy() for i in range(2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/table3")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    data = prepare(20260731, "test")
    x, t, c, sc = (data[k] for k in ("seismic", "reflectivity", "noise_free", "scale"))
    archive = ROOT / "results/reference/SSLBD/Marmousi2"
    with np.load(archive / "results.npz") as z:
        assert np.allclose(x, z["observed"], atol=2e-6, rtol=1e-5)
        assert np.allclose(t, z["truth"], atol=2e-6, rtol=1e-5)
        rows = [metrics("SSL-BD (archived GPU outputs)", z["estimate"],
                        z["reconstruction"], z["truth"], z["clean"], z["scale"])]
    checkpoint = torch.load(ROOT / "checkpoints/sslbd/marmousi2_seed20260731_step10000.pt",
                            map_location="cpu", weights_only=True)
    r, y = sslbd_infer(x, checkpoint)
    rows.append(metrics("SSL-BD (CPU checkpoint replay)", r, y, t, c, sc))
    r, y = jwrnet_infer(x)
    rows.append(metrics("JWRNet", r, y, t, c, sc))
    result = pd.DataFrame(rows)
    result.to_csv(args.out / "table3.csv", index=False)
    logged = pd.read_csv(archive / "history.csv").iloc[-1]
    columns = ["reflectivity_nrmse", "corr", "ssim", "clean_nrmse"]
    np.testing.assert_allclose(result.loc[0, columns].astype(float), logged[columns].astype(float),
                               atol=2e-6, rtol=2e-5)
    # argpartition does not prescribe which equal-magnitude values come first.
    # The thresholded SSL-BD output has many zero ties at the top-k boundary.
    all_columns = ["reflectivity_nrmse", "corr", "f1", "ssim", "clean_nrmse"]
    audit = pd.DataFrame({
        "metric": all_columns,
        "reported_gpu": logged[all_columns].astype(float).to_numpy(),
        "rescored_gpu_arrays": result.loc[0, all_columns].astype(float).to_numpy(),
        "cpu_checkpoint": result.loc[1, all_columns].astype(float).to_numpy(),
    })
    audit.to_csv(args.out / "table3_metric_audit.csv", index=False)
    if not np.isclose(float(result.loc[0, "f1"]), float(logged["f1"]), atol=2e-6):
        print("F1 differs from the historical GPU log; see table3_metric_audit.csv.")
        print("Top-k selection includes tied zero amplitudes in thresholded SSL-BD.")
    print(result.to_string(index=False))
    print("CPU replay and archived GPU scoring are reported separately.")


if __name__ == "__main__":
    main()
