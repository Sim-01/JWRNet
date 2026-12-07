"""Controlled stationary and time-varying wavelet benchmarks."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/revision"))
sys.path.insert(0, str(ROOT / "src"))

from initialization_diagnostic import bank, prepare, model, eval_one, SEEDS, U, REF
from continue_marmousi_training import load
from jwrnet.field import configure_field_model
from jwrnet.lista import ClassicLISTA
from jwrnet.model import JWRNet, self_supervised_loss
from jwrnet.metrics import aligned_nrmse, correlation, support_recovery_f1


def train_controlled(x, theta, mode, seed, epochs):
    """Repeat the documented training protocol when original weights are absent."""
    torch.manual_seed(seed)
    net = JWRNet(mode=mode, n_blocks=9, proximal_steps=1, coupled_step=True)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    train, val = x[:, ::2], x[:, 1::2]
    best, stale, state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        r, y, *_ = net(train, theta)
        loss = self_supervised_loss(y, train, r)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            r, y, *_ = net(val, theta)
            objective = float(self_supervised_loss(y, val, r))
        if objective < best:
            best, stale = objective, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
        if epoch >= 35 and stale >= 15:
            break
    net.load_state_dict(state)
    return net.eval()


def fixed_metrics(r, w, truth, wtrue, path):
    return {
        "reflectivity_nrmse": aligned_nrmse(r, truth),
        "corr": correlation(r, truth),
        "f1": support_recovery_f1(r, truth),
        "wavelet_nrmse": aligned_nrmse(w, wtrue),
        "freq_rmse": float(np.sqrt(np.mean((50.0 - path) ** 2))),
    }


def operator64(path):
    """Original double-precision operator used in the ISTA baseline."""
    n = len(path)
    lags = np.arange(-36, 37) * 0.002
    a = (np.pi * np.asarray(path)[:, None] * lags[None, :]) ** 2
    kernels = (1 - 2 * a) * np.exp(-a)
    kernels /= np.max(np.abs(kernels), axis=1, keepdims=True) + 1e-12
    w = np.zeros((n, n), dtype=np.float64)
    for col in range(n):
        start, stop = max(0, col - 36), min(n, col + 37)
        w[start:stop, col] = kernels[col, start-col+36:stop-col+36]
    return w


def ista_original(path, seed):
    wtrue = operator64(path)
    w = operator64(np.full(256, 50.0))
    ref = REF.astype(np.float64)
    clean = wtrue @ ref
    x = clean.copy()
    rng = np.random.default_rng(seed)
    for trace in range(x.shape[1]):
        power = float(np.mean(clean[:, trace] ** 2))
        if power > 1e-12:
            x[:, trace] += rng.normal(0, np.sqrt(power / 10**2.5), x.shape[0])
    scale = np.maximum(abs(x).max(axis=0, keepdims=True), 1e-6)
    x /= scale
    r = np.zeros_like(x)
    step = .99 / np.linalg.norm(w, ord=2) ** 2
    for _ in range(9):
        z = r - step * (w.T @ (w @ r - x))
        r = np.sign(z) * np.maximum(abs(z) - step * .005, 0)
    return fixed_metrics(r, w, ref / scale, wtrue, path)


def joint_metrics(net, x, truth, clean, wtrue, path, theta):
    row, _, _ = eval_one(net, x, truth, clean, wtrue, path, theta)
    return {
        "reflectivity_nrmse": row["R_NRMSE"],
        "corr": row["corr"],
        "f1": row["F1"],
        "wavelet_nrmse": row["W_NRMSE"],
        "freq_rmse": row["final_freq_RMSE"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true",
                        help="Repeat the controlled training protocol instead of loading its reproduced weights.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/table1")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    checkpoint = load(ROOT / "artifacts/fair_extension/lista_50Hz/best_val.pt")
    lista = ClassicLISTA(checkpoint["operator"], n_stages=9, sparse_lambda=0.005)
    lista.load_state_dict(checkpoint["state"])
    lista.eval()
    rows = []
    cases = [
        ("Stationary", "stationary", np.full(256, 35.0)),
        ("Time-varying", "endpoint", 50 - 30 * U + 5 * np.sin(2 * np.pi * U)),
    ]
    for scenario, mode, path in cases:
        for seed in SEEDS:
            noise_seed = seed + (1000 if mode == "endpoint" else 0)
            x, truth, clean, wtrue = prepare(path, noise_seed)
            theta, _ = bank(x, mode, 5.0)
            with torch.no_grad():
                r_lista = lista(x.T.contiguous()).T.numpy()
            fixed = configure_field_model().eval()
            fixed.mode = mode
            for label, metrics in (
                ("ISTA", ista_original(path, noise_seed)),
                ("LISTA", fixed_metrics(r_lista, lista.operator.numpy(), truth, wtrue, path)),
                ("Joint-ISTA-GN", joint_metrics(fixed, x, truth, clean, wtrue, path, theta)),
                ("JWRNet (frozen seed 1703)",
                 joint_metrics(model(mode), x, truth, clean, wtrue, path, theta)),
            ):
                rows.append(dict(scenario=scenario, seed=seed, method=label, **metrics))
            if args.retrain:
                net = train_controlled(x, torch.tensor(theta, dtype=torch.float32),
                                       mode, seed, args.epochs)
                torch.save({"state": net.state_dict(), "mode": mode,
                            "M": 9, "J": 1, "softsplit": False,
                            "theta0": [float(v) for v in theta]}, args.out / f"new_{mode}_{seed}.pt")
            else:
                checkpoint_path = ROOT / "checkpoints/controlled_reproduced" / f"new_{mode}_{seed}.pt"
                ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                net = JWRNet(mode=mode, n_blocks=9, proximal_steps=1, coupled_step=True)
                net.load_state_dict(ck["state"])
                net.eval()
                assert tuple(ck["theta0"]) == tuple(theta)
            rows.append(dict(scenario=scenario, seed=seed, method="JWRNet",
                             **joint_metrics(net, x, truth, clean, wtrue, path, theta)))
    raw = pd.DataFrame(rows)
    means = raw.drop(columns="seed").groupby(["scenario", "method"], sort=False).mean().reset_index()
    raw.to_csv(args.out / "table1_recomputed_raw.csv", index=False)
    means.to_csv(args.out / "table1_recomputed_mean.csv", index=False)

    # Reproduced mode-specific weights are separate from the originally
    # distributed stationary checkpoint.
    reference = pd.read_csv(ROOT / "results/reference/table1_reported.csv")
    comparison = reference.merge(means, on=["scenario", "method"], how="left",
                                 suffixes=("_reported", "_recomputed"))
    comparison.to_csv(args.out / "table1_comparison.csv", index=False)
    print(means.to_string(index=False))
    print("Reported means: results/reference/table1_reported.csv")
    print("JWRNet uses separately reproduced mode-specific checkpoints.")
    print("The frozen seed-1703 row is an additional sensitivity diagnostic.")


if __name__ == "__main__":
    main()
