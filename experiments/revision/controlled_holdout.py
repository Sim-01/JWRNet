"""R3-9: train/validate/test solely on disjoint controlled trace partitions."""
from __future__ import annotations

import argparse
import copy
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REFERENCE = REPO / "results/reference/Controlled_holdout"
sys.path.insert(0, str(REPO / "src"))
from continue_marmousi_training import load
from jwrnet.lista import ClassicLISTA
from jwrnet.metrics import aligned_nrmse, correlation, support_recovery_f1
from jwrnet.model import JWRNet, inverse_softplus, self_supervised_loss, soft_threshold
from jwrnet.wavelet import local_frequency_operator, ricker

N = 256
SEEDS = (1701, 1702, 1703)
MODES = ("stationary", "endpoint")
SOURCE_COLS = np.arange(3, 256, 4)
SPLITS = {"train": np.arange(0, 64, 2), "validation": np.arange(1, 64, 4),
          "test": np.arange(3, 64, 4)}
KEYS = ("r_nrmse", "corr", "f1", "w_nrmse", "freq_rmse_hz")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def freq_path(theta):
    return np.linspace(theta[0], theta[-1], N, dtype=np.float32)


@torch.no_grad()
def prepare_bank(mode):
    options = ([(f,) for f in range(20, 61, 5)] if mode == "stationary"
               else list(product(range(40, 61, 5), range(15, 36, 5))))
    bank = []
    for theta in options:
        w = torch.from_numpy(local_frequency_operator(freq_path(theta)))
        step = 0.99 / JWRNet.spectral_lipschitz(w, 15)
        bank.append((theta, w, step))
    return bank


@torch.no_grad()
def choose_theta(x, bank, mode):
    count = min(x.shape[1], 16 if mode == "stationary" else 12)
    xx = x[:, np.linspace(0, x.shape[1]-1, count, dtype=int)]
    costs = []
    for theta, w, step in bank:
        r = torch.zeros_like(xx)
        for _ in range(5):
            r = soft_threshold(r + step * (w.T @ (xx-w@r)), step*0.006)
        loss = 0.5 * (w@r-xx).square().mean() + 0.006 * r.abs().mean()
        costs.append(float(loss))
    return torch.tensor(bank[int(np.argmin(costs))][0], dtype=torch.float32)


def observations(ref, wavelet, seed):
    clean = wavelet @ ref
    rng = np.random.default_rng(seed)
    x = clean.copy()
    for i in range(x.shape[1]):
        power = float(np.mean(clean[:, i]**2))
        if power > 1e-12:
            x[:, i] += rng.normal(0., np.sqrt(power / 10**2.5), N).astype(np.float32)
    scale = np.maximum(np.abs(x).max(axis=0, keepdims=True), 1e-6)
    return x/scale, ref/scale


def train(mode, seed, train_x, train_theta, val_x, val_theta):
    torch.manual_seed(seed)
    model = JWRNet(mode=mode)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    best_loss, best_weights, best_ep, stale = float("inf"), None, None, 0
    logs = []
    for epoch in range(1, 81):
        model.train()
        r, y, *_ = model(train_x, train_theta)
        loss = self_supervised_loss(y, train_x, r)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            r, y, *_ = model(val_x, val_theta)
            v = float(self_supervised_loss(y, val_x, r))
        assert np.isfinite(v)
        if v < best_loss - 1e-9:
            best_loss, best_weights, best_ep, stale = v, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        logs.append(dict(mode=mode, seed=seed, epoch=epoch,
                         train_loss=float(loss.detach()), validation_loss=v,
                         best_epoch_to_date=best_ep))
        if epoch >= 35 and stale >= 15:
            break
    model.load_state_dict(best_weights)
    model.eval().requires_grad_(False)
    return model, best_ep, logs


def prescribed(mode):
    m = JWRNet(mode=mode)
    with torch.no_grad():
        m.alpha_raw.fill_(np.log(.99/(1.5-.99)))
        m.eta_raw.fill_(np.log(.5/(.9-.5)))
        m.lambda_raw[:, 0].copy_(torch.tensor([inverse_softplus(l)
                                               for l in np.geomspace(.01, .001, 9)]))
    return m.eval().requires_grad_(False)


@torch.no_grad()
def ista(x, w):
    x, w = x.double(), w.double()
    step = .99 / torch.linalg.matrix_norm(w, ord=2).square()
    r = torch.zeros_like(x)
    for _ in range(9):
        r = soft_threshold(r + step*(w.T @ (x-w@r)), step*.005)
    return r.numpy()


def stress_plot(model, ref, out, fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true_w = local_frequency_operator(np.full(N, 30., np.float32))
    histories, final_ops = [], []
    with torch.no_grad():
        for seed in SEEDS:
            x, _ = observations(ref, true_w, seed+2000)
            _, _, op, _, _, hist = model(torch.from_numpy(x), torch.tensor([20.]),
                                         return_history=True)
            histories.append([20., *[float(h["theta"][0]) for h in hist]])
            final_ops.append(op.numpy()[92:165, 128])
        op0, _ = model.operator_generator.matrix(torch.tensor([20.]), model.mode)
    trajectory = np.asarray(histories)
    write_csv(out / "initialization_stress_test.csv",
              [dict(noise_seed=seed+2000, **{f"block_{i}": v for i, v in enumerate(h)})
               for seed, h in zip(SEEDS, histories)])
    mu, sd = trajectory[:, -1].mean(), trajectory[:, -1].std(ddof=1)
    if fig:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
        lag = np.arange(-36, 37)*2.
        colors = ["#4c78a8", "#333333", "#e17c05"]
        fig_obj, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
        curves = (op0.numpy()[92:165, 128], ricker(30., lag*.001), np.mean(final_ops, axis=0))
        for y, c, label in zip(curves, colors, ("Initial (20 Hz)", "True (30 Hz)", f"Estimated ({mu:.2f} Hz)")):
            ax0.plot(lag, y, label=label, color=c)
        ax0.axhline(0, color="0.75", lw=.8)
        ax0.set(title="(a) Wavelet comparison", xlabel="Time lag (ms)", ylabel="Normalized amplitude")
        ax0.legend(frameon=False, loc="upper right")
        q = np.arange(10)
        ax1.plot(q, trajectory.mean(axis=0), "o-", color=colors[2], ms=4, label="Mean estimate")
        ax1.fill_between(q, trajectory.min(axis=0), trajectory.max(axis=0), color=colors[2], alpha=.2)
        ax1.axhline(30, color=colors[1], ls="--", lw=1.1, label="True (30 Hz)")
        ax1.set(title="(b) Block-wise frequency recovery", xlabel="Block", ylabel="Peak frequency (Hz)", xticks=q)
        ax1.legend(frameon=False, loc="best")
        fig_obj.savefig(fig)
        plt.close(fig_obj)
    print(f"Held-out initialization stress: {mu:.6f} ± {sd:.6f} Hz")


@torch.no_grad()
def evaluate(mode, seed, x, rr, op, true_path, theta, model, lista, best_ep):
    w50 = lista.operator.detach()
    # The ISTA operator is built directly from the nominal 50-Hz Ricker.
    w_ista = torch.from_numpy(local_frequency_operator(np.full(N, 50., np.float32)))
    r_l = lista(x.T.contiguous()).T.numpy()
    fixed_path = np.full(N, 50., np.float32)
    rows_in = [("LISTA", r_l, w50.numpy(), fixed_path),
               ("ISTA", ista(x, w_ista), w_ista.numpy(), fixed_path)]
    for name, m in (("Joint-ISTA-GN", prescribed(mode)), ("JWRNet", model)):
        r, _, w, path, _, _ = m(x, theta)
        rows_in.append((name, r.numpy(), w.numpy(), path.numpy()))
    rows = []
    for method, r, w, path in rows_in:
        vals = (aligned_nrmse(r, rr), correlation(r, rr), support_recovery_f1(r, rr),
                aligned_nrmse(w, op), float(np.sqrt(np.mean((path-true_path)**2))))
        assert all(np.isfinite(vals))
        rows.append(dict(mode=mode, seed=seed, method=method, n_test=x.shape[1],
                         best_epoch=best_ep if method == "JWRNet" else "",
                         **dict(zip(KEYS, vals))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/table1")
    parser.add_argument("--figure", type=Path, help="Optional alternate destination for Fig. 2")
    parser.add_argument("--retrain", action="store_true", help="Refit all six checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    ref_data = np.load(REPO / "data/controlled/diagnostic_dataset.npz")
    ref = ref_data["reflectivity"][:, SOURCE_COLS].astype(np.float32)
    assert ref.shape == (256, 64)
    assert sorted(np.concatenate(list(SPLITS.values())).tolist()) == list(range(64))
    write_csv(args.out / "trace_split.csv",
              [dict(split=s, sampled_index=int(i), source_column=int(SOURCE_COLS[i]))
               for s, ix in SPLITS.items() for i in ix])
    checkpoint = load(REPO / "artifacts/fair_extension/lista_50Hz/best_val.pt")
    lista = ClassicLISTA(checkpoint["operator"], n_stages=9, sparse_lambda=.005)
    lista.load_state_dict(checkpoint["state"])
    lista.eval().requires_grad_(False)
    u = np.linspace(0, 1, N)
    rows, log, starts = [], [], []
    for mode in MODES:
        path = (np.full(N, 35.) if mode == "stationary" else 50-30*u+5*np.sin(2*np.pi*u)).astype(np.float32)
        w = local_frequency_operator(path)
        bank = prepare_bank(mode)
        for seed in SEEDS:
            noise_seed = seed + (1000 if mode == "endpoint" else 0)
            obs, rr = observations(ref, w, noise_seed)
            x = {s: torch.from_numpy(obs[:, ids].copy()) for s, ids in SPLITS.items()}
            t_train = choose_theta(x["train"], bank, mode)
            t_val = choose_theta(x["validation"], bank, mode)
            name = f"jwrnet_{mode}_{seed}.pt"
            if args.retrain:
                m, best_ep, hist = train(mode, seed, x["train"], t_train, x["validation"], t_val)
                torch.save({"state": m.state_dict(), "mode": mode, "seed": seed, "best_epoch": best_ep},
                           args.out / name)
                log.extend(hist)
            else:
                ck = load(REPO / "checkpoints/controlled_holdout" / name)
                if ck["mode"] != mode or ck["seed"] != seed:
                    raise ValueError(f"Checkpoint metadata do not match {name}")
                m = JWRNet(mode=mode)
                m.load_state_dict(ck["state"])
                m.eval().requires_grad_(False)
                best_ep = ck["best_epoch"]
            # Test observations enter neither the optimizer nor validation.
            t_test = choose_theta(x["test"], bank, mode)
            for s, t in (("train", t_train), ("validation", t_val), ("test", t_test)):
                starts.append(dict(mode=mode, seed=seed, noise_seed=noise_seed, split=s,
                                   theta_start_hz=float(t[0]), theta_end_hz=float(t[-1])))
            rows += evaluate(mode, seed, x["test"], rr[:, SPLITS["test"]], w, path, t_test, m, lista, best_ep)
            if mode == "stationary" and seed == 1703:
                fig = args.figure or args.out / "Fig_2.pdf"
                fig.parent.mkdir(parents=True, exist_ok=True)
                stress_plot(m, ref[:, SPLITS["test"]], args.out, fig)
            print(mode, seed, "selected epoch", best_ep, "test initialization", t_test.tolist(), flush=True)
    assert len(rows) == 24 and all(r["n_test"] == 16 for r in rows)
    summary = []
    for mode in MODES:
        for method in ("LISTA", "ISTA", "Joint-ISTA-GN", "JWRNet"):
            g = [r for r in rows if r["mode"] == mode and r["method"] == method]
            summary.append(dict(mode=mode, method=method, **{
                k: float(np.mean([r[k] for r in g])) for k in KEYS}))
    write_csv(args.out / "test_per_seed.csv", rows)
    write_csv(args.out / "test_means.csv", summary)
    if args.retrain:
        write_csv(args.out / "train_validation_history.csv", log)
    write_csv(args.out / "split_initialization.csv", starts)
    from compare_replay import compare_csv
    for name in ("trace_split.csv", "test_per_seed.csv", "test_means.csv",
                 "split_initialization.csv", "initialization_stress_test.csv"):
        compare_csv(args.out / name, REFERENCE / name)


if __name__ == "__main__":
    main()
