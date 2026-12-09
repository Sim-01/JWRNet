"""Add a Marmousi2 realization using the original checkpoint protocol."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from continue_marmousi_training import (REPO, JWRNet, load, make_marmousi2_windows,
    self_supervised_loss, split_marmousi2, write_csv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=REPO / "outputs/marmousi_training")
    args = p.parse_args()
    seed = args.seed
    out = args.out / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = time.perf_counter()
    d = make_marmousi2_windows(REPO / "data/marmousi2/marmousi2_reflectivity_subset_512traces.npz", seed=seed)
    split = split_marmousi2(d)
    rng = np.random.default_rng(seed)
    ti = rng.choice(split["train"], 384, replace=False)
    vi = rng.choice(split["validation"], 96, replace=False)
    partitions = [set(d["trace"][i]) for i in (ti, vi, split["test"])]
    assert all(not a & b for j, a in enumerate(partitions) for b in partitions[j+1:])
    tx, vx = (torch.tensor(d["seismic"][i].T, dtype=torch.float32) for i in (ti, vi))
    ck = load(REPO / "checkpoints/jwrnet/JWRNet_controlled_stationary_seed1703.pt")
    model = JWRNet(mode=ck["mode"], n_blocks=ck["M"], proximal_steps=ck["J"], coupled_step=not ck["softsplit"])
    model.load_state_dict(ck["state"])
    theta = torch.tensor(ck["theta0"], dtype=torch.float32)
    assert float(theta[0]) == 40

    def objective(x):
        r, y, *_ = model(x, theta)
        return self_supervised_loss(y, x, r)

    hist = []

    def train(stage, steps):
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        best, state, stale, chosen = float("inf"), None, 0, None
        for ep in range(1, steps+1):
            model.train()
            loss = objective(tx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            if stage == "initial" or ep % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val = float(objective(vx))
                assert np.isfinite(float(loss)) and np.isfinite(val)
                hist.append(dict(seed=seed, stage=stage, epoch=ep,
                                 train_loss=float(loss.detach()), val_loss=val,
                                 seconds=time.perf_counter()-start))
                if stage == "initial":
                    if val < best-1.e-9:
                        best, state, stale, chosen = val, copy.deepcopy(model.state_dict()), 0, ep
                    else:
                        stale += 1
                    if stale >= 10 and ep >= 20:
                        break
            if ep % 100 == 0 or ep == steps:
                print(seed, stage, ep, "seconds", round(time.perf_counter()-start, 2), flush=True)
        if stage == "initial":
            model.load_state_dict(state)
            print(seed, "initial validation checkpoint", chosen, best, flush=True)
            return chosen

    initial_epoch = train("initial", 50)
    torch.save({**ck, "state": model.state_dict(), "initial_epoch": initial_epoch, "seed": seed},
               out / "initial.pt")
    if not args.base_only:
        train("extension", 1500)
        torch.save({**ck, "state": model.state_dict(), "initial_epoch": initial_epoch,
                    "extra_epochs": 1500, "seed": seed}, out / "epoch_1500.pt")
    write_csv(out / "training_history.csv", hist)


if __name__ == "__main__":
    main()
