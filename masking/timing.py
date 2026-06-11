"""Compute-time experiments highlighting the tiling advantage.

(A) HIGH-RES tiling demo: isolate the mask machinery (build mask, apply, TV+sparsity penalty,
    backward) and time it per iteration as input resolution grows, for pixel vs K x K tiles. The
    pixel mask's parameter count and TV cost scale with the number of pixels; a K x K tile cuts both
    by ~K^2, so the pixel curve explodes with resolution while tiled stays flat.
(B) WeatherBench per-method wall-clock: time one fit of the TV-Mask (pixel / 2x2 / 4x4) and the
    L0 / STG gates, and the ungated model + post-hoc attribution, on the cached 64x32 field.

Writes results/timing_tiling.csv and results/timing_wb.csv.

Usage:  .venv/bin/python masking/timing.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sst_masking import MaskGate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
torch.manual_seed(0); np.random.seed(0)


def time_mask_machinery(H, W, tile, iters=30, bs=16):
    """ms per iteration of: build mask -> apply -> sparsity+TV penalty -> backward."""
    g = MaskGate(H, W, tile)
    opt = torch.optim.Adam(g.parameters(), lr=1e-3)
    x = torch.randn(bs, 1, H, W)
    for _ in range(3):                                   # warmup
        xm, m = g(x); loss = (xm.mean()) + g.penalty(1e-2, 5e-2)
        opt.zero_grad(); loss.backward(); opt.step()
    t0 = time.time()
    for _ in range(iters):
        xm, m = g(x); loss = (xm.mean()) + g.penalty(1e-2, 5e-2)
        opt.zero_grad(); loss.backward(); opt.step()
    ms = 1000 * (time.time() - t0) / iters
    nparam = sum(p.numel() for p in g.parameters())
    return ms, nparam


def part_a():
    rows = []
    print("(A) mask-machinery time (ms/iter) vs resolution and tile:")
    print(f"{'res':>7} | " + "  ".join(f"tile{t}" for t in (1, 2, 4, 8)))
    for R in (32, 64, 128, 256, 512):
        cells = []
        for tile in (1, 2, 4, 8):
            ms, npar = time_mask_machinery(R, R, tile)
            rows.append({"res": R, "tile": tile, "ms_per_iter": ms, "mask_params": npar})
            cells.append(f"{ms:7.1f}")
        print(f"{R:>4}x{R:<3}| " + "  ".join(cells), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "timing_tiling.csv", index=False)


# ---------- (B) WeatherBench per-method one-fit wall-clock ----------
def part_b():
    from masking.wb_mask import GatedFlatCNN, fit, posthoc  # noqa: E402
    from masking.sim_attribution_benchmark import L0Gate, STGGate  # noqa: E402
    from masking.wb_precip_lambda import fit as fit_mask  # parameterized (lam_sp, lam_tv)
    ZC = np.load(REPO / "results" / "wb_z500.npz"); precip = np.load(REPO / "results" / "wb_precip_box.npz")["precip"]
    z, month = ZC["z"], ZC["month"]; T = min(len(z), len(precip)); z, month, precip = z[:T], month[:T], precip[:T]
    ntr = int(0.8 * T); clim = np.stack([z[:ntr][month[:ntr] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32); k = 8
    ptgt = precip[k:]; X = anom[:len(ptgt), None]; N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
    y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32); H, W = X.shape[2], X.shape[3]
    rows = []
    print("\n(B) WeatherBench one-fit wall-clock (64x32):")
    # in-model: TV-Mask pixel/2x2/4x4 via parameterized fit (tile set inside fit_mask = 4); time pixel/2/4 here
    from masking.sst_masking import MaskGate
    import torch.nn as nn

    def fit_tile(tile, seed=0, epochs=40, bs=64):
        Xtr = torch.tensor(X[:a]); ytr = torch.tensor(y[:a]).view(-1, 1)
        torch.manual_seed(seed); np.random.seed(seed)
        g = MaskGate(H, W, tile); model = GatedFlatCNN(H, W, g)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
        t0 = time.time()
        for ep in range(epochs):
            g.tau = 2.0 - 1.99 * (ep / (epochs - 1)); model.train()
            for i in torch.randperm(a).split(bs):
                loss = bce(model(Xtr[i]), ytr[i]) + g.penalty(1e-2, 5e-2)
                opt.zero_grad(); loss.backward(); opt.step()
        return time.time() - t0

    for tile, nm in [(1, "TV-Mask pixel"), (2, "TV-Mask 2x2"), (4, "TV-Mask 4x4")]:
        t = fit_tile(tile); rows.append({"method": nm, "seconds": t}); print(f"  {nm:<16}{t:8.1f}s", flush=True)
    # L0 / STG (one fit each) via wb_mask.fit
    from masking.wb_mask import fit as wbfit
    for nm, mk in [("L0 gate", lambda Hh, Ww: L0Gate(Hh, Ww)), ("STG gate", lambda Hh, Ww: STGGate(Hh, Ww))]:
        t0 = time.time(); wbfit(mk, X, y, a, b, 0); t = time.time() - t0
        rows.append({"method": nm, "seconds": t}); print(f"  {nm:<16}{t:8.1f}s", flush=True)
    # ungated + post-hoc (training once, then attribution)
    t0 = time.time(); ung = wbfit(None, X, y, a, b, 0); t_tr = time.time() - t0
    t0 = time.time(); posthoc(ung["model"], X[b:b + 400], np.zeros((H, W))); t_ph = time.time() - t0
    rows.append({"method": "ungated (train)", "seconds": t_tr})
    rows.append({"method": "post-hoc (attribution)", "seconds": t_ph})
    print(f"  {'ungated (train)':<16}{t_tr:8.1f}s\n  {'post-hoc attr':<16}{t_ph:8.1f}s", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "timing_wb.csv", index=False)


if __name__ == "__main__":
    t0 = time.time()
    part_a()
    part_b()
    print(f"\nTotal {time.time()-t0:.0f}s -> results/timing_tiling.csv, results/timing_wb.csv")
