"""2D penalty-weight sweep on the WeatherBench precipitation task (the big tuning run).

For the 4x4 TV-Mask we sweep the sparsity weight lambda_sp and the TV weight lambda_tv on a grid,
training the gated CNN at each (lambda_sp, lambda_tv) over several seeds. We record, per fit:
  - val / test AUROC          (predictive skill; val drives the stability-selection rule)
  - mask AREA  = mean(m)      (how much field is used -> priced by lambda_sp)
  - mask PERIM = mean |Dm|    (boundary roughness / total variation -> priced by lambda_tv)
  - binary area/perimeter at threshold 0.5 (area+perimeter prior reading)
  - AGREEMENT  = corr(|m|, |corr-reference|)  (faithfulness proxy)
This lets us show how the weights (and their ratio) trade area vs. compactness vs. skill, and to
pick the simplest stable mask whose validation AUROC is within 1 SE of the best (stability selection).

Outputs results/wb_precip_lambda.csv (one row per pair-seed) and results/wb_precip_lambda_maps.npz
(seed-averaged mask per pair, for a grid-of-masks figure).

Usage:  .venv/bin/python masking/wb_precip_lambda.py --seeds 3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sst_masking import MaskGate  # noqa: E402
from masking.wb_mask import GatedFlatCNN  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
SP_GRID = [0.0, 1e-3, 1e-2, 1e-1]
TV_GRID = [0.0, 1e-2, 5e-2, 2e-1]
TILE = 4


def mask_metrics(m, refabs):
    area = float(m.mean())
    perim = float((np.abs(m[:, 1:] - m[:, :-1]).sum() + np.abs(m[1:, :] - m[:-1, :]).sum()) / m.size)
    b = (m > 0.5).astype(np.float32)
    area_bin = float(b.mean())
    perim_bin = float((np.abs(b[:, 1:] - b[:, :-1]).sum() + np.abs(b[1:, :] - b[:-1, :]).sum()))
    agree = float(np.corrcoef(np.abs(m).ravel(), refabs.ravel())[0, 1]) if m.std() > 1e-8 else 0.0
    return area, perim, area_bin, perim_bin, agree


def fit(lam_sp, lam_tv, X, y, a, b, seed, epochs=40, bs=64):
    H, W = X.shape[2], X.shape[3]
    Xtr = torch.tensor(X[:a]); ytr = torch.tensor(y[:a]).view(-1, 1)
    Xva, yva, Xte, yte = X[a:b], y[a:b], X[b:], y[b:]
    torch.manual_seed(seed); np.random.seed(seed)
    gate = MaskGate(H, W, TILE); model = GatedFlatCNN(H, W, gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    best = {"va": -1}
    for ep in range(epochs):
        gate.tau = 2.0 - 1.99 * (ep / (epochs - 1))
        model.train()
        for i in torch.randperm(a).split(bs):
            loss = bce(model(Xtr[i]), ytr[i]) + gate.penalty(lam_sp, lam_tv)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Xva))).numpy().ravel()
        va = roc_auc_score(yva, pv) if len(np.unique(yva)) > 1 else 0.5
        if va > best["va"]:
            with torch.no_grad():
                pt = torch.sigmoid(model(torch.tensor(Xte))).numpy().ravel()
            best = {"va": va, "test": roc_auc_score(yte, pt), "map": gate.map().detach().cpu().numpy()}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--lead-days", type=int, default=2)
    args = ap.parse_args()
    d = np.load(ZCACHE); z, month = d["z"], d["month"]
    precip = np.load(PCACHE)["precip"]
    T = min(len(z), len(precip)); z, month, precip = z[:T], month[:T], precip[:T]
    ntr = int(0.8 * T)
    clim = np.stack([z[:ntr][month[:ntr] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32)
    k = args.lead_days * 4
    ptgt = precip[k:]; X = anom[:len(ptgt), None]
    N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
    y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32)
    Xc = X[:a, 0].reshape(a, -1)
    refabs = np.abs(np.corrcoef(np.vstack([Xc.T, ptgt[:a]]))[-1, :-1]).reshape(X.shape[2], X.shape[3])
    print(f"lambda sweep | 4x4 TV-Mask, {len(SP_GRID)}x{len(TV_GRID)} grid, {args.seeds} seeds, N={N}", flush=True)

    rows, maps = [], {}
    t0 = time.time()
    for sp in SP_GRID:
        for tv in TV_GRID:
            seed_maps = []
            for s in range(args.seeds):
                r = fit(sp, tv, X, y, a, b, s)
                ar, pe, arb, peb, ag = mask_metrics(r["map"], refabs)
                rows.append({"lam_sp": sp, "lam_tv": tv, "seed": s, "val_auroc": r["va"],
                             "test_auroc": r["test"], "area": ar, "perim": pe, "area_bin": arb,
                             "perim_bin": peb, "agreement": ag})
                seed_maps.append(r["map"])
            maps[f"sp{sp}_tv{tv}"] = np.mean(seed_maps, 0)
            sub = [row for row in rows if row["lam_sp"] == sp and row["lam_tv"] == tv]
            print(f"  sp={sp:<6} tv={tv:<6} | test AUROC {np.mean([x['test_auroc'] for x in sub]):.3f} "
                  f"area {np.mean([x['area'] for x in sub]):.3f} perim {np.mean([x['perim'] for x in sub]):.3f} "
                  f"agree {np.mean([x['agreement'] for x in sub]):+.3f}  ({time.time()-t0:.0f}s)", flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "wb_precip_lambda.csv", index=False)
    np.savez(REPO / "results" / "wb_precip_lambda_maps.npz", refabs=refabs,
             sp_grid=np.array(SP_GRID), tv_grid=np.array(TV_GRID), **maps)
    print(f"\nTotal {time.time()-t0:.0f}s -> results/wb_precip_lambda.csv (+maps.npz)")


if __name__ == "__main__":
    main()
