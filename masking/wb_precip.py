"""Precipitation target: the most-nonlinear test for a bigger CNN-over-linear margin.

Predict whether the target region gets top-tercile 24h PRECIPITATION `lead` days ahead, from the
cached GLOBAL Z500 anomaly field at time t. Precip (thresholded, convective) is far more nonlinear
than Z500-tendency, so the CNN's edge over linear should widen if anything will widen it.

Only the target-region precip series is downloaded (small); the global Z500 input reuses the cache.

Usage:  .venv/bin/python masking/wb_precip.py --lead-days 2 --seeds 2
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
TGT_LAT, TGT_LON = (40, 58), (200, 245)
PATH = "gs://weatherbench2/datasets/era5/1959-2022-6h-64x32_equiangular_conservative.zarr"


def get_precip():
    if PCACHE.exists():
        return np.load(PCACHE)["precip"]
    import xarray as xr
    ds = xr.open_zarr(PATH, storage_options={"token": "anon"}, chunks={"time": 4096})
    p = ds["total_precipitation_24hr"].sel(time=slice("2010-01-01", "2021-12-31"))
    p = p.sel(latitude=slice(TGT_LAT[0], TGT_LAT[1]), longitude=slice(TGT_LON[0], TGT_LON[1]))
    print("pulling target-region precip ...")
    t = time.time(); arr = p.mean(["latitude", "longitude"]).values.astype("float32")
    print(f"  pulled {arr.shape} in {time.time()-t:.0f}s")
    np.savez(PCACHE, precip=arr)
    return arr


class CNN(nn.Module):
    def __init__(self, H, W, channels=(16, 32)):
        super().__init__()
        chs = [1] + list(channels); layers = []
        for i in range(len(chs) - 1):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, padding=1), nn.BatchNorm2d(chs[i + 1]), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            fd = self.features(torch.zeros(1, 1, H, W)).flatten(1).shape[1]
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(fd, 1))

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def fit_cnn(X, y, a, b, seed, epochs=40, bs=64):
    Xtr = torch.tensor(X[:a]); ytr = torch.tensor(y[:a]).view(-1, 1)
    Xva, yva, Xte, yte = X[a:b], y[a:b], X[b:], y[b:]
    torch.manual_seed(seed); np.random.seed(seed)
    model = CNN(X.shape[2], X.shape[3]); opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    best_va, best_te = -1, float("nan")
    for ep in range(epochs):
        model.train()
        for i in torch.randperm(a).split(bs):
            loss = bce(model(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Xva))).numpy().ravel()
        va = roc_auc_score(yva, pv) if len(np.unique(yva)) > 1 else 0.5
        if va > best_va:
            with torch.no_grad():
                pt = torch.sigmoid(model(torch.tensor(Xte))).numpy().ravel()
            best_va, best_te = va, roc_auc_score(yte, pt)
    return best_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead-days", type=int, nargs="+", default=[2]); ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    precip = get_precip()
    d = np.load(ZCACHE); z, month = d["z"], d["month"]
    T = min(len(z), len(precip)); z, month, precip = z[:T], month[:T], precip[:T]
    nt = int(0.8 * T)
    clim = np.stack([z[:nt][month[:nt] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32)
    print(f"precip target | T={T}, precip range {precip.min():.4f}..{precip.max():.4f}")
    for ld in args.lead_days:
        k = ld * 4
        ptgt = precip[k:]
        X = anom[:len(ptgt), None]
        N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
        y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32)
        cur = precip[:N].reshape(-1, 1)                                          # persistence (current precip)
        sc = StandardScaler().fit(cur[:b]); lp = LogisticRegression(max_iter=1000).fit(sc.transform(cur[:b]), y[:b])
        ap_ = roc_auc_score(y[b:], lp.predict_proba(sc.transform(cur[b:]))[:, 1])
        Xf = X.reshape(N, -1); scf = StandardScaler().fit(Xf[:b])
        lf = LogisticRegression(max_iter=2000, C=1.0).fit(scf.transform(Xf[:b]), y[:b])
        af = roc_auc_score(y[b:], lf.predict_proba(scf.transform(Xf[b:]))[:, 1])
        cs = [fit_cnn(X, y, a, b, s) for s in range(args.seeds)]
        cm = np.mean(cs)
        print(f"\n[precip lead {ld}d] N={N} rate={y.mean():.2f}  persist(precip)={ap_:.3f}  "
              f"logistic(Z500)={af:.3f}  CNN(Z500)={cm:.3f}±{np.std(cs):.3f}  -> CNN {'BEATS' if cm>af else 'loses'} by {cm-af:+.3f}")
    print("\ndone")


if __name__ == "__main__":
    main()
