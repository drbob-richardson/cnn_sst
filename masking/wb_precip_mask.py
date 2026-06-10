"""Masking showcase on the PRECIPITATION target — the most-nonlinear WeatherBench task.

Predict regional top-tercile 24h precipitation 2 days ahead from the GLOBAL Z500 anomaly field.
This regime is strongly nonlinear (CNN beats logistic by +0.13, vs +0.04 for Z500-tendency), so
the input mask should be cleanly identifiable. Same protocol as wb_mask.py: gated CNN
(pixel / 2x2 / 4x4) + L0 / STG / attention + post-hoc, scored against a per-cell correlation
reference (Z500 field at t vs future precip), with a global map figure.

Usage:  .venv/bin/python masking/wb_precip_mask.py --lead-days 2 --seeds 2
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from captum.attr import Saliency, IntegratedGradients, GradientShap, LayerGradCam, LayerAttribution
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sst_masking import MaskGate  # noqa: E402
from masking.sim_attribution_benchmark import L0Gate, STGGate, SpatialAttnGate  # noqa: E402
from masking.wb_mask import GatedFlatCNN, gate_penalty, gate_imap, fit, posthoc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
WRITEUP = REPO / "write_up"
TGT_LAT, TGT_LON = (40, 58), (200, 245)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead-days", type=int, default=2); ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    d = np.load(ZCACHE); z, month, lat, lon = d["z"], d["month"], d["lat"], d["lon"]
    precip = np.load(PCACHE)["precip"]
    T = min(len(z), len(precip)); z, month, precip = z[:T], month[:T], precip[:T]
    ntr = int(0.8 * T)
    clim = np.stack([z[:ntr][month[:ntr] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32)
    k = args.lead_days * 4
    ptgt = precip[k:]                                              # future precip
    X = anom[:len(ptgt), None]
    N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
    y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32)
    # per-cell correlation reference: Z500 field at t vs continuous future precip, on train
    Xc = X[:a, 0].reshape(a, -1); pc = ptgt[:a]
    ref = (np.corrcoef(np.vstack([Xc.T, pc]))[-1, :-1]).reshape(X.shape[2], X.shape[3])
    refabs = np.abs(ref)
    print(f"WeatherBench precip {args.lead_days}d: N={N}, grid {X.shape[2]}x{X.shape[3]}, event-rate={y.mean():.2f}")

    GATES = {"ungated": None, "ours_pixel": lambda H, W: MaskGate(H, W, 1),
             "ours_2x2": lambda H, W: MaskGate(H, W, 2), "ours_4x4": lambda H, W: MaskGate(H, W, 4),
             "L0_gate": lambda H, W: L0Gate(H, W), "STG_gate": lambda H, W: STGGate(H, W),
             "attention": lambda H, W: SpatialAttnGate(H, W)}
    rows, maps, t0 = [], {}, time.time()
    ung = None
    for nm, mk in GATES.items():
        aus, imaps = [], []
        for s in range(args.seeds):
            r = fit(mk, X, y, a, b, s)
            aus.append(r["auroc"])
            if nm == "ungated" and s == 0:
                ung = r["model"]
            if r["imap"] is not None:
                imaps.append(r["imap"])
        rec = {"method": nm, "auroc": np.mean(aus), "auroc_sd": np.std(aus)}
        if imaps:
            avg = np.mean(imaps, 0); maps[nm] = avg
            rec["agree"] = float(np.corrcoef(avg.ravel(), refabs.ravel())[0, 1])
            rec["concentration"] = float(avg.std())
        rows.append(rec)
        print(f"  {nm:<11} AUROC={np.mean(aus):.3f}±{np.std(aus):.3f}"
              + (f"  agree={rec['agree']:+.3f}  concentration(std)={rec['concentration']:.3f}" if imaps else ""))
    ph = posthoc(ung, X[b:b + 400], refabs)
    for nm, (m, ag) in ph.items():
        maps[nm] = m; print(f"  {nm:<16} agree={ag:+.3f}")

    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "wb_precip_mask.csv", index=False)
    # cache maps so the figure can be re-plotted instantly (no 45-min re-run)
    np.savez(REPO / "results" / "wb_precip_mask_maps.npz", refabs=refabs, lat=lat, lon=lon,
             **{k: v for k, v in maps.items()})

    def draw(ax, M, title):
        ax.imshow(M, cmap="viridis", aspect="auto", origin="lower",
                  extent=[float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())])
        ax.add_patch(plt.Rectangle((TGT_LON[0], TGT_LAT[0]), TGT_LON[1] - TGT_LON[0], TGT_LAT[1] - TGT_LAT[0],
                                   fill=False, edgecolor="red", lw=1.5))
        ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    panels = [(refabs, "Correlation ref."), (maps.get("ours_pixel"), "TV-Mask (pixel)"),
              (maps.get("ours_2x2"), "TV-Mask (2x2)"), (maps.get("ours_4x4"), "TV-Mask (4x4)"),
              (maps.get("posthoc_saliency"), "Saliency (best post-hoc)"), (maps.get("posthoc_grad_cam"), "Grad-CAM")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 5))
    for ax, (M, t) in zip(axes.flat, panels):
        draw(ax, M if M is not None else np.zeros_like(refabs), t)
    fig.suptitle("WeatherBench precipitation (2-day): attribution maps (red box = target region)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(WRITEUP / "wb_precip_mask_maps.png", dpi=200, bbox_inches="tight")
    print(f"\nTotal {time.time()-t0:.0f}s -> results/wb_precip_mask.csv, write_up/wb_precip_mask_maps.png")


if __name__ == "__main__":
    main()
