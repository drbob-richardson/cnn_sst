"""Heatmaps for the simulation 2D sparsity x TV grid (reads results/sim_lambda_grid.csv)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WRITEUP = REPO / "write_up"
df = pd.read_csv(REPO / "results" / "sim_lambda_grid.csv")
TV = sorted(df.lam_tv.unique())
NICE = {"ours": "TV-Mask (ours)", "l0": "L0 gate", "stg": "STG gate"}


def heat(metric, fname, title, cmap, lo, hi):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, method in zip(axes, ("ours", "l0", "stg")):
        SP = sorted(df[df.method == method].lam_sp.unique())
        M = np.array([[df[(df.method == method) & (df.lam_sp == sp) & (df.lam_tv == tv)][metric].mean()
                       for tv in TV] for sp in SP])
        im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower", vmin=lo, vmax=hi)
        ax.set_xticks(range(len(TV))); ax.set_xticklabels([f"{t:g}" for t in TV])
        ax.set_yticks(range(len(SP))); ax.set_yticklabels([f"{s:g}" for s in SP])
        ax.set_xlabel(r"$\lambda_{\mathrm{TV}}$ (perimeter)")
        if method == "ours":
            ax.set_ylabel(r"$\lambda_{\mathrm{sp}}$ (area)")
        ax.set_title(NICE[method], fontsize=11)
        for i in range(len(SP)):
            for j in range(len(TV)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < (lo + hi) / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(WRITEUP / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


heat("iou_true", "sim_lambda_grid_signal.png",
     "Signal IoU over the sparsity x TV grid (mean over seeds; higher = more faithful)", "viridis", 0.0, 0.85)

# console: TV effect at lowest vs highest lam_sp, per method (the modular interaction)
print("TV effect on signal IoU (lam_tv 0 -> 0.2), at low vs high lam_sp:")
for method in ("ours", "l0", "stg"):
    SP = sorted(df[df.method == method].lam_sp.unique())
    for sp in (SP[1], SP[-1]):                      # skip sp=0 (no sparsity); compare moderate vs high
        v0 = df[(df.method == method) & (df.lam_sp == sp) & (df.lam_tv == 0.0)]["iou_true"].mean()
        v2 = df[(df.method == method) & (df.lam_sp == sp) & (df.lam_tv == 0.2)]["iou_true"].mean()
        print(f"  {method:<5} sp={sp:<5}: {v0:.3f} -> {v2:.3f}  (delta {v2-v0:+.3f})")
print("wrote write_up/sim_lambda_grid_signal.png")
