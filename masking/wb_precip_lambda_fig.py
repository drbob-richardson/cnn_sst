"""Figures + stability-selection for the 2D penalty-weight sweep (reads the CSV/NPZ; no training)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WRITEUP = REPO / "write_up"
TGT_LAT, TGT_LON = (40, 58), (200, 245)
df = pd.read_csv(REPO / "results" / "wb_precip_lambda.csv")
zz = np.load(REPO / "results" / "wb_precip_lambda_maps.npz")
SP = sorted(df.lam_sp.unique()); TV = sorted(df.lam_tv.unique())


def grid(col, agg="mean"):
    M = np.zeros((len(SP), len(TV)))
    for i, sp in enumerate(SP):
        for j, tv in enumerate(TV):
            v = df[(df.lam_sp == sp) & (df.lam_tv == tv)][col]
            M[i, j] = v.mean() if agg == "mean" else v.std()
    return M


# ---- (1) heatmaps: AUROC (flat) and agreement (driven by TV) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, (col, ttl, cmap) in zip(axes, [("test_auroc", "Test AUROC (flat ≈ equivalence class)", "viridis"),
                                       ("agreement", "Agreement with correlation reference", "magma")]):
    M = grid(col)
    im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(TV))); ax.set_xticklabels([f"{t:g}" for t in TV])
    ax.set_yticks(range(len(SP))); ax.set_yticklabels([f"{s:g}" for s in SP])
    ax.set_xlabel(r"$\lambda_{\mathrm{TV}}$ (prices perimeter)")
    ax.set_ylabel(r"$\lambda_{\mathrm{sp}}$ (prices area)")
    ax.set_title(ttl, fontsize=10)
    for i in range(len(SP)):
        for j in range(len(TV)):
            ax.text(j, i, f"{M[i, j]:.2f}" if col == "agreement" else f"{M[i, j]:.3f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] < M.mean() else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("WeatherBench precipitation: penalty-weight sweep (4x4 TV-Mask, 3 seeds)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(WRITEUP / "wb_precip_lambda_heat.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- (2) grid of seed-averaged masks ----
lat = np.linspace(-87, 87, 32); lon = np.linspace(0, 360, 64)  # for target box overlay
fig, axes = plt.subplots(len(SP), len(TV), figsize=(11, 6.5))
for i, sp in enumerate(SP):
    for j, tv in enumerate(TV):
        ax = axes[i, j]; m = zz[f"sp{sp}_tv{tv}"]
        # per-panel autoscale (as in the headline figure): the absolute mask hovers near 0.5,
        # so we display the RELATIVE importance pattern (what the attribution actually encodes).
        ax.imshow(m, cmap="viridis", aspect="auto", origin="lower",
                  extent=[lon.min(), lon.max(), lat.min(), lat.max()])
        ax.add_patch(plt.Rectangle((TGT_LON[0], TGT_LAT[0]), TGT_LON[1] - TGT_LON[0],
                                   TGT_LAT[1] - TGT_LAT[0], fill=False, edgecolor="red", lw=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(rf"$\lambda_{{\mathrm{{TV}}}}={tv:g}$", fontsize=9)
        if j == 0:
            ax.set_ylabel(rf"$\lambda_{{\mathrm{{sp}}}}={sp:g}$", fontsize=9)
fig.suptitle("Seed-averaged 4x4 TV-Mask across penalty weights (red box = target region)\n"
             "more $\\lambda_{\\mathrm{TV}}$ (rightward) = smoother, more coherent attribution", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(WRITEUP / "wb_precip_lambda_masks.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---- (3) stability selection: within 1 SE of best val AUROC, prefer stable + coherent ----
pair = df.groupby(["lam_sp", "lam_tv"]).agg(
    val=("val_auroc", "mean"), val_sd=("val_auroc", "std"), test=("test_auroc", "mean"),
    agree=("agreement", "mean"), agree_sd=("agreement", "std"),
    area=("area", "mean"), perim=("perim", "mean")).reset_index()
best = pair.val.max(); se = pair.val_sd.mean() / np.sqrt(3)
elig = pair[pair.val >= best - se]
print(f"best val AUROC={best:.4f}, 1SE={se:.4f}; {len(elig)}/{len(pair)} pairs within 1 SE (skill is flat)")
print("\nper-pair (mean over seeds):")
print(pair.round(3).to_string(index=False))
# among eligible, the most coherent (high agreement, low across-seed variance), retaining lambda_sp>0
cand = elig[elig.lam_sp > 0].copy()
cand["score"] = cand.agree - cand.agree_sd
sel = cand.sort_values("score", ascending=False).iloc[0]
print(f"\nstability-selected (lam_sp>0, max agree - sd): "
      f"lam_sp={sel.lam_sp:g}, lam_tv={sel.lam_tv:g} | agree={sel.agree:.3f}+/-{sel.agree_sd:.3f}, test AUROC={sel.test:.3f}")
print("wrote write_up/wb_precip_lambda_heat.png, write_up/wb_precip_lambda_masks.png")
