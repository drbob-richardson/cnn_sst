"""Seed-averaged attribution maps for the revised contiguous simulation (results/sim/*_maps.npz).
No training. Writes revision/figures/sim_maps_revised.png."""
import argparse
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path)
args = parser.parse_args()

R = Path(__file__).resolve().parent / "results" / "sim"
H, W = 24, 48
def disc(c, r):
    yy, xx = np.mgrid[:H, :W]; return ((yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r ** 2).astype(float)
sig = [disc((10, 15), 4), disc((14, 30), 4)]          # sim_scenarios.regions('contiguous')
dis = [disc((5, 35), 3), disc((18, 10), 3)]
M = ["Saliency", "Integrated Grad", "Gradient SHAP", "Grad-CAM", "Attention", "L0 gate", "STG gate",
     "Mask pixel (no TV)", "TV-Mask pixel", "TV-Mask 2x2", "TV-Mask 4x4"]
lab = {"Integrated Grad": "Integrated gradients", "Mask pixel (no TV)": "Mask, pixel (no TV)",
       "Attention": "Spatial attention", "L0 gate": "$L_0$ gate"}
def norm(m):
    m = np.abs(m); return (m - m.min()) / (m.max() - m.min() + 1e-12)
avg = {m: np.mean([norm(np.load(R / f"contiguous_s{s}_maps.npz")[m]) for s in range(15)], 0) for m in M}
fig, ax = plt.subplots(3, 4, figsize=(13, 5.4), constrained_layout=True)
for a, m in zip(ax.flat, M):
    im = a.imshow(avg[m], cmap="viridis", vmin=0, vmax=1)
    for s in sig: a.contour(s, [0.5], colors="white", linewidths=1.2)
    for s in dis: a.contour(s, [0.5], colors="red", linewidths=1.0, linestyles="--")
    a.set_title(lab.get(m, m), fontsize=10); a.set_xticks([]); a.set_yticks([])
ax.flat[-1].axis("off")
fig.colorbar(im, ax=ax, shrink=0.8, label="normalized importance, mean over 15 seeds")
out = args.out or Path(__file__).resolve().parent / "figures" / "sim_maps_revised.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=160); print(out)
