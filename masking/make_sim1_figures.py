"""Generate the Simulation-Study-1 paper figures from our benchmark + sweep results.

Produces (into write_up/):
  - sim1_attributions.png : per-method attribution maps on a Sim-1 example, with
    signal (green) and distractor (red dashed) contours (retrains seed 0).
  - sim1_faithfulness.png : IoU(signal) vs IoU(distractor) per method, mean +/- SD
    (from results/sim_attribution_benchmark.csv).
  - sim1_frontier.png     : faithfulness x accuracy frontier (IoU_signal vs F1) across
    lambda for L0 / STG / ours (from results/sim_lambda_sweep.csv).

Usage:  .venv/bin/python masking/make_sim1_figures.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from captum.attr import Saliency, IntegratedGradients, GradientShap, LayerGradCam
from torch.utils.data import DataLoader, TensorDataset, random_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sim_attribution_benchmark import (  # noqa: E402
    L0Gate, STGGate, SpatialAttnGate, train_gated, train_ours, posthoc_map, DEVICE,
)
from masking.simulation_study_1 import (  # noqa: E402
    simulate_spatial_input, generate_labels, signal_regions,
    region_A, region_B, region_distractor_1, region_distractor_2,
    SmallCNN, PixelMaskGate, H, W, N,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WRITEUP = REPO_ROOT / "write_up"
SIGNAL = np.logical_or(region_A, region_B)
DISTRACT = np.logical_or(region_distractor_1, region_distractor_2)
PANEL = ["saliency", "integrated_grad", "grad_cam", "gradient_shap", "spatial_attn",
         "l0_gate", "stg_gate", "mask_noTV", "tv_mask"]
NICE = {"saliency": "Saliency", "integrated_grad": "Integrated grad", "grad_cam": "Grad-CAM",
        "gradient_shap": "Gradient SHAP", "spatial_attn": "Spatial attn", "l0_gate": "L0 gate",
        "stg_gate": "STG gate", "mask_noTV": "Mask (no TV)", "tv_mask": "TV-Mask"}
# Four sparsity settings per gate (each gate on its own natural range), encoded by marker size.
# Table tab:lambda in the paper decodes size -> lambda. L0 and STG share a grid.
LAM4 = {"ours": [0.02, 0.05, 0.10, 0.30], "l0": [0.25, 0.5, 1.0, 4.0], "stg": [0.25, 0.5, 1.0, 4.0]}
SIZES = [28, 80, 165, 290]   # 4 increasing marker areas = sparsity level 1..4


def _size(method, lam):
    return SIZES[LAM4[method].index(lam)]


def _size_legend(ax, loc="lower right"):
    handles = [Line2D([0], [0], marker="o", color="0.45", linestyle="", markersize=s ** 0.5) for s in SIZES]
    leg = ax.legend(handles, ["1 (least sparse)", "2", "3", "4 (most sparse)"],
                    title="marker size = sparsity level", fontsize=7, title_fontsize=7,
                    loc=loc, labelspacing=0.9, handletextpad=0.8, borderpad=0.8)
    return leg


def collect_maps(epochs=60, n_attr=100, n_seeds=4):
    """Per-method pixel-weight maps, averaged over seeds for a clean figure. Gates at their natural
    (no-TV) operating point and the TV-Mask at its tuned penalty, matching the comparison table."""
    acc, inp = {}, None
    for seed in range(n_seeds):
        np.random.seed(seed); torch.manual_seed(seed)
        X = simulate_spatial_input(N, H, W, signal_regions)
        y, _ = generate_labels(X, region_A, region_B)
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        tr, te = random_split(ds, [int(0.8 * N), N - int(0.8 * N)])
        tr_loader = DataLoader(tr, batch_size=64, shuffle=True)
        Xte = torch.stack([te[i][0] for i in range(len(te))]).float()[:n_attr]
        if inp is None:
            inp = X[int(np.argmax(y))][0]
        base = train_gated(SmallCNN().to(DEVICE), tr_loader, epochs)
        for name, kind, ctor in [("saliency", "saliency", Saliency),
                                 ("integrated_grad", "ig", IntegratedGradients),
                                 ("grad_cam", "gradcam", LayerGradCam),
                                 ("gradient_shap", "gshap", GradientShap)]:
            method = ctor(base, base.conv2) if kind == "gradcam" else ctor(base)
            acc.setdefault(name, []).append(posthoc_map(method, Xte, kind))
        for name, ctor, lam in [("l0_gate", lambda: L0Gate(H, W), 1.0),
                                ("stg_gate", lambda: STGGate(H, W), 1.0),
                                ("spatial_attn", lambda: SpatialAttnGate(H, W), 0.0)]:
            g = ctor().to(DEVICE)
            train_gated(SmallCNN(g).to(DEVICE), tr_loader, epochs, g, lam, tv_lambda=0.0)
            acc.setdefault(name, []).append(g.importance_map(Xte))
        for name, tv in [("mask_noTV", 0.0), ("tv_mask", 0.2)]:   # tuned penalty: sp=0.3
            g = PixelMaskGate(H, W).to(DEVICE)
            train_ours(SmallCNN(g).to(DEVICE), g, tr_loader, epochs, lambda_sp=0.3, lambda_tv=tv)
            acc.setdefault(name, []).append(torch.sigmoid(g.z_main / g.tau).detach().view(H, W).cpu().numpy())
    maps = {k: np.mean(v, 0) for k, v in acc.items()}
    maps["_input"] = inp
    return maps


def fig_panel(maps, path):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5)); fl = axes.flat
    ax = fl[0]
    ax.imshow(maps["_input"], cmap="gray", aspect="auto")
    ax.contour(SIGNAL, [0.5], colors="white", linewidths=1.2)
    ax.contour(DISTRACT, [0.5], colors="red", linewidths=1.2, linestyles="--")
    ax.set_title("Input", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    for ax, name in zip(fl[1:], PANEL):
        a = maps[name]; a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        ax.imshow(a, cmap="viridis", aspect="auto")
        ax.contour(SIGNAL, [0.5], colors="white", linewidths=1.0)
        ax.contour(DISTRACT, [0.5], colors="red", linewidths=1.0, linestyles="--")
        ax.set_title(NICE[name], fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Per-method attribution maps on the structured-signal simulation "
                 "(seed-averaged; signal outlined white, distractors red dashed)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def collect_tv_pairs(epochs=60, seeds=6):
    """For each in-model gate, average the learned importance map over seeds, WITHOUT and WITH TV.
    Returns {gate: {'noTV': (H,W), 'TV': (H,W)}}. Used for the side-by-side ablation figure."""
    acc = {g: {"noTV": [], "TV": []} for g in ("ours", "l0", "stg")}
    for seed in range(seeds):
        np.random.seed(seed); torch.manual_seed(seed)
        X = simulate_spatial_input(N, H, W, signal_regions)
        y, _ = generate_labels(X, region_A, region_B)
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        tr, _ = random_split(ds, [int(0.8 * N), N - int(0.8 * N)])
        tr_loader = DataLoader(tr, batch_size=64, shuffle=True)
        for tag, tv in [("noTV", 0.0), ("TV", 5e-2)]:
            g = PixelMaskGate(H, W).to(DEVICE)
            train_ours(SmallCNN(g).to(DEVICE), g, tr_loader, epochs, lambda_tv=tv)
            acc["ours"][tag].append(torch.sigmoid(g.z_main / g.tau).detach().view(H, W).cpu().numpy())
            for name, ctor in [("l0", lambda: L0Gate(H, W)), ("stg", lambda: STGGate(H, W))]:
                gate = ctor().to(DEVICE)
                train_gated(SmallCNN(gate).to(DEVICE), tr_loader, epochs, gate, 1.0, tv_lambda=tv)
                acc[name][tag].append(gate.importance_map(None))
    return {g: {t: np.mean(v, 0) for t, v in d.items()} for g, d in acc.items()}


def fig_tv_sidebyside(pairs, path):
    rows = [("ours", "Learned input mask"), ("l0", "L0 gate"), ("stg", "STG gate")]
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.4, 7.6))
    for r, (key, label) in enumerate(rows):
        for c, tag in enumerate(("noTV", "TV")):
            ax = axes[r, c]; a = pairs[key][tag]
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)
            ax.imshow(a, cmap="viridis", aspect="auto")
            ax.contour(SIGNAL, [0.5], colors="white", linewidths=1.3)
            ax.contour(DISTRACT, [0.5], colors="red", linewidths=1.3, linestyles="--")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title("Sparsity only" if c == 0 else "+ Total variation", fontsize=11)
            if c == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.suptitle("Effect of the total-variation prior on each in-model gate\n"
                 "(signal outlined white, distractor red dashed; maps averaged over seeds)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_faithfulness(path):
    df = pd.read_csv(REPO_ROOT / "results/sim_attribution_benchmark.csv")
    sig = [df[df.method == m]["iou_true"].mean() for m in PANEL]
    dis = [df[df.method == m]["iou_distractor"].mean() for m in PANEL]
    se = [df[df.method == m]["iou_true"].std() for m in PANEL]
    de = [df[df.method == m]["iou_distractor"].std() for m in PANEL]
    x = np.arange(len(PANEL)); w = 0.4
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.bar(x - w / 2, sig, w, yerr=se, capsize=3, color="#2c7fb8", label="Signal IoU (higher better)")
    ax.bar(x + w / 2, dis, w, yerr=de, capsize=3, color="#d95f0e", label="Distractor IoU (lower better)")
    ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in PANEL], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("IoU with region (top-10%)"); ax.legend(fontsize=8)
    ax.set_title("Attribution faithfulness vs. ground truth (15 seeds)")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_frontier(path):
    df = pd.read_csv(REPO_ROOT / "results/sim_lambda_sweep.csv")
    df = df[df.tv == 0.05]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    styles = {"l0": ("#1b9e77", "o", "L0 gate"), "stg": ("#7570b3", "s", "STG gate"),
              "ours": ("#d95f02", "^", "TV-Mask")}
    for m, (c, mk, lab) in styles.items():
        g = df[(df.method == m) & (df.lam.isin(LAM4[m]))].groupby("lam").agg(
            f1=("f1", "mean"), iou=("iou_true", "mean")).reset_index().sort_values("lam")
        ax.plot(g.f1, g.iou, color=c, lw=1.2, zorder=1)               # connect the sweep
        ax.scatter(g.f1, g.iou, s=[_size(m, l) for l in g.lam], color=c, marker=mk,
                   label=lab, zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Predictive F1 (higher better) →")
    ax.set_ylabel("Signal IoU (higher better) →")
    ax.set_title("Faithfulness × accuracy frontier\n(marker size = sparsity level; larger = sparser)")
    method_leg = ax.legend(fontsize=9, loc="lower left"); ax.add_artist(method_leg)
    _size_legend(ax, loc="center left")
    ax.annotate("TV-Mask reaches\nhigh F1; L0/STG cannot", xy=(0.60, 0.72), xytext=(0.46, 0.55),
                fontsize=8, arrowprops=dict(arrowstyle="->", color="gray"))
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    print("collecting per-method attribution maps (seed-averaged) ...")
    fig_panel(collect_maps(), WRITEUP / "sim1_attributions.png")
    # side-by-side ablation (supplement) -- from cache if present
    cache = REPO_ROOT / "results" / "sim_tv_pairs.npz"
    if cache.exists():
        z = np.load(cache)
        pairs = {g: {t: z[f"{g}_{t}"] for t in ("noTV", "TV")} for g in ("ours", "l0", "stg")}
    else:
        pairs = collect_tv_pairs()
        np.savez(cache, **{f"{g}_{t}": pairs[g][t] for g in pairs for t in pairs[g]})
    fig_tv_sidebyside(pairs, WRITEUP / "sim1_tv_sidebyside.png")
    print("wrote sim1_attributions.png, sim1_tv_sidebyside.png")


if __name__ == "__main__":
    main()
