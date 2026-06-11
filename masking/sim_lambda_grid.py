"""2D sparsity x TV penalty grid on Simulation-Study-1, with KNOWN ground truth.

For our sigmoid mask and the L0 / STG gates, sweep the sparsity weight lambda_sp and the TV weight
lambda_tv on a 2D grid and score each fit against the true signal/distractor regions (signal IoU,
distractor IoU) plus accuracy/F1 and the mask's area / perimeter. Unlike the WeatherBench sweep,
here the masks binarize and the ground truth is known, so this is the clean test of how the two
penalties trade off -- for our gate and, modularly, for the existing gated methods.

Outputs results/sim_lambda_grid.csv (one row per method x lam_sp x lam_tv x seed).

Usage:  .venv/bin/python masking/sim_lambda_grid.py --seeds 8 --epochs 60
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sim_attribution_benchmark import (  # noqa: E402
    L0Gate, STGGate, train_gated, train_ours, DEVICE,
)
from masking.simulation_study_1 import (  # noqa: E402
    simulate_spatial_input, generate_labels, signal_regions,
    region_A, region_B, region_distractor_1, region_distractor_2,
    SmallCNN, PixelMaskGate, compute_interpretability_metrics, eval_metrics, H, W, N,
)

REPO = Path(__file__).resolve().parents[1]
SP_GRID = {"ours": [0.0, 0.05, 0.1, 0.3], "l0": [0.0, 0.5, 1.0, 4.0], "stg": [0.0, 0.5, 1.0, 4.0]}
TV_GRID = [0.0, 0.02, 0.05, 0.2]


def area_perim(m):
    return float(m.mean()), float((np.abs(m[:, 1:] - m[:, :-1]).sum() + np.abs(m[1:, :] - m[:-1, :]).sum()) / m.size)


def run_seed(seed, epochs):
    np.random.seed(seed); torch.manual_seed(seed)
    X = simulate_spatial_input(N, H, W, signal_regions)
    y, _ = generate_labels(X, region_A, region_B)
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    ntr = int(0.8 * N); tr, te = random_split(ds, [ntr, N - ntr])
    tr_loader = DataLoader(tr, batch_size=64, shuffle=True); te_loader = DataLoader(te, batch_size=128)
    regions = (region_A, region_B, region_distractor_1, region_distractor_2)
    rows = []

    def record(method, sp, tv, imap, model):
        m = compute_interpretability_metrics(imap, *regions)
        acc, f1 = eval_metrics(model, te_loader)
        ar, pe = area_perim(imap)
        rows.append({"seed": seed, "method": method, "lam_sp": sp, "lam_tv": tv,
                     "iou_true": m["iou_true"], "iou_distractor": m["iou_distractor"],
                     "mass_true": m["mass_true"], "acc": acc, "f1": f1, "area": ar, "perim": pe})

    for sp in SP_GRID["ours"]:
        for tv in TV_GRID:
            g = PixelMaskGate(H, W).to(DEVICE)
            mdl = train_ours(SmallCNN(g).to(DEVICE), g, tr_loader, epochs, lambda_sp=sp, lambda_tv=tv)
            imap = torch.sigmoid(g.z_main / g.tau).detach().view(H, W).cpu().numpy()
            record("ours", sp, tv, imap, mdl)
    for name, ctor in [("l0", lambda: L0Gate(H, W)), ("stg", lambda: STGGate(H, W))]:
        for sp in SP_GRID[name]:
            for tv in TV_GRID:
                g = ctor().to(DEVICE)
                mdl = train_gated(SmallCNN(g).to(DEVICE), tr_loader, epochs, g, sp, tv_lambda=tv)
                record(name, sp, tv, g.importance_map(), mdl)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    all_rows, t0 = [], time.time()
    print(f"sim 2D lambda grid | ours+L0+STG, {len(TV_GRID)} TV x 4 sp, {args.seeds} seeds", flush=True)
    for s in range(args.seeds):
        all_rows += run_seed(s, args.epochs)
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(REPO / "results" / "sim_lambda_grid.csv", index=False)
    # quick console summary: signal IoU per method, averaged, at TV off vs strongest TV
    print("\nsignal IoU (mean over seeds), lam_sp rows x lam_tv cols:")
    for method in ("ours", "l0", "stg"):
        print(f"\n[{method}]")
        for sp in SP_GRID[method]:
            cells = []
            for tv in TV_GRID:
                v = df[(df.method == method) & (df.lam_sp == sp) & (df.lam_tv == tv)]["iou_true"].mean()
                cells.append(f"{v:.3f}")
            print(f"  sp={sp:<5} | " + "  ".join(f"tv={t:g}:{c}" for t, c in zip(TV_GRID, cells)))
    print(f"\nTotal {time.time()-t0:.0f}s -> results/sim_lambda_grid.csv")


if __name__ == "__main__":
    main()
