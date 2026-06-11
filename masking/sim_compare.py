"""Updated simulation comparison (tuned TV-Mask), focused on the masked method vs the baselines.

Drops the modular +TV variants from the main comparison (they move to the supplement). Trains, per
seed: the ungated CNN (for the four post-hoc attributions), the L0 / STG / attention gates, the
sparsity-only Mask, and the TV-Mask at a tuned penalty that reaches the localization ceiling. Records
signal/distractor IoU, accuracy, F1, and wall-clock training time per method.

Message it supports: the TV-Mask matches the sparsity-only gates' signal IoU while preserving F1.

Usage:  .venv/bin/python masking/sim_compare.py --seeds 15 --epochs 50
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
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
    SmallCNN, PixelMaskGate, compute_interpretability_metrics, eval_metrics, H, W, N,
)

REPO = Path(__file__).resolve().parents[1]
SP_TUNED, TV_TUNED = 0.3, 0.2          # TV-Mask penalty tuned to reach the localization ceiling


def run_seed(seed, epochs):
    np.random.seed(seed); torch.manual_seed(seed)
    X = simulate_spatial_input(N, H, W, signal_regions)
    y, _ = generate_labels(X, region_A, region_B)
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    ntr = int(0.8 * N); tr, te = random_split(ds, [ntr, N - ntr])
    tr_loader = DataLoader(tr, batch_size=64, shuffle=True); te_loader = DataLoader(te, batch_size=128)
    Xte = torch.stack([te[i][0] for i in range(len(te))]).float()[:100]
    regions = (region_A, region_B, region_distractor_1, region_distractor_2)
    rows = []

    def record(method, imap, model, t):
        m = compute_interpretability_metrics(imap, *regions)
        acc, f1 = eval_metrics(model, te_loader)
        rows.append({"seed": seed, "method": method, "iou_true": m["iou_true"],
                     "iou_distractor": m["iou_distractor"], "mass_true": m["mass_true"],
                     "acc": acc, "f1": f1, "train_s": t})

    # ungated -> post-hoc (share one trained model; report its train time)
    t0 = time.time(); base = train_gated(SmallCNN().to(DEVICE), tr_loader, epochs); tb = time.time() - t0
    for nm, kind, ctor in [("saliency", "saliency", lambda: Saliency(base)),
                           ("integrated_grad", "ig", lambda: IntegratedGradients(base)),
                           ("grad_cam", "gradcam", lambda: LayerGradCam(base, base.conv2)),
                           ("gradient_shap", "gshap", lambda: GradientShap(base))]:
        ta = time.time(); imap = posthoc_map(ctor(), Xte, kind); record(nm, imap, base, time.time() - ta)
    # learned gates (their natural operating point; no TV in the main comparison)
    for nm, ctor, lam in [("l0_gate", lambda: L0Gate(H, W), 1.0), ("stg_gate", lambda: STGGate(H, W), 1.0),
                          ("attention", lambda: SpatialAttnGate(H, W), 0.0)]:
        g = ctor().to(DEVICE); t0 = time.time()
        mdl = train_gated(SmallCNN(g).to(DEVICE), tr_loader, epochs, g, lam, tv_lambda=0.0)
        record(nm, g.importance_map(Xte) if nm == "attention" else g.importance_map(), mdl, time.time() - t0)
    # sparsity-only Mask and the tuned TV-Mask (same sparsity weight; isolates the TV term)
    for nm, tv in [("mask_noTV", 0.0), ("tv_mask", TV_TUNED)]:
        g = PixelMaskGate(H, W).to(DEVICE); t0 = time.time()
        mdl = train_ours(SmallCNN(g).to(DEVICE), g, tr_loader, epochs, lambda_sp=SP_TUNED, lambda_tv=tv)
        imap = torch.sigmoid(g.z_main / g.tau).detach().view(H, W).cpu().numpy()
        record(nm, imap, mdl, time.time() - t0)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15); ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()
    all_rows, t0 = [], time.time()
    print(f"sim comparison (tuned TV-Mask sp={SP_TUNED}, tv={TV_TUNED}), {args.seeds} seeds", flush=True)
    for s in range(args.seeds):
        all_rows += run_seed(s, args.epochs)
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    import pandas as pd
    df = pd.DataFrame(all_rows); df.to_csv(REPO / "results" / "sim_compare.csv", index=False)
    order = ["saliency", "integrated_grad", "grad_cam", "gradient_shap", "l0_gate", "stg_gate",
             "attention", "mask_noTV", "tv_mask"]
    print(f"\n{'method':<16}{'IoU_sig':>9}{'IoU_dis':>9}{'acc':>7}{'F1':>7}{'train_s':>9}")
    for m in order:
        s = df[df.method == m]
        print(f"{m:<16}{s.iou_true.mean():>9.3f}{s.iou_distractor.mean():>9.3f}{s.acc.mean():>7.3f}"
              f"{s.f1.mean():>7.3f}{s.train_s.mean():>9.2f}")
    print(f"\nTotal {time.time()-t0:.0f}s -> results/sim_compare.csv")


if __name__ == "__main__":
    main()
