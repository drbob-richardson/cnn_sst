"""Publication-rigor baseline comparison on the WeatherBench PRECIPITATION task.

For each of N_SEEDS, trains the ungated CNN and every attribution method (ours pixel/2x2/4x4,
L0, STG, attention) and computes post-hoc maps (saliency / integrated-grad / gradient-SHAP /
Grad-CAM) from that seed's ungated model. Each method's importance map is scored against the
per-cell correlation reference with THREE faithfulness metrics:

  - pearson  : corr(|importance|, |reference|)            (what the showcase reported)
  - spearman : rank correlation (monotone, scale-free)
  - iou10    : IoU of the top-10% cells (do the *most-important* cells coincide?)

We report mean +/- std across seeds for every metric and AUROC, and a PAIRED Wilcoxon signed-rank
test of ours_4x4 vs each baseline on the primary metric (pearson agreement). Mirrors the rigor of
the simulation methods-comparison. Outputs results/wb_precip_baseline.csv (+ _perseed.csv).

Usage:  .venv/bin/python masking/wb_precip_baseline.py --lead-days 2 --seeds 8
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sst_masking import MaskGate  # noqa: E402
from masking.sim_attribution_benchmark import L0Gate, STGGate, SpatialAttnGate  # noqa: E402
from masking.wb_mask import fit, posthoc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
TGT_LAT, TGT_LON = (40, 58), (200, 245)

GATED = {"ours_pixel": lambda H, W: MaskGate(H, W, 1), "ours_2x2": lambda H, W: MaskGate(H, W, 2),
         "ours_4x4": lambda H, W: MaskGate(H, W, 4), "L0_gate": lambda H, W: L0Gate(H, W),
         "STG_gate": lambda H, W: STGGate(H, W), "attention": lambda H, W: SpatialAttnGate(H, W)}


def metrics(imp, ref):
    a, b = np.abs(imp).ravel(), np.abs(ref).ravel()
    pear = float(np.corrcoef(a, b)[0, 1])
    spear = float(spearmanr(a, b).correlation)
    k = max(1, int(0.10 * a.size))
    ai, bi = set(np.argsort(a)[-k:]), set(np.argsort(b)[-k:])
    iou = len(ai & bi) / len(ai | bi)
    return pear, spear, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead-days", type=int, default=2); ap.add_argument("--seeds", type=int, default=8)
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
    refabs = np.abs((np.corrcoef(np.vstack([Xc.T, ptgt[:a]]))[-1, :-1]).reshape(X.shape[2], X.shape[3]))
    print(f"precip {args.lead_days}d baseline | N={N} rate={y.mean():.2f} seeds={args.seeds}", flush=True)

    # per-seed records: method -> list of (pearson, spearman, iou); plus AUROC for trainable methods
    PEAR, SPEAR, IOU, AUR = {}, {}, {}, {}
    t0 = time.time()
    for s in range(args.seeds):
        # gated/trainable methods
        for nm, mk in GATED.items():
            r = fit(mk, X, y, a, b, s)
            p, sp, io = metrics(r["imap"], refabs)
            PEAR.setdefault(nm, []).append(p); SPEAR.setdefault(nm, []).append(sp)
            IOU.setdefault(nm, []).append(io); AUR.setdefault(nm, []).append(r["auroc"])
        # ungated model -> post-hoc maps for THIS seed
        ru = fit(None, X, y, a, b, s); AUR.setdefault("ungated", []).append(ru["auroc"])
        ph = posthoc(ru["model"], X[b:b + 400], refabs)
        for nm, (m, _ag) in ph.items():
            p, sp, io = metrics(m, refabs)
            PEAR.setdefault(nm, []).append(p); SPEAR.setdefault(nm, []).append(sp); IOU.setdefault(nm, []).append(io)
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    base = np.array(PEAR["ours_4x4"])
    order = sorted(PEAR, key=lambda m: -np.mean(PEAR[m]))
    rows = []
    print(f"\n{'method':<16}{'pearson':>16}{'spearman':>14}{'iou@10%':>12}{'AUROC':>14}{'p(vs 4x4)':>12}")
    for nm in order:
        pe, spv, io = np.array(PEAR[nm]), np.array(SPEAR[nm]), np.array(IOU[nm])
        au = AUR.get(nm)
        if nm == "ours_4x4":
            pval = float("nan")
        else:
            try:
                pval = float(wilcoxon(base, pe).pvalue)
            except ValueError:
                pval = float("nan")
        austr = f"{np.mean(au):.3f}±{np.std(au):.3f}" if au else "--"
        rows.append({"method": nm, "pearson_mean": pe.mean(), "pearson_sd": pe.std(),
                     "spearman_mean": spv.mean(), "spearman_sd": spv.std(),
                     "iou10_mean": io.mean(), "iou10_sd": io.std(),
                     "auroc_mean": np.mean(au) if au else np.nan, "auroc_sd": np.std(au) if au else np.nan,
                     "wilcoxon_p_vs_4x4": pval})
        print(f"{nm:<16}{pe.mean():>8.3f}±{pe.std():<6.3f}{spv.mean():>7.3f}±{spv.std():<5.3f}"
              f"{io.mean():>6.3f}±{io.std():<4.3f}{austr:>14}{(f'{pval:.4f}' if pval==pval else '  --'):>12}")

    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "wb_precip_baseline.csv", index=False)
    perseed = pd.DataFrame({f"{m}|pearson": PEAR[m] for m in PEAR})
    perseed.to_csv(REPO / "results" / "wb_precip_baseline_perseed.csv", index=False)
    print(f"\nTotal {time.time()-t0:.0f}s -> results/wb_precip_baseline.csv (+_perseed.csv)")


if __name__ == "__main__":
    main()
