"""Deletion / insertion faithfulness test on the WeatherBench precipitation task.

A perturbation-based faithfulness check (Petsiuk et al. 2018; Yeh et al. 2019) that asks whether the
cells an attribution map calls important actually carry the predictor's skill. We train the ungated
CNN, then for each attribution map rank cells by importance and:

  - DELETION : progressively replace the most-important cells in the test inputs with the baseline
    (0 = climatological anomaly mean) and track AUROC. A faithful map collapses AUROC fast.
  - INSERTION: starting from the all-baseline field, progressively restore the most-important cells
    and track AUROC. A faithful map recovers AUROC fast.

Reported metrics (mean over seeds): deletion AUC (area under the AUROC-vs-fraction curve; LOWER is
more faithful) and insertion AUC (HIGHER is more faithful). This operationalizes the deletion-risk
notion in the theory section and complements the correlation-reference agreement.

Usage:  .venv/bin/python masking/wb_precip_deletion.py --seeds 2 --lead-days 2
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.sst_masking import MaskGate  # noqa: E402
from masking.sim_attribution_benchmark import L0Gate, STGGate  # noqa: E402
from masking.wb_mask import fit, posthoc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
WRITEUP = REPO / "write_up"
FRACS = np.linspace(0, 1, 11)


def curve(model, Xte, yte, imp, mode):
    order = np.argsort(imp.ravel())[::-1]                 # most-important cell first
    ncell = imp.size
    flat_true = Xte.reshape(len(Xte), -1)
    aucs = []
    for fr in FRACS:
        k = int(round(fr * ncell)); idx = order[:k]
        if mode == "deletion":
            Xp = Xte.copy(); Xp.reshape(len(Xp), -1)[:, idx] = 0.0
        else:
            Xp = np.zeros_like(Xte); Xp.reshape(len(Xp), -1)[:, idx] = flat_true[:, idx]
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(Xp.astype(np.float32)))).numpy().ravel()
        aucs.append(roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else 0.5)
    return np.array(aucs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead-days", type=int, default=2); ap.add_argument("--seeds", type=int, default=2)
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
    Xte, yte = X[b:], y[b:]
    print(f"deletion/insertion | N={N} test={len(yte)} seeds={args.seeds}", flush=True)

    GATES = {"TV-Mask 4x4": lambda H, W: MaskGate(H, W, 4), "TV-Mask pixel": lambda H, W: MaskGate(H, W, 1),
             "L0 gate": lambda H, W: L0Gate(H, W), "STG gate": lambda H, W: STGGate(H, W)}
    POST = {"Saliency": "posthoc_saliency", "Integrated grad": "posthoc_integrated_grad",
            "Grad-CAM": "posthoc_grad_cam"}
    methods = list(GATES) + list(POST) + ["Random"]
    delc = {m: [] for m in methods}; insc = {m: [] for m in methods}
    t0 = time.time()
    for s in range(args.seeds):
        ung = fit(None, X, y, a, b, s)                    # ungated predictor used for ALL perturbations
        model = ung["model"]; model.eval()
        maps = {}
        for nm, mk in GATES.items():
            maps[nm] = fit(mk, X, y, a, b, s)["imap"]
        ph = posthoc(model, Xte[:400], np.zeros((X.shape[2], X.shape[3])))
        for nm, key in POST.items():
            maps[nm] = ph[key][0]
        rng = np.random.RandomState(s); maps["Random"] = rng.rand(X.shape[2], X.shape[3])
        for nm in methods:
            delc[nm].append(curve(model, Xte, yte, np.abs(maps[nm]), "deletion"))
            insc[nm].append(curve(model, Xte, yte, np.abs(maps[nm]), "insertion"))
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    rows = []
    print(f"\n{'method':<16}{'deletion AUC':>14}{'insertion AUC':>15}  (del low=faithful, ins high=faithful)")
    for nm in methods:
        dm = np.mean(delc[nm], 0); im = np.mean(insc[nm], 0)
        dauc = float(np.trapz(dm, FRACS)); iauc = float(np.trapz(im, FRACS))
        rows.append({"method": nm, "deletion_auc": dauc, "insertion_auc": iauc})
        print(f"{nm:<16}{dauc:>14.3f}{iauc:>15.3f}")

    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "wb_precip_deletion.csv", index=False)
    np.savez(REPO / "results" / "wb_precip_deletion_curves.npz", fracs=FRACS,
             **{f"del_{m}": np.mean(delc[m], 0) for m in methods},
             **{f"ins_{m}": np.mean(insc[m], 0) for m in methods})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    show = ["TV-Mask 4x4", "Saliency", "Integrated grad", "Grad-CAM", "Random"]
    col = {"TV-Mask 4x4": "#d95f02", "Saliency": "#1b9e77", "Integrated grad": "#7570b3",
           "Grad-CAM": "#e7298a", "Random": "0.5"}
    for ax, (mode, dat, ttl) in zip(axes, [("del", delc, "Deletion (lower curve = more faithful)"),
                                           ("ins", insc, "Insertion (higher curve = more faithful)")]):
        for nm in show:
            ax.plot(FRACS, np.mean(dat[nm], 0), marker="o", ms=3, color=col[nm],
                    lw=1.5, ls="--" if nm == "Random" else "-", label=nm)
        ax.set_xlabel("fraction of cells perturbed (most-important first)")
        ax.set_ylabel("test AUROC"); ax.set_title(ttl, fontsize=10); ax.legend(fontsize=7)
    fig.suptitle("WeatherBench precipitation: deletion / insertion faithfulness", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(WRITEUP / "wb_precip_deletion.png", dpi=200, bbox_inches="tight")
    print(f"\nTotal {time.time()-t0:.0f}s -> results/wb_precip_deletion.csv (+curves.npz), write_up/wb_precip_deletion.png")


if __name__ == "__main__":
    main()
