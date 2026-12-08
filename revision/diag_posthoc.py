"""Diagnostic: why did saliency's reference agreement jump from ~0.27 (submitted) to ~0.39 (pilot)?

Decomposes the change into its candidate causes by training ONE ungated CNN per data setup and scoring
post-hoc maps under each combination:
  setup  : "old" = submitted chronological 60/20/20 split, climatology on first 80%  (masking/wb_*.py)
           "new" = revision fold 0 (blocked CV, buffers, train-only climatology)
  weights: "final" = final-epoch model (what the submitted fit() returned, B1)
           "best"  = best-validation checkpoint
  inputs : "test" = first 400 test inputs (submitted, B4)  |  "val" = 400 validation inputs (revision)
Agreement is Pearson / Spearman / top-10% IoU against that setup's own |correlation| reference.

Usage:  .venv/bin/python revision/diag_posthoc.py --seeds 0 1 --threads 5
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT, load_raw, make_folds, prepare, posthoc, agreement  # noqa: E402
from masking.wb_mask import GatedFlatCNN  # noqa: E402


def old_setup(raw, lead_days=2):
    """Exactly the submitted preprocessing (masking/wb_precip_baseline.py)."""
    z, month, precip = raw["z"], raw["month"], raw["precip"]
    T = len(z); ntr = int(0.8 * T)
    clim = np.stack([z[:ntr][month[:ntr] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32)
    k = lead_days * 4
    ptgt = precip[k:]; X = anom[:len(ptgt), None]
    N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
    y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32)
    H, W = X.shape[2], X.shape[3]
    ref = np.abs(np.corrcoef(np.vstack([X[:a, 0].reshape(a, -1).T, ptgt[:a]]))[-1, :-1]).reshape(H, W)
    return {"X": X, "y": y, "tr": np.arange(a), "va": np.arange(a, b), "te": np.arange(b, N), "ref": ref,
            "Xmap_test": X[b:b + 400], "Xmap_val": X[a:b][::max(1, (b - a) // 400)][:400]}


def new_setup(raw):
    D = prepare(raw, make_folds(raw["time"])[0]); f = D["fold"]
    va = f["val"]
    return {"X": D["X"], "y": D["y"], "tr": f["train"], "va": va, "te": f["test"], "ref": D["ref_cont"],
            "Xmap_test": D["X"][f["test"][:400]], "Xmap_val": D["X"][va[::max(1, len(va) // 400)][:400]]}


def train(S, seed, epochs=40, bs=64):
    """Same optimizer / schedule as the submitted fit(); keeps both best-val and final-epoch weights."""
    X, y = S["X"], S["y"]
    Xtr, ytr = torch.tensor(X[S["tr"]]), torch.tensor(y[S["tr"]]).view(-1, 1)
    torch.manual_seed(seed); np.random.seed(seed)
    model = GatedFlatCNN(X.shape[2], X.shape[3], None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    best_va, best_state, best_ep = -1, None, -1
    for ep in range(epochs):
        model.train()
        for i in torch.randperm(len(S["tr"])).split(bs):
            loss = bce(model(Xtr[i]), ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            va = roc_auc_score(y[S["va"]], torch.sigmoid(model(torch.tensor(X[S["va"]]))).numpy().ravel())
        if va > best_va:
            best_va, best_state, best_ep = va, copy.deepcopy(model.state_dict()), ep
    final = copy.deepcopy(model); best = copy.deepcopy(model); best.load_state_dict(best_state)
    return {"final": final.eval(), "best": best.eval(), "best_epoch": best_ep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--setup", choices=["old", "new"], required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = load_raw()
    S = old_setup(raw) if args.setup == "old" else new_setup(raw)
    rows = []
    for seed in args.seeds:
        M = train(S, seed)
        for w in ("final", "best"):
            for inp in ("test", "val"):
                ph = posthoc(M[w], torch.tensor(S[f"Xmap_{inp}"]))
                for meth, mp in ph.items():
                    rows.append({"setup": args.setup, "seed": seed, "weights": w, "inputs": inp, "method": meth,
                                 "best_epoch": M["best_epoch"], **agreement(mp, S["ref"])})
        print(f"{args.setup} seed {seed} done (best epoch {M['best_epoch']})", flush=True)
    out = OUT / f"diag_posthoc_{args.setup}.json"
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        if r["method"] == "saliency":
            print(f"  {r['setup']} s{r['seed']} {r['weights']:<5} {r['inputs']:<4} saliency pearson {r['pearson']:+.3f} "
                  f"spearman {r['spearman']:+.3f} iou {r['iou10']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
