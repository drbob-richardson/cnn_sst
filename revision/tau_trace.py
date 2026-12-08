"""Per-epoch trace of the simulation gate: does ANNEALING make the mask near-binary, or does simply
training for 50 epochs do it? (R2.S6 -- "Why is scheduling tau important ... This is stated without
much support.")

Context. Saved masks show the revised simulations ARE near-binary (binariness 0.68-0.96 across
scenarios) while WeatherBench is flat (0.000). On WeatherBench the predictor overfits in a median of
3 of 40 epochs, so the restored checkpoint sits at tau ~ 1.85 and the gate barely trains. That
establishes the regime split but NOT the paper's causal claim, which is specifically that annealing
is what produces selection. This script isolates it.

Design, fixed before running:
  * contiguous scenario, TV-Mask pixel, lam_sp = 0.3, lam_tv = 0.2 -- the modal validation-selected
    configuration for this method/scenario (8 of 15 seeds in results/sim_all.csv). Not re-tuned.
  * two arms only: `anneal` = 2.0 - 1.99*ep/(epochs-1), exactly as revision/sim_scenarios.fit does
    it, and `const05` = tau fixed at 0.5. Same seeds, same data, same penalties.
  * 50 epochs, 5 seeds, no early stopping -- we want the WHOLE trajectory, not a selected point.
    The best-validation epoch is recorded so the selected point can be located on the curve.

Ground-truth IoU here is a DESCRIPTIVE TRACE and never enters any selection decision; using it to
tune would be exactly the B5 leak this revision discloses. It is only ever reported as a curve.

Usage (server):
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  ~/nnexp_venv/bin/python3 revision/tau_trace.py --seeds 5 > revision/results/tau_trace.log 2>&1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision import sim_scenarios as S  # noqa: E402

LAM_SP, LAM_TV, SCENARIO, TILE = 0.3, 0.2, "contiguous", "tvmask_pixel"
ARMS = ("anneal", "const05")


def tau_for(arm, ep, epochs):
    if arm == "anneal":
        return 2.0 - 1.99 * (ep / (epochs - 1))      # identical to sim_scenarios.fit
    if arm == "const05":
        return 0.5
    raise ValueError(arm)


def trace_one(arm, seed, epochs):
    rng = np.random.default_rng(seed)
    X, y, uA, uB, dup, dis = S.simulate(SCENARIO, rng)
    tr, va, te = S.splits(np.random.default_rng(seed + 1000))
    torch.manual_seed(seed)
    gate = S.make_gate(TILE)
    model = S.SmallCNN(gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    rows, best = [], (-1.0, -1)
    for ep in range(epochs):
        gate.tau = tau_for(arm, ep, epochs)
        model.train()
        for i in torch.randperm(len(tr)).split(64):
            loss = bce(model(Xtr[i]), ytr[i]) + S.penalty(gate, LAM_SP, LAM_TV)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            m = np.abs(gate.importance())
            z = gate.small().detach().numpy() if hasattr(gate, "small") else None
        va_acc = float(accuracy_score(y[va], S.predict(model, X[va]) > 0.5))
        if va_acc > best[0]:
            best = (va_acc, ep)
        met = S.sim_metrics(m, uA, uB, dup, dis)
        rows.append({"arm": arm, "seed": seed, "epoch": ep, "tau": float(gate.tau),
                     "val_acc": va_acc,
                     "binariness": float(np.mean(np.abs(m - 0.5) > 0.10)),
                     "mask_max": float(m.max()), "mask_min": float(m.min()),
                     "abs_logit_mean": float(np.mean(np.abs(z))) if z is not None else None,
                     "iou_signal": met["iou_signal"], "iou_distractor": met["iou_distractor"]})
    for r in rows:
        r["best_epoch"] = best[1]          # where early stopping WOULD land, for locating the curve
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()
    out, t0 = [], time.time()
    for seed in range(args.seeds):
        for arm in ARMS:
            rows = trace_one(arm, seed, args.epochs)
            out += rows
            last = rows[-1]
            print(f"[{time.time()-t0:.0f}s] {arm} seed {seed}: final tau {last['tau']:.3f} "
                  f"binariness {last['binariness']:.3f} IoU {last['iou_signal']:.3f} "
                  f"| best epoch {last['best_epoch']}", flush=True)
    p = Path(S.__file__).resolve().parent / "results" / "tau_trace.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"-> {p}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
