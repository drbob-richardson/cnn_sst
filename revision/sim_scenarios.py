"""Simulation scenarios and protocol for the revision (R1.6a, B5, B6).

Three ground-truth regimes on 24x48 fields, each with two signal groups (A, B) whose mean intensities
drive an XOR label, plus two uninformative distractor regions:

  contiguous : A and B are single discs (the submitted regime).
  fragmented : A and B are each split into 4 small discs -> the true support is NOT contiguous, so the
               TV prior is mis-specified (R1.6a "disconnected signals").
  redundant  : as contiguous, plus a duplicate disc A2 carrying the SAME per-sample coefficient as A, so
               {A, B} and {A2, B} are equally predictive (R1.6a "spatially redundant signals"). Any mask
               can recover at most one representative of the equivalence class (Proposition 2).

Protocol fixes relative to the submitted simulation:
  B5 : a validation split now exists, and EVERY method's penalty is chosen on validation by the same rule
       used for WeatherBench (accuracy guard, then max insertion-minus-deletion with conditional-Gaussian
       fill). Ground-truth IoU is therefore never used for tuning.
  B6 : tiled TV-Mask variants (pixel / 2x2 / 4x4) are actually run.
Seeds regenerate the data, so seeds are independent replicates here (unlike the WeatherBench folds).
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.simulation_study_1 import SmallCNN, make_circle_mask  # noqa: E402
from revision.common import MaskGateR, L0Gate, STGGate, SpatialAttnGate, coarsen, penalty  # noqa: E402

H, W, N = 24, 48, 500
SPLIT = (0.6, 0.2)                       # train / val; remainder is test


def regions(scenario):
    """Returns (groupA, groupB, duplicateA_or_None, distractors) as lists of binary masks."""
    d = [make_circle_mask(H, W, (5, 35), 3), make_circle_mask(H, W, (18, 10), 3)]
    if scenario == "fragmented":
        A = [make_circle_mask(H, W, c, 1.5) for c in [(8, 12), (12, 18), (6, 20), (13, 10)]]
        B = [make_circle_mask(H, W, c, 1.5) for c in [(14, 28), (18, 34), (12, 36), (19, 26)]]
        return A, B, None, d
    A = [make_circle_mask(H, W, (10, 15), 4)]
    B = [make_circle_mask(H, W, (14, 30), 4)]
    dup = [make_circle_mask(H, W, (19, 43), 4)] if scenario == "redundant" else None
    return A, B, dup, d


def simulate(scenario, rng):
    A, B, dup, dis = regions(scenario)
    X = rng.standard_normal((N, 1, H, W)) * 0.5
    cA, cB = rng.standard_normal((N, 1, 1, 1)), rng.standard_normal((N, 1, 1, 1))
    for m in A:
        X += cA * 1.0 * m
    for m in B:
        X += cB * -1.0 * m
    if dup is not None:
        for m in dup:
            X += cA * 1.0 * m                              # exact duplicate of A's information
    for w, m in zip((0.8, -0.8), dis):
        X += rng.standard_normal((N, 1, 1, 1)) * w * m
    uA, uB = np.clip(sum(A), 0, 1), np.clip(sum(B), 0, 1)
    a = (X * uA).sum((1, 2, 3)) / uA.sum()
    b = (X * uB).sum((1, 2, 3)) / uB.sum()
    y = ((a > 0.5) ^ (b > 0.5)).astype(np.float32)
    return X.astype(np.float32), y, uA, uB, (np.clip(sum(dup), 0, 1) if dup is not None else None), np.clip(sum(dis), 0, 1)


def iou(imp, target, top_percentile=90):
    thr = np.percentile(imp, top_percentile)
    b = (imp >= thr).astype(np.float32)
    return float((b * target).sum() / max(((b + target) > 0).sum(), 1))


def sim_metrics(imp, uA, uB, dup, dis):
    """Ground-truth scores. With a duplicate present, credit the better of the two equivalent supports."""
    imp = np.abs(imp)
    total = imp.sum()
    mass = float((imp * dis).sum() / total) if total > 0 else float("nan")
    out = {"iou_distractor": iou(imp, dis), "mass_distractor": mass}
    if dup is None:
        out["iou_signal"] = iou(imp, np.clip(uA + uB, 0, 1))
    else:
        out["iou_signal"] = max(iou(imp, np.clip(uA + uB, 0, 1)), iou(imp, np.clip(dup + uB, 0, 1)))
        mA, mD = float((imp * uA).sum() / uA.sum()), float((imp * dup).sum() / dup.sum())
        out["dup_share"] = mD / (mA + mD) if mA + mD > 0 else float("nan")
        out["iou_both_copies"] = iou(imp, np.clip(uA + dup + uB, 0, 1))
    return out


def make_gate(name):
    if name == "ungated":
        return None
    if name.startswith("tvmask_"):
        return MaskGateR(H, W, {"pixel": 1, "2x2": 2, "4x4": 4}[name.split("_")[1]], "l1")
    return {"L0_gate": L0Gate, "STG_gate": STGGate, "attention": SpatialAttnGate}[name](H, W)


def splits(rng):
    idx = rng.permutation(N)
    a, b = int(SPLIT[0] * N), int((SPLIT[0] + SPLIT[1]) * N)
    return idx[:a], idx[a:b], idx[b:]


def fit(name, X, y, tr, va, lam_sp, lam_tv, epochs=50, bs=64, seed=0):
    """Train with early stopping on validation accuracy; restore the best checkpoint (as in revision/common.py)."""
    import copy
    torch.manual_seed(seed)
    gate = make_gate(name)
    model = SmallCNN(gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    best = {"va": -1, "state": None, "tau": None}
    for ep in range(epochs):
        if hasattr(gate, "tau"):
            gate.tau = 2.0 - 1.99 * (ep / (epochs - 1))
        model.train()
        for i in torch.randperm(len(tr)).split(bs):
            loss = bce(model(Xtr[i]), ytr[i]) + (penalty(gate, lam_sp, lam_tv) if gate is not None else 0.0)
            opt.zero_grad(); loss.backward(); opt.step()
        va_acc = accuracy_score(y[va], predict(model, X[va]) > 0.5)
        if va_acc > best["va"]:
            best = {"va": va_acc, "state": copy.deepcopy(model.state_dict()), "tau": getattr(gate, "tau", None)}
    model.load_state_dict(best["state"])
    if best["tau"] is not None:
        gate.tau = best["tau"]
    model.eval()
    imap = None
    if gate is not None:
        imap = (gate.importance() if isinstance(gate, MaskGateR) else
                gate.importance_map(torch.tensor(X[va][:200])) if isinstance(gate, SpatialAttnGate) else
                gate.importance_map())
    return {"model": model, "val_acc": best["va"], "imap": imap}


def predict(model, X, bs=256):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.tensor(X[i:i + bs]))).numpy().ravel()
                               for i in range(0, len(X), bs)])


def test_scores(model, X, y, te):
    p = predict(model, X[te])
    return {"acc": float(accuracy_score(y[te], p > 0.5)), "f1": float(f1_score(y[te], p > 0.5))}
