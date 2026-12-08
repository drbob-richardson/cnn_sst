"""Deletion / insertion faithfulness for the revision (R1.4b, R1.4c).

Changes relative to masking/wb_precip_deletion.py:
  - OWN MODEL: each importance map is evaluated on the model it explains (gated methods perturb the raw
    input upstream of their own gate; post-hoc maps use the ungated model they were computed from).
  - IN-DISTRIBUTION FILL: perturbed cells are replaced by their conditional-Gaussian expectation given the
    unperturbed cells, E[x_S | x_K] = mu_S + Sigma_SK Sigma_KK^{-1} (x_K - mu_K), with a Ledoit-Wolf
    covariance fitted on the training block. Zero-fill (the submitted choice) is kept as a secondary option.
  - NORMALIZED: curves are also reported as (AUROC - 0.5) / (AUROC_unperturbed - 0.5), so models with
    different baseline skill are comparable.
"""

import numpy as np

_trapz = getattr(np, "trapz", None) or np.trapezoid   # numpy 2 renamed trapz
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

FRACS = np.linspace(0, 1, 11)


class GaussianFill:
    """Conditional-mean imputation of a subset of grid cells under a shrunk Gaussian fitted on training inputs."""
    def __init__(self, Xtrain):
        F = Xtrain.reshape(len(Xtrain), -1).astype(np.float64)
        self.mu = F.mean(0)
        self.S = LedoitWolf().fit(F - self.mu).covariance_

    def fill(self, X, drop):
        """Replace cells `drop` (flat indices) of every sample in X by E[x_drop | x_keep]."""
        n, shp = len(X), X.shape
        F = X.reshape(n, -1).astype(np.float64).copy()
        d = F.shape[1]
        drop = np.asarray(drop, int)
        if len(drop) == 0:
            return X
        keep = np.setdiff1d(np.arange(d), drop)
        if len(keep) == 0:
            F[:] = self.mu
        else:
            A = np.linalg.solve(self.S[np.ix_(keep, keep)], self.S[np.ix_(keep, drop)])     # (|K|, |S|)
            F[:, drop] = self.mu[drop] + (F[:, keep] - self.mu[keep]) @ A
        return F.reshape(shp).astype(np.float32)


def _predict(model, X, bs=1024):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.tensor(X[i:i + bs]))).numpy().ravel()
                               for i in range(0, len(X), bs)])


def fast_auc(y, score):
    """AUROC via rank statistic (fast enough for bootstrap resampling)."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks within ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return 0.5
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def block_bootstrap_se(preds_del, preds_ins, y, fracs=FRACS, block=120, reps=200, seed=0):
    """SE of S = insertion_auc_norm - deletion_auc_norm, by moving-block bootstrap over samples.

    preds_* are (n_fracs, n_samples) predicted probabilities. block = 120 six-hourly steps = 30 days
    (use block=1 for i.i.d. data). Used by the pre-committed 1-SE selection rule.
    """
    rng = np.random.default_rng(seed)
    n = len(y); nb = int(np.ceil(n / block))
    out = []
    for _ in range(reps):
        starts = rng.integers(0, max(n - block, 1), size=nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        yb = y[idx]
        de = np.array([fast_auc(yb, p[idx]) for p in preds_del])
        ins = np.array([fast_auc(yb, p[idx]) for p in preds_ins])
        base = max(de[0] - 0.5, 1e-6)
        out.append(_trapz((ins - 0.5) / base, fracs) - _trapz((de - 0.5) / base, fracs))
    return float(np.std(out, ddof=1))


def curves(model, X, y, imp, filler=None, fracs=FRACS, return_preds=False):
    """Deletion and insertion AUROC curves, most-important cell first.

    filler=None -> zero fill (climatological anomaly mean); else a GaussianFill instance.
    """
    order = np.argsort(np.abs(imp).ravel())[::-1]
    d = order.size
    dele, ins, pd_, pi_ = [], [], [], []
    for fr in fracs:
        top = order[:int(round(fr * d))]
        rest = order[int(round(fr * d)):]
        if filler is None:
            Xd = X.copy(); Xd.reshape(len(X), -1)[:, top] = 0.0
            Xi = X.copy(); Xi.reshape(len(X), -1)[:, rest] = 0.0
        else:
            Xd = filler.fill(X, top)
            Xi = filler.fill(X, rest)
        p_del, p_ins = _predict(model, Xd), _predict(model, Xi)
        dele.append(roc_auc_score(y, p_del)); ins.append(roc_auc_score(y, p_ins))
        pd_.append(p_del); pi_.append(p_ins)
    if return_preds:
        return np.array(dele), np.array(ins), np.array(pd_), np.array(pi_)
    return np.array(dele), np.array(ins)


def summarize(dele, ins, fracs=FRACS):
    """Raw and skill-normalized areas. Lower deletion / higher insertion = more faithful."""
    base = dele[0]                                   # unperturbed AUROC of this model
    norm = lambda c: (c - 0.5) / max(base - 0.5, 1e-6)
    return {"base_auroc": float(base),
            "deletion_auc": float(_trapz(dele, fracs)), "insertion_auc": float(_trapz(ins, fracs)),
            "deletion_auc_norm": float(_trapz(norm(dele), fracs)),
            "insertion_auc_norm": float(_trapz(norm(ins), fracs))}
