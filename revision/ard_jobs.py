"""Evidence-based tile relevance (ARD) with the head weights integrated out. EXPLORATORY (Pacific, seeds 0-5).

The ungated c16_32 CNN's head is Linear(32 x 8 x 16 -> 1); the 8 x 16 feature locations are exactly the 4 x 4
input tiles of the TV-Mask. Freeze the convolutional features (eval mode) and treat the head as Bayesian logistic
regression with a grouped ARD prior: the 32 weights at location g ~ N(0, alpha_g^-1 I). Laplace approximation;
alpha updated by MacKay's fixed-point rule (gamma_i = 1 - alpha_i Sigma_ii; alpha_g = sum gamma / ||w_g||^2) so the
weights are integrated out of the evidence and alpha_g maximises it (type-II ML).
Relevance map = log prior variance, -log alpha_g, per tile. Two variants:
  ARD   independent alpha_g
  ARDs  spatially smoothed hyperprior: after each update, log alpha is replaced by its 3x3 neighbourhood mean
        (a crude GMRF-style shrinkage of the hyperparameters toward their neighbours)
Same checkpoints as saliency and the two-stage study. Files: results/jobs/ard/.
"""

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.jobs import _fold_data, _init, N_FOLDS  # noqa: E402
from revision.ts_jobs import ckpt  # noqa: E402

SEEDS, ITERS, NEWTON = range(6), 50, 3
GH, GW = 8, 16


def feats(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return np.concatenate([model.features(torch.tensor(X[i:i + 2048])).flatten(1).numpy()
                               for i in range(0, len(X), 2048)]).astype(np.float64)


def ard(Phi, y, smooth, Phiv=None, yv=None):
    from scipy.special import expit
    N, d = Phi.shape
    grp = np.arange(d) % (GH * GW)                     # flatten(1) of (32, 8, 16): index = c*128 + loc
    A1 = np.c_[Phi, np.ones(N)]
    la = np.zeros(GH * GW)                             # log alpha per tile
    w = np.zeros(d + 1); hist = []
    for it in range(ITERS):
        alpha = np.r_[np.exp(la)[grp], 1e-6]
        for _ in range(NEWTON):                        # MAP by Newton (IRLS), warm-started
            p = expit(A1 @ w); g = A1.T @ (p - y) + alpha * w
            Hm = (A1 * (p * (1 - p))[:, None]).T @ A1; Hm[np.diag_indices_from(Hm)] += alpha
            w -= np.linalg.solve(Hm, g)
        p = expit(A1 @ w)
        Hm = (A1 * (p * (1 - p))[:, None]).T @ A1; Hm[np.diag_indices_from(Hm)] += alpha
        Sd = np.diag(np.linalg.inv(Hm))[:d]
        gam = 1 - alpha[:d] * Sd
        G = np.bincount(grp, gam, GH * GW); W2 = np.bincount(grp, w[:d] ** 2, GH * GW)
        la_new = np.log(np.clip(G, 1e-8, None) / np.clip(W2, 1e-12, None))
        la_new = np.clip(la_new, -12, 18)
        if smooth:
            L = la_new.reshape(GH, GW); P = np.pad(L, 1, mode="edge")
            la_new = np.mean([P[i:i + GH, j:j + GW] for i in range(3) for j in range(3)], 0).ravel()
        delta = float(np.abs(la_new - la).max()); la = la_new; hist.append(delta)
    _, logdet = np.linalg.slogdet(Hm)
    ll = float(np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
    alpha = np.exp(la)[grp]
    ev = ll - 0.5 * float(np.sum(alpha * w[:d] ** 2)) + 0.5 * float(np.sum(np.log(alpha))) - 0.5 * logdet
    return dict(la=la, w=w, evidence=ev, conv=hist, val_pred=None if Phiv is None else expit(np.c_[Phiv, np.ones(len(Phiv))] @ w))


def run_job(j, outdir):
    out = outdir / f"ard_s{j['seed']}_f{j['fold']}.json"
    if out.exists():
        return out.stem, json.loads(out.read_text())
    import torch
    from sklearn.metrics import roc_auc_score
    from revision.common import ARCHES, agreement
    t0 = time.time()
    D, _ = _fold_data(j["fold"]); X, y, f = D["X"], D["y"], D["fold"]
    path, urec = ckpt(j["seed"], j["fold"])
    model = ARCHES["c16_32"](D["H"], D["W"], None); model.load_state_dict(torch.load(path, map_location="cpu"))
    Ptr, Pva, Pte = feats(model, X[f["train"]]), feats(model, X[f["val"]]), feats(model, X[f["test"]])
    rec = dict(j, stage1_val=urec["val_auroc"], stage1_test=urec["test_auroc"])
    maps = {}
    for var, sm in (("ARD", False), ("ARDs", True)):
        r = ard(Ptr, y[f["train"]], sm)
        from scipy.special import expit
        pv = expit(np.c_[Pva, np.ones(len(Pva))] @ r["w"]); pt = expit(np.c_[Pte, np.ones(len(Pte))] @ r["w"])
        rel = np.kron(-r["la"].reshape(GH, GW), np.ones((4, 4)))[: D["H"], : D["W"]]
        maps[var] = rel
        rec[var] = dict(val_auroc=float(roc_auc_score(y[f["val"]], pv)), test_auroc=float(roc_auc_score(y[f["test"]], pt)),
                        evidence=r["evidence"], conv_last=r["conv"][-1], n_pruned=int(np.sum(r["la"] > 10)),
                        agree_cont=agreement(rel, D["ref_cont"]))
    np.savez(outdir / f"{out.stem}.npz", **maps)
    rec["seconds"] = time.time() - t0
    out.write_text(json.dumps(rec, indent=1))
    return out.stem, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from revision.common import OUT
    outdir = OUT / "jobs" / ("ard_smoke" if args.smoke else "ard"); outdir.mkdir(parents=True, exist_ok=True)
    jobs = [{"seed": s, "fold": f} for s, f in itertools.product(SEEDS, range(N_FOLDS))]
    if args.smoke:
        import os, torch
        torch.set_num_threads(args.threads); os.environ["OMP_NUM_THREADS"] = str(args.threads)
        global ITERS
        ITERS = 3
        for p in outdir.glob("*"):
            p.unlink()
        n, r = run_job(jobs[0], outdir); print(json.dumps(r, indent=1)); return
    pending = [j for j in jobs if not (outdir / f"ard_s{j['seed']}_f{j['fold']}.json").exists()]
    print(f"ard: {len(jobs)} jobs, {len(pending)} pending", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                n, r = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {n}: ARD val {r['ARD']['val_auroc']:.3f} "
                      f"ARDs val {r['ARDs']['val_auroc']:.3f} conv {r['ARD']['conv_last']:.3g}", flush=True)
            except Exception as e:
                print(f"FAILED {futs[fu]}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
