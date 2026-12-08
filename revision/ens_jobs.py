"""Study ENS (PRECOMMIT_ENS_EXT.md): seed and subsample ensembles, with per-epoch traces that also
answer trajectory averaging (idea 2) and smoothed epoch selection (idea 3).

6 folds x 20 members x {tvmask_4x4, ungated} = 240 fits.
  seed members      0-9    : full training data
  subsample members 100-109: a random half (4 of 8) of the fold's training calendar years,
                             drawn with the member's seed. Inputs and labels are prepared on the full
                             training block, so members differ ONLY in which samples they learn from,
                             and every member is scored against the same fold reference.

fit_traced() reproduces revision.common.fit's loop step for step (argmax epoch rule, fixed40 tau,
no weight decay); the extra bookkeeping uses no randomness. The seed-0 full-data member is checked
bit for bit against the `epoch` study's baseline mask in ens_summary.py.

Per fit, saved to results/jobs/ens/<name>.npz: per-epoch val/test AUROC and tau; gated: z, EMA(z)
(decay 0.99 per step), running mean of z; ungated: saliency map (as revision.common.posthoc).

Usage (stat-gpu01 CPU):
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  ~/nnexp_venv/bin/python3 revision/ens_jobs.py --workers 20 --threads 3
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

SEED_MEMBERS = list(range(10))
SUB_MEMBERS = list(range(100, 110))
LAM_SP, TILE, ARCH, EPOCHS, BS, EMA = 0.1, "4x4", "c16_32", 40, 64, 0.99


def job_name(j):
    return f"{j['method']}_m{j['member']}_f{j['fold']}"


def make_jobs():
    from revision.common import OUT
    picks = {int(k): v for k, v in json.loads((OUT / "arch_tau_picks.json").read_text()).items()}
    return [{"method": meth, "member": m, "fold": f, "lam_tv": picks[f] if meth != "ungated" else 0.0,
             "lam_sp": LAM_SP if meth != "ungated" else 0.0}
            for f, m, meth in itertools.product(range(N_FOLDS), SEED_MEMBERS + SUB_MEMBERS,
                                                (f"tvmask_{TILE}", "ungated"))]


def train_indices(D, member):
    tr = D["fold"]["train"]
    if member < 100:
        return tr
    import revision.jobs as J                       # fold indices index the first N raw time steps
    years = np.array(J._STATE["raw"]["time"][tr].astype("datetime64[Y]").astype(int) + 1970)
    uy = np.unique(years)
    keep = np.random.default_rng(member).choice(uy, size=len(uy) // 2, replace=False)
    return tr[np.isin(years, keep)], sorted(int(y) for y in keep)


def fit_traced(j, D):
    import torch
    import torch.nn as nn
    from captum.attr import Saliency
    from sklearn.metrics import roc_auc_score
    from revision.common import ARCHES, auroc, make_gate, penalty, tau_at
    X, y, f = D["X"], D["y"], D["fold"]
    out = train_indices(D, j["member"])
    tr, years = (out, None) if j["member"] < 100 else out
    va, te = f["val"], f["test"]
    seed = j["member"]
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    torch.manual_seed(seed); np.random.seed(seed)
    gate = make_gate(j["method"], D["H"], D["W"], "l1")
    model = ARCHES[ARCH](D["H"], D["W"], gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    Xmap = torch.tensor(X[va][:: max(1, len(va) // 400)][:400])
    T = {"val": [], "test": [], "tau": [], "z": [], "ema": [], "mean": [], "sal": []}
    if gate is not None:
        ema = torch.zeros_like(gate.z); zsum = torch.zeros_like(gate.z); nstep = 0
    best_va, best_ep = -1.0, -1
    for ep in range(EPOCHS):
        if gate is not None:
            gate.tau = tau_at("fixed40", ep, EPOCHS)
        model.train()
        for i in torch.randperm(len(tr)).split(BS):
            loss = bce(model(Xtr[i]), ytr[i]) + (penalty(gate, j["lam_sp"], j["lam_tv"]) if gate is not None else 0.0)
            opt.zero_grad(); loss.backward(); opt.step()
            if gate is not None:
                with torch.no_grad():
                    zc = gate.z.detach()
                    ema.mul_(EMA).add_(zc, alpha=1 - EMA); zsum += zc; nstep += 1
        va_auc = roc_auc_score(y[va], auroc(model, X[va]))
        te_auc = roc_auc_score(y[te], auroc(model, X[te]))
        T["val"].append(va_auc); T["test"].append(te_auc)
        if gate is not None:
            T["tau"].append(gate.tau); T["z"].append(gate.z.detach().numpy().copy())
            T["ema"].append(ema.numpy().copy()); T["mean"].append((zsum / nstep).numpy().copy())
        else:
            inp = Xmap.clone().requires_grad_(True)
            T["sal"].append(Saliency(model).attribute(inp, target=0).detach().abs().mean(dim=(0, 1)).numpy())
        if va_auc > best_va:
            best_va, best_ep = va_auc, ep
    arrs = {k: np.array(v) for k, v in T.items() if len(v)}
    return arrs, best_ep, years, len(tr)


def run_job(j, outdir):
    D, _ = _fold_data(j["fold"])
    t0 = time.time()
    arrs, best_ep, years, ntr = fit_traced(j, D)
    name = job_name(j)
    np.savez(outdir / f"{name}.npz", **arrs)
    rec = dict(j, best_epoch=best_ep, n_train=ntr, sub_years=years, seconds=time.time() - t0,
               val_auroc=float(arrs["val"][best_ep]), test_auroc=float(arrs["test"][best_ep]))
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from revision.common import OUT
    outdir = OUT / "jobs" / "ens"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    pending.sort(key=lambda j: (j["member"] != 0, j["member"], j["fold"], j["method"]))   # anchor first
    if args.limit:
        pending = pending[:args.limit]
    print(f"ens: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s "
                      f"ep {rec['best_epoch']} n_train {rec['n_train']} testAUC {rec['test_auroc']:.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
