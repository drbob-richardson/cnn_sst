"""Integrating out the CNN weights while estimating the gate. EXPLORATORY (Pacific, fixed lam_tv = 0.2).

  SG5  shared-gate ensemble: K = 5 CNNs, ONE gate z; loss = mean_k BCE(net_k(gate(x))) + penalty, so z's gradient
       is a Monte Carlo average over K weight draws (marginal objective). Early stopping on the ensemble-mean
       validation AUROC. Replicate r uses seed 100 + r.
  LGV  K = 1 with Langevin noise on the CNN weights after each Adam step, N(0, 2 lr / N_train) (SGLD scale;
       approximate, since the step is Adam's). Replicate r uses seed 200 + r.
  K=1 with no noise reproduces fit() exactly; --anchor checks this against the saved reg_anchor cell.
Everything else as CONF W = 0: c16_32, 4x4, lam_sp 0.1 (L1), lam_tv 0.2, 40 epochs, fixed40 tau, argmax epoch.
Files: results/jobs/nuis/.
"""

import argparse
import copy
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.jobs import _fold_data, _init, N_FOLDS  # noqa: E402

LAM_SP, LAM_TV, EPOCHS, BS, LR = 0.1, 0.2, 40, 64, 1e-3
ARMS = {"SG5": dict(K=5, lgv=False, seed0=100), "LGV": dict(K=1, lgv=True, seed0=200)}
REPS = range(6)


def train(D, seed, K, lgv, lam_sp=LAM_SP, lam_tv=LAM_TV):
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from revision.common import MaskGateR, GatedFlatCNN, penalty, tau_at, gate_map

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = MaskGateR(D["H"], D["W"], 4, "l1")
            self.nets = nn.ModuleList([GatedFlatCNN(D["H"], D["W"], None) for _ in range(K)])

        def forward(self, x):
            xm, _ = self.gate(x)
            return torch.stack([n(xm) for n in self.nets])          # K x B x 1

    X, y, f = D["X"], D["y"], D["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    torch.manual_seed(seed); np.random.seed(seed)
    model = Shared(); gate = model.gate
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()
    net_params = [p for n, p in model.named_parameters() if not n.startswith("gate.")]
    sigma = float(np.sqrt(2 * LR / len(tr)))

    def pred(Xa):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(Xa))).mean(0).numpy().ravel()

    best_va, best_state, best_ep, best_tau = -1.0, None, -1, None
    zs, vals = [], []
    for ep in range(EPOCHS):
        gate.tau = tau_at("fixed40", ep, EPOCHS)
        model.train()
        for i in torch.randperm(len(tr)).split(BS):
            pen = penalty(gate, lam_sp, lam_tv)
            out = model(Xtr[i])
            loss = (bce(out[0], ytr[i]) if K == 1 else torch.stack([bce(o, ytr[i]) for o in out]).mean()) + pen
            opt.zero_grad(); loss.backward(); opt.step()
            if lgv:
                with torch.no_grad():
                    for p in net_params:
                        p.add_(torch.randn_like(p) * sigma)
        v = roc_auc_score(y[va], pred(X[va])); vals.append(v); zs.append(gate.z.detach().numpy().copy())
        if v > best_va:
            best_va, best_ep, best_tau = v, ep, gate.tau
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); gate.tau = best_tau; model.eval()
    imap = gate_map(gate, None)
    return dict(val_auroc=float(best_va), best_epoch=best_ep, test_auroc=float(roc_auc_score(y[te], pred(X[te]))),
                tau_at_best=float(best_tau), imap=imap, z=np.array(zs), vals=np.array(vals),
                z_absmean=float(gate.z.detach().abs().mean()), mask_range=float(imap.max() - imap.min()))


def name(arm, r, f):
    return f"{arm}_r{r}_f{f}"


def run_job(j, outdir):
    out = outdir / f"{name(j['arm'], j['rep'], j['fold'])}.json"
    if out.exists():
        return out.stem, json.loads(out.read_text())
    from revision.common import agreement
    a = ARMS[j["arm"]]; t0 = time.time()
    D, _ = _fold_data(j["fold"])
    r = train(D, a["seed0"] + j["rep"], a["K"], a["lgv"])
    np.save(outdir / f"{out.stem}.npy", r["imap"])
    np.savez(outdir / f"{out.stem}_traj.npz", z=r["z"], val=r["vals"])
    rec = dict(j, seed=a["seed0"] + j["rep"], K=a["K"], lgv=a["lgv"], seconds=time.time() - t0,
               **{k: r[k] for k in ("val_auroc", "best_epoch", "test_auroc", "tau_at_best", "z_absmean", "mask_range")},
               agree_cont=agreement(r["imap"], D["ref_cont"]))
    out.write_text(json.dumps(rec, indent=1))
    return out.stem, rec


def anchor():
    from revision.common import OUT
    D, _ = _fold_data(0)
    r = train(D, 0, 1, False)
    stem = OUT / "jobs" / "reg" / "tvmask_4x4_reg_anchor_s0_f0_tv0.2"
    c = json.loads(Path(f"{stem}.json").read_text()); m = np.load(f"{stem}.npy")
    same = r["val_auroc"] == c["val_auroc"] and r["best_epoch"] == c["best_epoch"] and np.array_equal(r["imap"], m)
    print(f"anchor: val {r['val_auroc']:.10f}/{c['val_auroc']:.10f} epoch {r['best_epoch']}/{c['best_epoch']} "
          f"mask max|d| {np.abs(r['imap'] - m).max():.2e} -> {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
    print("ANCHOR PASS" if same else "ANCHOR FAIL"); return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--anchor", action="store_true")
    args = ap.parse_args()
    import torch
    if args.anchor:
        torch.set_num_threads(args.threads); sys.exit(0 if anchor() else 1)
    from revision.common import OUT
    outdir = OUT / "jobs" / "nuis"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = [{"arm": a, "rep": r, "fold": f} for a, r, f in itertools.product(ARMS, REPS, range(N_FOLDS))]
    pending = [j for j in jobs if not (outdir / f"{name(j['arm'], j['rep'], j['fold'])}.json").exists()]
    print(f"nuis: {len(jobs)} jobs, {len(pending)} pending", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                n, r = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {n}: ep {r['best_epoch']} val {r['val_auroc']:.3f} "
                      f"test {r['test_auroc']:.3f} |z| {r['z_absmean']:.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {futs[fu]}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
