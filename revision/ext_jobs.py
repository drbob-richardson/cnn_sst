"""Study EXT (PRECOMMIT_ENS_EXT.md): same six test and validation blocks (2010-2021), training data
extended back to 1979. 6 folds x {tvmask_4x4, ungated} x seeds {0, 1} = 24 fits.

Folds: the original 2010-2021 folds are built exactly as before; all 1979-2009 samples are added to
TRAINING, minus any within GAP_DAYS + lead of that fold's validation or test samples (only bites at
the 2009/2010 boundary). Asserted before any fit: validation and test indices are the original ones,
shifted by the number of prepended steps, and the time axis lines up exactly.

Preprocessing: climatology and tercile threshold fitted on the EXTENDED training set. Scoring
reference: primary = the fold's ORIGINAL reference (2010-2021 training only), so the target does not
move; secondary = the reference recomputed on the extended training set.

The training loop has the semantics of revision.common.fit (argmax epoch, fixed40 tau, Adam 1e-3) and
also accumulates the per-tile data-gradient sign coherence used in mask_mechanism.py, so the
predicted mechanism (more data -> more coherent gate gradient) is measured, not just the outcome.

Usage (stat-gpu01 CPU):
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  ~/nnexp_venv/bin/python3 revision/ext_jobs.py --workers 12 --threads 3
"""

import argparse
import copy
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]
LAM_SP, TILE, ARCH, EPOCHS, BS, LEAD = 0.1, "4x4", "c16_32", 40, 64, 2
_S = {}


def _init(threads):
    import torch
    torch.set_num_threads(threads); os.environ["OMP_NUM_THREADS"] = str(threads)


def build(fold_id):
    """Extended data for one fold, with the alignment assertions."""
    if fold_id in _S:
        return _S[fold_id]
    from revision.common import GAP_DAYS, STEPS_PER_DAY, load_raw, make_folds, prepare
    raw = load_raw(); folds = make_folds(raw["time"]); fo = folds[fold_id]
    orig = prepare(raw, fo)
    e = np.load(REPO / "results" / "wb_z500_1979_2009.npz")
    pe = np.load(REPO / "results" / "wb_precip_box_1979_2009.npz")["precip"]
    npre = len(e["z"])
    assert len(pe) == npre
    t_ext = np.concatenate([e["time"].astype("datetime64[h]"), raw["time"]])
    assert t_ext[npre - 1] + np.timedelta64(6, "h") == raw["time"][0], "time axis gap at 2009/2010"
    z = np.concatenate([e["z"], raw["z"]]); month = np.concatenate([e["month"], raw["month"]])
    precip = np.concatenate([pe, raw["precip"]])
    k = LEAD * STEPS_PER_DAY
    N = len(z) - k
    val, test = fo["val"] + npre, fo["test"] + npre
    # pre-2010 samples join training unless within the buffer of this fold's val/test samples
    buf = np.timedelta64((GAP_DAYS + LEAD) * 24, "h").astype("int64")
    hours = t_ext[:npre].astype("int64")
    hot = np.sort(t_ext[np.concatenate([val, test])].astype("int64"))
    pos = np.searchsorted(hot, hours)
    near = np.minimum(np.abs(hours - hot[np.clip(pos - 1, 0, len(hot) - 1)]),
                      np.abs(hot[np.clip(pos, 0, len(hot) - 1)] - hours)) <= buf
    pre_train = np.where(~near)[0]
    train = np.concatenate([pre_train, fo["train"] + npre])
    assert len(np.intersect1d(train, val)) == 0 and len(np.intersect1d(train, test)) == 0
    assert np.array_equal(t_ext[val], raw["time"][fo["val"]]) and np.array_equal(t_ext[test], raw["time"][fo["test"]])
    fold = {"fold": fold_id, "train": train, "val": val, "test": test, "n_pre_train": len(pre_train),
            "n_pre_dropped": int(near.sum())}
    D = prepare({"z": z, "month": month, "precip": precip, "time": t_ext}, fold)
    D["ref_orig"] = orig["ref_cont"]
    _S[fold_id] = D
    return D


def job_name(j):
    return f"{j['method']}_s{j['seed']}_f{j['fold']}"


def make_jobs():
    from revision.common import OUT
    picks = {int(k): v for k, v in json.loads((OUT / "arch_tau_picks.json").read_text()).items()}
    return [{"method": m, "seed": s, "fold": f, "lam_tv": picks[f] if m != "ungated" else 0.0,
             "lam_sp": LAM_SP if m != "ungated" else 0.0}
            for f, s, m in itertools.product(range(6), (0, 1), (f"tvmask_{TILE}", "ungated"))]


def run_job(j, outdir):
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from revision.common import ARCHES, agreement, auroc, make_gate, penalty, posthoc, tau_at
    D = build(j["fold"]); f = D["fold"]
    X, y = D["X"], D["y"]; tr, va, te = f["train"], f["val"], f["test"]
    t0 = time.time()
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    torch.manual_seed(j["seed"]); np.random.seed(j["seed"])
    gate = make_gate(j["method"], D["H"], D["W"], "l1")
    model = ARCHES[ARCH](D["H"], D["W"], gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    best_va, best_state, best_ep, best_tau, curve = -1.0, None, -1, None, []
    if gate is not None:
        sg = torch.zeros_like(gate.z); sag = torch.zeros_like(gate.z); cur = {"sg": sg, "sag": sag}
        snap = None
    for ep in range(EPOCHS):
        if gate is not None:
            gate.tau = tau_at("fixed40", ep, EPOCHS)
        model.train()
        for i in torch.randperm(len(tr)).split(BS):
            ld = bce(model(Xtr[i]), ytr[i])
            loss = ld + (penalty(gate, j["lam_sp"], j["lam_tv"]) if gate is not None else 0.0)
            if gate is not None:
                gd, = torch.autograd.grad(ld, gate.z, retain_graph=True)
                sg += gd.detach(); sag += gd.detach().abs()
            opt.zero_grad(); loss.backward(); opt.step()
        va_auc = roc_auc_score(y[va], auroc(model, X[va])); curve.append(va_auc)
        if va_auc > best_va:
            best_va, best_ep = va_auc, ep
            best_state = copy.deepcopy(model.state_dict()); best_tau = getattr(gate, "tau", None)
            if gate is not None:
                snap = (sg.clone(), sag.clone())
    model.load_state_dict(best_state)
    if best_tau is not None:
        gate.tau = best_tau
    model.eval()
    rec = dict(j, seconds=time.time() - t0, best_epoch=best_ep, val_auroc=best_va,
               test_auroc=roc_auc_score(y[te], auroc(model, X[te])), val_curve=curve,
               n_train=int(len(tr)), n_pre_train=f["n_pre_train"], n_pre_dropped=f["n_pre_dropped"],
               steps_to_best=int((best_ep + 1) * int(np.ceil(len(tr) / BS))))
    name = job_name(j)
    if gate is not None:
        imap = gate.importance(); z = gate.z.detach().numpy()
        np.save(outdir / f"{name}.npy", imap); np.save(outdir / f"{name}_z.npy", z)
        rec.update(agree_orig=agreement(imap, D["ref_orig"]), agree_ext=agreement(imap, D["ref_cont"]),
                   z_absmean=float(np.abs(z).mean()), mask_min=float(imap.min()), mask_max=float(imap.max()),
                   tau_at_best=float(best_tau),
                   coherence=float((snap[0].abs() / snap[1].clamp_min(1e-30)).mean()),
                   coherence_randomwalk=float(np.sqrt(2 / (np.pi * rec["steps_to_best"]))))
    else:
        Xmap = torch.tensor(X[va][:: max(1, len(va) // 400)][:400])
        ph = posthoc(model, Xmap)
        np.savez(outdir / f"{name}_posthoc.npz", **ph)
        rec["posthoc"] = {k: {"agree_orig": agreement(v, D["ref_orig"]), "agree_ext": agreement(v, D["ref_cont"])}
                          for k, v in ph.items()}
    torch.save(best_state, outdir / f"{name}.pt")
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="build every fold and run the assertions only")
    args = ap.parse_args()
    from revision.common import OUT
    if args.check:
        for f in range(6):
            D = build(f); fo = D["fold"]
            print(f"fold {f}: train {len(fo['train'])} (+{fo['n_pre_train']} pre-2010, "
                  f"{fo['n_pre_dropped']} dropped by buffer), val {len(fo['val'])}, test {len(fo['test'])}, "
                  f"corr(orig ref, ext ref) {np.corrcoef(D['ref_orig'].ravel(), D['ref_cont'].ravel())[0,1]:.3f}",
                  flush=True)
            _S.clear()
        print("ALIGNMENT CHECKS PASS"); return
    outdir = OUT / "jobs" / "ext"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    print(f"ext: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                extra = (f" |z| {rec['z_absmean']:.3f} range {rec['mask_min']:.3f}-{rec['mask_max']:.3f} "
                         f"coh {rec['coherence']:.3f} agree {rec['agree_orig']['pearson']:+.3f}") if "z_absmean" in rec else \
                        f" sal agree {rec['posthoc']['saliency']['agree_orig']['pearson']:+.3f}"
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s ep {rec['best_epoch']} "
                      f"testAUC {rec['test_auroc']:.3f}{extra}", flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
