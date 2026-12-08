"""Resumable parallel job runner for the revision's WeatherBench fits.

One job = (method, fold, seed, lam_sp, lam_tv, sp_norm). Each job trains on the fold's training block,
early-stops on validation AUROC, and writes revision/results/jobs/<tag>/<job>.json (+ .pt state dict +
.npy importance map). With --val-faith, deletion/insertion curves (own model, conditional-Gaussian fill)
are computed on the VALIDATION block for penalty selection; --test-faith does the same on the test block.

The Gaussian fill (Ledoit-Wolf covariance on the training block) is cached per fold in
revision/results/cache/.

Usage:
  .venv/bin/python revision/jobs.py select --workers 4 --threads 3        # penalty/tiling selection grid
  .venv/bin/python revision/jobs.py select_ext                            # 4x4, lam_tv in {0.5, 1.0}
  .venv/bin/python revision/jobs.py baselines                             # ungated(+post-hoc), attention, tuned L0/STG
"""

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SP_GRID = [1e-3, 1e-2, 1e-1]
TV_GRID = [0.0, 1e-2, 5e-2, 2e-1]
TILES = ["pixel", "2x2", "4x4"]
N_FOLDS = 6

_STATE = {}


def _init(threads):
    import torch
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)


def _fold_data(fold_id):
    from revision.common import OUT, load_raw, make_folds, prepare
    from revision.faithfulness import GaussianFill
    if fold_id not in _STATE:
        if "raw" not in _STATE:
            _STATE["raw"] = load_raw(); _STATE["folds"] = make_folds(_STATE["raw"]["time"])
        D = prepare(_STATE["raw"], _STATE["folds"][fold_id])
        cache = OUT / "cache" / f"gauss_fold{fold_id}.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.exists():
            c = np.load(cache); gf = GaussianFill.__new__(GaussianFill); gf.mu, gf.S = c["mu"], c["S"]
        else:
            gf = GaussianFill(D["X"][D["fold"]["train"]])
            np.savez(cache, mu=gf.mu, S=gf.S)
        _STATE[fold_id] = (D, gf)
    return _STATE[fold_id]


def job_name(j):
    return f"{j['method']}_f{j['fold']}_s{j['seed']}_sp{j['lam_sp']:g}_tv{j['lam_tv']:g}_{j['sp_norm']}"


def run_job(j, outdir, val_faith, test_faith):
    import torch
    from revision.common import fit, agreement, posthoc
    from revision.faithfulness import curves, summarize
    D, gf = _fold_data(j["fold"])
    f = D["fold"]
    t0 = time.time()
    r = fit(j["method"], D, j["seed"], lam_sp=j["lam_sp"], lam_tv=j["lam_tv"], sp_norm=j["sp_norm"])
    rec = dict(j, seconds=time.time() - t0, val_auroc=r["val_auroc"], test_auroc=r["test_auroc"],
               test_auroc_final_epoch=r["test_auroc_final_epoch"], best_epoch=r["best_epoch"])
    name = job_name(j)
    torch.save(r["model"].state_dict(), outdir / f"{name}.pt")
    if r["imap"] is not None:
        maps = {"gate": r["imap"]}
        np.save(outdir / f"{name}.npy", r["imap"])
    else:                                              # ungated: post-hoc maps on validation inputs
        maps = posthoc(r["model"], r["Xmap"])
        np.savez(outdir / f"{name}_posthoc.npz", **maps)
    for key, mp in maps.items():
        sub = rec if key == "gate" else rec.setdefault("posthoc", {}).setdefault(key, {})
        sub["agree_cont"] = agreement(mp, D["ref_cont"]); sub["agree_bin"] = agreement(mp, D["ref_bin"])
        for flag, split in [(val_faith, "val"), (test_faith, "test")]:
            if flag:
                idx = f[split]
                de, ins = curves(r["model"], D["X"][idx], D["y"][idx], mp, filler=gf)
                sub[f"{split}_faith"] = summarize(de, ins)
                sub[f"{split}_curves"] = {"deletion": de.tolist(), "insertion": ins.tolist()}
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


TV_EXT = [0.5, 1.0]                     # extension after the 4x4 pick landed on the grid edge (author, 2026-09-17)
GATE_GRID = [1e-3, 1e-2, 1e-1]          # L0 / STG sparsity weight, tuned by the same validation rule


def selection_jobs(sp_norm="l1", seed=0):
    return [{"method": f"tvmask_{t}", "fold": f, "seed": seed, "lam_sp": sp, "lam_tv": tv, "sp_norm": sp_norm}
            for f, t, sp, tv in itertools.product(range(N_FOLDS), TILES, SP_GRID, TV_GRID)]


def extension_jobs(sp_norm="l1", seed=0):
    return [{"method": "tvmask_4x4", "fold": f, "seed": seed, "lam_sp": sp, "lam_tv": tv, "sp_norm": sp_norm}
            for f, sp, tv in itertools.product(range(N_FOLDS), SP_GRID, TV_EXT)]


def baseline_jobs(seed=0):
    jobs = [{"method": m, "fold": f, "seed": seed, "lam_sp": lam, "lam_tv": 0.0, "sp_norm": "l1"}
            for f, m, lam in itertools.product(range(N_FOLDS), ["L0_gate", "STG_gate"], GATE_GRID)]
    jobs += [{"method": m, "fold": f, "seed": seed, "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"}
             for f, m in itertools.product(range(N_FOLDS), ["ungated", "attention"])]
    return jobs


def seed_jobs(seed=1):
    """Refit the validation-SELECTED configuration of each method with a second initialization (R1.2c)."""
    import csv
    from revision.common import OUT as _OUT
    want = {"TV-Mask", "L0 gate", "STG gate"}
    jobs = []
    picks = _OUT / "wb_final_1se_picks.csv"          # 1-SE picks when available, else the argmax picks
    with open(picks if picks.exists() else _OUT / "wb_final_picks.csv") as fh:
        for row in csv.DictReader(fh):
            if row["method"] in want:
                meth, sp, tv = row["config"].split()
                jobs.append({"method": meth, "fold": int(row["fold"]), "seed": seed,
                             "lam_sp": float(sp.split("=")[1]), "lam_tv": float(tv.split("=")[1]), "sp_norm": "l1"})
    jobs += [{"method": "ungated", "fold": f, "seed": seed, "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"}
             for f in range(N_FOLDS)]
    return jobs


PLANS = {"select": ("select", selection_jobs), "select_ext": ("select", extension_jobs),
         "baselines": ("baselines", baseline_jobs), "seeds": ("seeds", seed_jobs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=list(PLANS))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--limit", type=int, default=0, help="run only the first N pending jobs (timing test)")
    args = ap.parse_args()
    from revision.common import OUT
    sub, make_jobs = PLANS[args.plan]
    outdir = OUT / "jobs" / sub; outdir.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in make_jobs() if j["fold"] in args.folds]
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    # interleave folds so partial runs cover every fold
    pending.sort(key=lambda j: (j["method"], j["lam_sp"], j["lam_tv"], j["fold"]))
    if args.limit:
        pending = pending[:args.limit]
    print(f"{args.plan}: {len(jobs)} jobs, {len(pending)} pending, {args.workers} workers x {args.threads} threads",
          flush=True)
    t0 = time.time()
    for f in sorted({j["fold"] for j in pending}):          # build Gaussian-fill caches serially (avoids a race)
        if not (OUT / "cache" / f"gauss_fold{f}.npz").exists():
            _fold_data(f); print(f"  cached Gaussian fill for fold {f} ({time.time()-t0:.0f}s)", flush=True)
    _STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir, True, True): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                vf = rec.get("val_faith") or rec.get("posthoc", {}).get("saliency", {}).get("val_faith", {})
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s "
                      f"val {rec['val_auroc']:.3f} ins-del(val,norm) "
                      f"{vf.get('insertion_auc_norm', np.nan) - vf.get('deletion_auc_norm', np.nan):+.3f}", flush=True)
            except Exception as e:  # keep the pool alive; failed jobs stay pending for a rerun
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
