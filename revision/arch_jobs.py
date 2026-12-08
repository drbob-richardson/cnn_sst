"""Architecture and temperature-schedule study (R2.4 implementation invariance; R2.S6/S7 tau).

THE DESIGN IS PRE-COMMITTED in revision/PRECOMMIT_ARCH_TAU.md, written and pushed to a remote
before any cell here ran. Read it first. The rules that bind this script:

  * c16_32 + fixed40 stays the paper's PRIMARY arm whatever comes out.
  * selection is on VALIDATION only, by the 1-SE rule pre-committed on 2026-09-18.
  * every arm that runs gets reported, including the ones that make us look worse.
  * the replication control (c16_32 + fixed40 against the recorded wb_final_1se_* numbers) must
    pass before any other number from this study is read.

Two plans:

  arch   168 fits = 4 architectures x 6 folds x (6 lam_tv configs at 4x4 + 1 ungated)
  tau     24 fits = 4 schedules x 6 folds, each at that fold's selected lam_tv from `arch`
                    (so run `arch` first; `tau` reads its picks)

Cells are cached per job exactly as revision/jobs.py does, so a killed run restarts where it
stopped. Usage, from the cnn_sst repo root:

  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  .venv/bin/python revision/arch_jobs.py arch --workers 4 --threads 3
  .venv/bin/python revision/arch_jobs.py arch --smoke          # 1 fold, 2 epochs, all 4 arches
  .venv/bin/python revision/arch_jobs.py tau  --workers 4 --threads 3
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

from revision.jobs import _fold_data, _init, N_FOLDS  # noqa: E402  (same caching / thread setup)

# ----------------------------------------------------------------- pre-committed grids (do not edit)
ARCH_SET = ["c8", "c16_32", "c16_32_64", "pool48"]
TAU_SET = ["fixed40", "fast20", "const05", "const10"]
TV_SET = [0.0, 1e-2, 5e-2, 2e-1, 0.5, 1.0]
LAM_SP = 1e-1          # consensus pick from the original selection; fixed here
TILE = "4x4"           # validation-selected in all 6 folds; fixed here
PRIMARY_ARCH, PRIMARY_TAU = "c16_32", "fixed40"


def job_name(j):
    return (f"{j['method']}_{j['arch']}_{j['tau_sched']}_f{j['fold']}"
            f"_sp{j['lam_sp']:g}_tv{j['lam_tv']:g}")


def arch_jobs():
    """Gated 4x4 TV-Mask over the lam_tv grid, plus one ungated fit per (arch, fold) so that each
    architecture's post-hoc baselines are gradients of ITS OWN model."""
    jobs = [{"method": f"tvmask_{TILE}", "arch": a, "tau_sched": PRIMARY_TAU, "fold": f,
             "seed": 0, "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            for a, f, tv in itertools.product(ARCH_SET, range(N_FOLDS), TV_SET)]
    jobs += [{"method": "ungated", "arch": a, "tau_sched": PRIMARY_TAU, "fold": f,
              "seed": 0, "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"}
             for a, f in itertools.product(ARCH_SET, range(N_FOLDS))]
    return jobs


def tau_jobs():
    """Each schedule at the PRIMARY architecture, using each fold's own lam_tv selected in `arch`,
    so the schedule effect is not confounded with penalty selection. fixed40 cells already exist
    from `arch` and are skipped by the cache."""
    picks = _picks_from_arch()
    return [{"method": f"tvmask_{TILE}", "arch": PRIMARY_ARCH, "tau_sched": s, "fold": f,
             "seed": 0, "lam_sp": LAM_SP, "lam_tv": picks[f], "sp_norm": "l1"}
            for s, f in itertools.product(TAU_SET, range(N_FOLDS))]


def pick_1se(recs, fold, raw, folds):
    """The 1-SE rule of revision/rule_1se.py, applied to one candidate set. Reimplemented here rather
    than imported because rule_1se.py is a script over the `select`/`baselines` plans; the rule itself
    is identical -- AUROC guard, bootstrap SE of the best configuration's validation S (30-day blocks
    = 120 steps, 200 resamples), then the MOST REGULARIZED configuration within 1 SE."""
    from revision.analyze_wb import GUARD, rebuild, s_val
    from revision.common import OUT, prepare
    from revision.faithfulness import GaussianFill, block_bootstrap_se, curves
    best = max(r["val_auroc"] for r in recs)
    ok = [r for r in recs if r["val_auroc"] >= best - GUARD]
    top = max(ok, key=s_val)
    D = prepare(raw, folds[fold]); va = D["fold"]["val"]
    c = np.load(OUT / "cache" / f"gauss_fold{fold}.npz")
    gf = GaussianFill.__new__(GaussianFill); gf.mu, gf.S = c["mu"], c["S"]
    model = rebuild(top, D["H"], D["W"])
    imap = np.load(top["path"] + ".npy")
    _, _, pdel, pins = curves(model, D["X"][va], D["y"][va], imap, filler=gf, return_preds=True)
    se = block_bootstrap_se(pdel, pins, D["y"][va], block=120, reps=200)
    keep = [r for r in ok if s_val(r) >= s_val(top) - se]
    pick = max(keep, key=lambda r: r["lam_tv"])
    print(f"  fold {fold}: best S {s_val(top):+.3f} (tv={top['lam_tv']:g})  SE {se:.3f}  "
          f"-> 1-SE pick tv={pick['lam_tv']:g} ({len(keep)} of {len(ok)} tied)", flush=True)
    return pick["lam_tv"]


PICKS_CACHE = "arch_tau_picks.json"


def _picks_from_arch(use_cache=True):
    """1-SE pick of lam_tv per fold at the primary architecture, from the `arch` plan's cells.

    CACHED ON PURPOSE. Computing the picks rebuilds fitted models and runs torch inference. Doing
    that in the parent and then letting ProcessPoolExecutor fork deadlocks every child on its first
    BLAS call: the child inherits a locked mutex from the parent's already-initialised torch/OpenMP
    thread pool. That is exactly how the first `tau` launch hung -- alive for three days, 24 workers,
    zero cells, because the `arch` plan builds its job list statically and never trips this while
    `tau` does. So: run `--picks-only` in its own process first, then the run reads this JSON and the
    parent never touches torch before forking."""
    from revision.common import OUT, load_raw, make_folds
    cache = OUT / PICKS_CACHE
    if use_cache:
        if not cache.exists():
            raise SystemExit(f"picks not cached. Run first, in its own process:\n"
                             f"  .venv/bin/python revision/arch_jobs.py tau --picks-only")
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    d = OUT / "jobs" / "arch"
    raw = load_raw(); folds = make_folds(raw["time"])
    out = {}
    for f in range(N_FOLDS):
        recs = []
        for tv in TV_SET:
            j = {"method": f"tvmask_{TILE}", "arch": PRIMARY_ARCH, "tau_sched": PRIMARY_TAU,
                 "fold": f, "seed": 0, "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            p = d / f"{job_name(j)}.json"
            if not p.exists():
                raise SystemExit(f"run the `arch` plan first: missing {p.name}")
            r = json.loads(p.read_text()); r["path"] = str(p.with_suffix(""))
            recs.append(r)
        out[f] = pick_1se(recs, f, raw, folds)
    cache.write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1))
    print(f"-> cached picks in {cache}", flush=True)
    return out


def run_job(j, outdir, epochs):
    import torch
    from revision.common import fit, agreement, posthoc
    from revision.faithfulness import curves, summarize
    D, gf = _fold_data(j["fold"])
    f = D["fold"]
    t0 = time.time()
    r = fit(j["method"], D, j["seed"], lam_sp=j["lam_sp"], lam_tv=j["lam_tv"], sp_norm=j["sp_norm"],
            epochs=epochs, arch=j["arch"], tau_sched=j["tau_sched"])
    rec = dict(j, epochs=epochs, seconds=time.time() - t0, val_auroc=r["val_auroc"],
               test_auroc=r["test_auroc"], best_epoch=r["best_epoch"], n_params=r["n_params"],
               tau_at_best=r["tau_at_best"], binariness=r["binariness"])
    name = job_name(j)
    torch.save(r["model"].state_dict(), outdir / f"{name}.pt")
    if r["imap"] is not None:
        maps = {"gate": r["imap"]}
        np.save(outdir / f"{name}.npy", r["imap"])
    else:
        maps = posthoc(r["model"], r["Xmap"])
        np.savez(outdir / f"{name}_posthoc.npz", **maps)
    for key, mp in maps.items():
        sub = rec if key == "gate" else rec.setdefault("posthoc", {}).setdefault(key, {})
        sub["agree_cont"] = agreement(mp, D["ref_cont"])
        sub["agree_bin"] = agreement(mp, D["ref_bin"])
        for split in ("val", "test"):
            idx = f[split]
            de, ins = curves(r["model"], D["X"][idx], D["y"][idx], mp, filler=gf)
            sub[f"{split}_faith"] = summarize(de, ins)
            sub[f"{split}_curves"] = {"deletion": de.tolist(), "insertion": ins.tolist()}
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


PLANS = {"arch": arch_jobs, "tau": tau_jobs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=list(PLANS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--picks-only", action="store_true",
                    help="compute and cache the per-fold 1-SE lam_tv picks, then exit (run this in "
                         "its own process before the `tau` plan -- see _picks_from_arch)")
    ap.add_argument("--smoke", action="store_true",
                    help="fold 0 only, 2 epochs, one config per architecture, into jobs/arch_smoke/")
    args = ap.parse_args()
    from revision.common import OUT

    if args.picks_only:
        picks = _picks_from_arch(use_cache=False)
        print({f: picks[f] for f in sorted(picks)})
        return

    tag = args.plan
    jobs = PLANS[args.plan]()
    if args.smoke:
        tag, args.epochs, args.folds = f"{args.plan}_smoke", 2, [0]
        if args.plan == "arch":
            jobs = [j for j in jobs if j["lam_tv"] in (0.0, 0.2)]
    outdir = OUT / "jobs" / tag
    outdir.mkdir(parents=True, exist_ok=True)

    jobs = [j for j in jobs if j["fold"] in args.folds]
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    pending.sort(key=lambda j: (j["arch"], j["tau_sched"], j["lam_tv"], j["fold"]))
    if args.limit:
        pending = pending[:args.limit]
    print(f"{tag}: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}, "
          f"epochs={args.epochs}", flush=True)
    t0 = time.time()
    for f in sorted({j["fold"] for j in pending}):      # build fill caches serially (avoids a race)
        if not (OUT / "cache" / f"gauss_fold{f}.npz").exists():
            _fold_data(f)
            print(f"  cached Gaussian fill for fold {f} ({time.time()-t0:.0f}s)", flush=True)
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir, args.epochs): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                ag = rec.get("agree_cont") or rec.get("posthoc", {}).get("saliency", {}).get("agree_cont", {})
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s "
                      f"params {rec['n_params']} val {rec['val_auroc']:.3f} "
                      f"pearson {ag.get('pearson', float('nan')):+.3f} "
                      f"bin {rec['binariness'] if rec['binariness'] is None else round(rec['binariness'], 3)}",
                      flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
