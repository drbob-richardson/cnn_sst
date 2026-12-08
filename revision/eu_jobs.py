"""Europe-region test of fixed lambda_tv = 0.2 vs 1-SE selection (PRECOMMIT_EU.md -- read it first).

216 gated + 36 ungated fits, scored by reg_jobs.run_job with the data loader pointed at the Europe series.
Files: results/jobs/eu/.

Usage (server, from cnn_sst root):
  ~/nnexp_venv/bin/python3 revision/eu_jobs.py --check            # loader identity check, no training
  ~/nnexp_venv/bin/python3 revision/eu_jobs.py --workers 24 --threads 3
"""

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import revision.reg_jobs as RJ  # noqa: E402
from revision.jobs import _init, N_FOLDS  # noqa: E402
from revision.reg_jobs import LAM_SP, TILE, TV_SET, job_name  # noqa: E402

# ------------------------------------------------------------------ pre-committed (do not edit)
SEEDS = [0, 1, 2, 3, 4, 5]
REGION_CACHE = "results/wb_precip_box_eu.npz"
_ST = {}


def _fold_data_region(fold_id, cache=REGION_CACHE, tag="eu"):
    from revision.common import OUT, REPO, load_raw, make_folds, prepare
    from revision.faithfulness import GaussianFill
    key = (tag, fold_id)
    if key not in _ST:
        if (tag, "raw") not in _ST:
            raw = load_raw(REPO / cache if cache else None)
            _ST[(tag, "raw")] = raw; _ST[(tag, "folds")] = make_folds(raw["time"])
        D = prepare(_ST[(tag, "raw")], _ST[(tag, "folds")][fold_id])
        cpath = OUT / "cache" / f"gauss_{tag}_fold{fold_id}.npz"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        if cpath.exists():
            c = np.load(cpath); gf = GaussianFill.__new__(GaussianFill); gf.mu, gf.S = c["mu"], c["S"]
        else:
            gf = GaussianFill(D["X"][D["fold"]["train"]])
            np.savez(cpath, mu=gf.mu, S=gf.S)
        _ST[key] = (D, gf)
    return _ST[key]


RJ._fold_data = _fold_data_region          # run_job looks this name up in reg_jobs at call time


def run_job(j, outdir):
    """Worker entry point defined here so that importing this module (and the patch above) happens in every
    worker under any multiprocessing start method; the assert guards against silently using Pacific data."""
    assert RJ._fold_data is _fold_data_region and j["region"] == "eu"
    return RJ.run_job(j, outdir)


def make_jobs():
    jobs = [{"method": f"tvmask_{TILE}", "arch": "c16_32", "region": "eu", "seed": s, "fold": f,
             "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            for s, f, tv in itertools.product(SEEDS, range(N_FOLDS), TV_SET)]
    jobs += [{"method": "ungated", "arch": "c16_32", "region": "eu", "seed": s, "fold": f,
              "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"} for s, f in itertools.product(SEEDS, range(N_FOLDS))]
    return jobs


def check():
    """New loader with the Pacific series must equal the existing loader; report the Europe set-up."""
    from revision.jobs import _fold_data as old
    ok = True
    for f in range(N_FOLDS):
        A, _ = old(f); B, _ = _fold_data_region(f, cache=None, tag="pac")
        same = all(np.array_equal(A[k], B[k]) for k in ("X", "y", "ref_cont", "ref_bin")) and \
            all(np.array_equal(A["fold"][k], B["fold"][k]) for k in ("train", "val", "test"))
        E, _ = _fold_data_region(f)
        fsame = all(np.array_equal(E["fold"][k], A["fold"][k]) for k in ("train", "val", "test"))
        r = float(np.corrcoef(E["ref_cont"].ravel(), A["ref_cont"].ravel())[0, 1])
        print(f"fold {f}: pac loader identical {same} | eu folds equal pac {fsame} | eu pos rate "
              f"{E['y'][E['fold']['test']].mean():.3f} | corr(ref_eu, ref_pac) {r:+.3f}", flush=True)
        ok &= same
    print("CHECK PASS" if ok else "CHECK FAIL"); return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    from revision.common import OUT
    outdir = OUT / "jobs" / "eu"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    print(f"eu: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                n, rec = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {n}: ep {rec['best_epoch']} "
                      f"testAUC {rec['test_auroc']:.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
