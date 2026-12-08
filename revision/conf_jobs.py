"""Fresh-seed confirmation of the W=3 warm-up (PRECOMMIT_CONF.md). 288 gated + 24 ungated fits.
Files: results/jobs/conf/warm{W}/ (gated), results/jobs/conf/ung/ (ungated); scoring = reg_jobs.run_job."""

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revision.jobs import _init, N_FOLDS  # noqa: E402
from revision.reg_jobs import run_job as _run, LAM_SP, TILE, TV_SET  # noqa: E402

# ------------------------------------------------------------------ pre-committed (do not edit)
SEEDS = [2, 3, 4, 5]
WARM = [0.0, 3.0]


def sub(j):
    return "ung" if j["method"] == "ungated" else f"warm{j['pen_warm']:g}"


def make_jobs():
    jobs = [{"method": f"tvmask_{TILE}", "arch": "c16_32", "pen_warm": w, "seed": s, "fold": f,
             "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            for w, s, f, tv in itertools.product(WARM, SEEDS, range(N_FOLDS), TV_SET)]
    jobs += [{"method": "ungated", "arch": "c16_32", "pen_warm": 0.0, "seed": s, "fold": f,
              "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"} for s, f in itertools.product(SEEDS, range(N_FOLDS))]
    return jobs


def run_job(j, outdir):
    d = outdir / sub(j); d.mkdir(exist_ok=True)
    return _run(j, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    from revision.common import OUT
    outdir = OUT / "jobs" / "conf"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    name = lambda j: f"{j['method']}_c16_32_s{j['seed']}_f{j['fold']}_tv{j['lam_tv']:g}.json"
    pending = [j for j in jobs if not (outdir / sub(j) / name(j)).exists()]
    print(f"conf: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                n, rec = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {sub(futs[fu])} {n}: ep {rec['best_epoch']} "
                      f"testAUC {rec['test_auroc']:.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {sub(futs[fu])} {name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
