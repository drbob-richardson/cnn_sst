"""Penalty warm-up study (PRECOMMIT_WARM.md -- read it first).

c16_32, 4x4, lam_sp 0.1, lam_tv in the usual 6-value grid, seeds 0/1, six folds; the sparsity+TV penalty
is multiplied by a factor rising linearly from 0 to 1 over the first W epochs (step-level), W in {1, 3, 10}.
3 x 2 x 6 x 6 = 216 gated fits. No ungated fits: the penalty does not touch the ungated model, so saliency
comes from the regularisation study's reg_anchor ungated cells (same network, same seeds). Scoring and
trajectories exactly as reg_jobs.run_job.

  ~/nnexp_venv/bin/python3 revision/warm_jobs.py --anchor      # pen_warm=0 path must equal the cap cell
  ~/nnexp_venv/bin/python3 revision/warm_jobs.py --workers 16 --threads 3
"""

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revision.jobs import _fold_data, _init, N_FOLDS  # noqa: E402
from revision.reg_jobs import run_job as _run, LAM_SP, TILE, TV_SET, SEEDS  # noqa: E402

# ------------------------------------------------------------------ pre-committed (do not edit)
WARM = [1.0, 3.0, 10.0]


def job_name(j):
    return f"{j['method']}_warm{j['pen_warm']:g}_s{j['seed']}_f{j['fold']}_tv{j['lam_tv']:g}"


def make_jobs():
    return [{"method": f"tvmask_{TILE}", "arch": "c16_32", "pen_warm": w, "seed": s, "fold": f,
             "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            for w, s, f, tv in itertools.product(WARM, SEEDS, range(N_FOLDS), TV_SET)]


def run_job(j, outdir):
    # reg_jobs.run_job names files by arch; give each warm-up its own subdirectory
    sub = outdir / f"warm{j['pen_warm']:g}"; sub.mkdir(exist_ok=True)
    return _run(j, sub)


def anchor():
    import torch
    from revision.common import OUT, fit
    D, _ = _fold_data(0)
    r = fit("tvmask_4x4", D, 0, lam_sp=LAM_SP, lam_tv=0.2, sp_norm="l1", arch="c16_32", traj=True, pen_warm=0.0)
    c = json.loads((OUT / "jobs" / "cap" / "tvmask_4x4_c16_32_s0_f0_tv0.2.json").read_text())
    sd = torch.load(OUT / "jobs" / "cap" / "tvmask_4x4_c16_32_s0_f0_tv0.2.pt", map_location="cpu")
    dmax = max(float((r["model"].state_dict()[k].float() - v.float()).abs().max()) for k, v in sd.items())
    ok = r["val_auroc"] == c["val_auroc"] and r["best_epoch"] == c["best_epoch"] and dmax == 0.0
    print(f"anchor: val {r['val_auroc']:.10f}/{c['val_auroc']:.10f} epoch {r['best_epoch']}/{c['best_epoch']} "
          f"max|d state| {dmax:.2e} -> {'ANCHOR PASS' if ok else 'ANCHOR FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--anchor", action="store_true")
    args = ap.parse_args()
    if args.anchor:
        _init(args.threads); sys.exit(0 if anchor() else 1)
    from revision.common import OUT
    outdir = OUT / "jobs" / "warm"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    done = lambda j: (outdir / f"warm{j['pen_warm']:g}" /
                      f"{j['method']}_c16_32_s{j['seed']}_f{j['fold']}_tv{j['lam_tv']:g}.json").exists()
    pending = [j for j in jobs if not done(j)]
    print(f"warm: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] warm{futs[fu]['pen_warm']:g} {name}: "
                      f"{rec['seconds']:.0f}s ep {rec['best_epoch']} testAUC {rec['test_auroc']:.3f} "
                      f"|z| {rec['z_absmean']:.3f} pearson {rec['agree_cont']['pearson']:+.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
