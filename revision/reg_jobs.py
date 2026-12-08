"""Regularisation study (PRECOMMIT_REG.md -- read it first).

6 arms (reg_anchor = the c16_32 baseline, rebuilt; reg_nobn; reg_nodrop; reg_hd05; reg_sd01; reg_sd03)
x 2 seeds x 6 folds x (6 lam_tv at 4x4 + 1 ungated) = 504 fits. Same scoring as cap_jobs.py (each gated
job stores its own bootstrap SE of validation S, so 1-SE selection is a pure function of the JSON), plus
a per-epoch trajectory (val/test AUROC; gated: z and the step-level running mean of z; ungated: saliency)
saved as <name>_traj.npz for the trajectory readouts.

Usage (server):
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  ~/nnexp_venv/bin/python3 revision/reg_jobs.py --workers 20 --threads 3 [--reverse]
  ~/nnexp_venv/bin/python3 revision/reg_jobs.py --anchor     # bit-exactness check only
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

# ------------------------------------------------------------------ pre-committed (do not edit)
ARCH_SET = ["reg_anchor", "reg_nobn", "reg_nodrop", "reg_hd05", "reg_sd01", "reg_sd03"]
SEEDS = [0, 1]
TV_SET = [0.0, 1e-2, 5e-2, 2e-1, 0.5, 1.0]
LAM_SP, TILE = 1e-1, "4x4"


def job_name(j):
    return f"{j['method']}_{j['arch']}_s{j['seed']}_f{j['fold']}_tv{j['lam_tv']:g}"


def make_jobs():
    jobs = [{"method": f"tvmask_{TILE}", "arch": a, "seed": s, "fold": f,
             "lam_sp": LAM_SP, "lam_tv": tv, "sp_norm": "l1"}
            for a, s, f, tv in itertools.product(ARCH_SET, SEEDS, range(N_FOLDS), TV_SET)]
    jobs += [{"method": "ungated", "arch": a, "seed": s, "fold": f,
              "lam_sp": 0.0, "lam_tv": 0.0, "sp_norm": "l1"}
             for a, s, f in itertools.product(ARCH_SET, SEEDS, range(N_FOLDS))]
    return jobs


def run_job(j, outdir):
    done = outdir / f"{job_name(j)}.json"
    if done.exists():
        return job_name(j), json.loads(done.read_text()) | {"skipped": True}
    import torch
    from revision.common import fit, agreement, posthoc
    from revision.faithfulness import curves, summarize, block_bootstrap_se
    D, gf = _fold_data(j["fold"])
    f = D["fold"]
    t0 = time.time()
    r = fit(j["method"], D, j["seed"], lam_sp=j["lam_sp"], lam_tv=j["lam_tv"], sp_norm=j["sp_norm"],
            arch=j["arch"], traj=True, pen_warm=j.get("pen_warm", 0.0))
    rec = dict(j, seconds=time.time() - t0, val_auroc=r["val_auroc"], test_auroc=r["test_auroc"],
               best_epoch=r["best_epoch"], n_params=r["n_params"], tau_at_best=r["tau_at_best"],
               binariness=r["binariness"])
    name = job_name(j)
    np.savez(outdir / f"{name}_traj.npz", **r["traj"])
    torch.save(r["model"].state_dict(), outdir / f"{name}.pt")
    if r["imap"] is not None:
        maps = {"gate": r["imap"]}
        np.save(outdir / f"{name}.npy", r["imap"])
        rec.update(mask_min=float(r["imap"].min()), mask_max=float(r["imap"].max()),
                   z_absmean=float(r["model"].gate.z.detach().abs().mean()))
    else:
        maps = posthoc(r["model"], r["Xmap"])
        np.savez(outdir / f"{name}_posthoc.npz", **maps)
    for key, mp in maps.items():
        sub = rec if key == "gate" else rec.setdefault("posthoc", {}).setdefault(key, {})
        sub["agree_cont"] = agreement(mp, D["ref_cont"])
        sub["agree_bin"] = agreement(mp, D["ref_bin"])
        va = f["val"]
        if key == "gate":
            de, ins, pdel, pins = curves(r["model"], D["X"][va], D["y"][va], mp, filler=gf, return_preds=True)
            sub["val_S_se"] = float(block_bootstrap_se(pdel, pins, D["y"][va], block=120, reps=200))
        else:
            de, ins = curves(r["model"], D["X"][va], D["y"][va], mp, filler=gf)
        sub["val_faith"] = summarize(de, ins)
        te = f["test"]
        de, ins = curves(r["model"], D["X"][te], D["y"][te], mp, filler=gf)
        sub["test_faith"] = summarize(de, ins)
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


def anchor():
    """reg_anchor (with trajectory recording on) must reproduce the saved cap-sweep c16_32 cells exactly."""
    import torch
    from revision.common import OUT, fit
    D, _ = _fold_data(0)
    ok = True
    for meth, tv in (("tvmask_4x4", 0.2), ("ungated", 0.0)):
        sp = LAM_SP if meth != "ungated" else 0.0
        r = fit(meth, D, 0, lam_sp=sp, lam_tv=tv, sp_norm="l1", arch="reg_anchor", traj=True)
        c = json.loads((OUT / "jobs" / "cap" / f"{meth}_c16_32_s0_f0_tv{tv:g}.json").read_text())
        sd = torch.load(OUT / "jobs" / "cap" / f"{meth}_c16_32_s0_f0_tv{tv:g}.pt", map_location="cpu")
        dmax = max(float((r["model"].state_dict()[k].float() - v.float()).abs().max()) for k, v in sd.items())
        same = r["val_auroc"] == c["val_auroc"] and r["best_epoch"] == c["best_epoch"] and dmax == 0.0
        print(f"anchor {meth}: val {r['val_auroc']:.10f}/{c['val_auroc']:.10f} epoch {r['best_epoch']}/{c['best_epoch']} "
              f"max|d state| {dmax:.2e} traj val[best]={r['traj']['val'][r['best_epoch']]:.10f} -> "
              f"{'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
        ok &= same
    print("ANCHOR PASS" if ok else "ANCHOR FAIL"); return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--anchor", action="store_true")
    args = ap.parse_args()
    if args.anchor:
        _init(args.threads); sys.exit(0 if anchor() else 1)
    from revision.common import OUT
    outdir = OUT / "jobs" / "reg"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    pending.sort(key=lambda j: (ARCH_SET.index(j["arch"]), j["seed"], j["fold"], j["lam_tv"]), reverse=args.reverse)
    print(f"reg: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                ag = rec.get("agree_cont") or rec.get("posthoc", {}).get("saliency", {}).get("agree_cont", {})
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s "
                      f"ep {rec['best_epoch']} testAUC {rec['test_auroc']:.3f} "
                      f"pearson {ag.get('pearson', float('nan')):+.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
