"""Epoch-selection rule and temperature-range study on WeatherBench.

DESIGN PRE-COMMITTED in revision/PRECOMMIT_EPOCH_TAU2.md, including two falsifiable predictions
(epoch_1se helps; the temperature arms do not) and an adoption rule that requires validation-tied
agreement, no material AUROC loss, and equal-or-better stability before the paper's main results
change. Read that file before reading any number here.

6 arms x {tvmask_4x4, ungated} x 6 folds = 72 fits. Each arm gets its OWN ungated fit so that its
saliency baseline is the gradient of a predictor selected by that arm's own rule.

Penalties are NOT re-tuned: each fold uses its 1-SE lam_tv from the `arch` study, read from
results/arch_tau_picks.json. The parent therefore never runs torch before forking (see the fork
deadlock documented in arch_jobs._picks_from_arch).

Usage (server):
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  ~/nnexp_venv/bin/python3 revision/epoch_jobs.py --workers 36 --threads 3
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

# ------------------------------------------------------------------ pre-committed arms (do not edit)
ARMS = {
    "baseline":    dict(epoch_rule="argmax", tau0=2.0, epochs=40,  weight_decay=0.0),
    "epoch_1se":   dict(epoch_rule="1se",    tau0=2.0, epochs=40,  weight_decay=0.0),
    "epoch_final": dict(epoch_rule="final",  tau0=2.0, epochs=40,  weight_decay=0.0),
    "wd":          dict(epoch_rule="1se",    tau0=2.0, epochs=40,  weight_decay=1e-3),
    "tau_hi":      dict(epoch_rule="1se",    tau0=5.0, epochs=40,  weight_decay=0.0),
    "tau_long":    dict(epoch_rule="1se",    tau0=2.0, epochs=120, weight_decay=0.0),
}
LAM_SP, TILE, ARCH = 1e-1, "4x4", "c16_32"


def job_name(j):
    return f"{j['method']}_{j['arm']}_f{j['fold']}_tv{j['lam_tv']:g}"


def make_jobs():
    from revision.common import OUT
    p = OUT / "arch_tau_picks.json"
    if not p.exists():
        raise SystemExit("missing results/arch_tau_picks.json -- run arch_jobs.py tau --picks-only")
    picks = {int(k): v for k, v in json.loads(p.read_text()).items()}
    jobs = []
    for arm, f, meth in itertools.product(ARMS, range(N_FOLDS), (f"tvmask_{TILE}", "ungated")):
        jobs.append({"method": meth, "arm": arm, "fold": f, "seed": 0,
                     "lam_sp": LAM_SP if meth != "ungated" else 0.0,
                     "lam_tv": picks[f] if meth != "ungated" else 0.0, "sp_norm": "l1"})
    return jobs


def run_job(j, outdir):
    import torch
    from revision.common import fit, agreement, posthoc
    from revision.faithfulness import curves, summarize
    cfg = ARMS[j["arm"]]
    D, gf = _fold_data(j["fold"])
    f = D["fold"]
    t0 = time.time()
    r = fit(j["method"], D, j["seed"], lam_sp=j["lam_sp"], lam_tv=j["lam_tv"], sp_norm=j["sp_norm"],
            arch=ARCH, epochs=cfg["epochs"], epoch_rule=cfg["epoch_rule"], tau0=cfg["tau0"],
            weight_decay=cfg["weight_decay"])
    rec = dict(j, seconds=time.time() - t0, val_auroc=r["val_auroc"], test_auroc=r["test_auroc"],
               test_auroc_final_epoch=r["test_auroc_final_epoch"], best_epoch=r["best_epoch"],
               epoch_rule=r["epoch_rule"], epoch_se=r["epoch_se"], tau_at_best=r["tau_at_best"],
               tau0=r["tau0"], epochs=cfg["epochs"], weight_decay=cfg["weight_decay"],
               binariness=r["binariness"], n_params=r["n_params"])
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
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return name, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from revision.common import OUT

    outdir = OUT / "jobs" / "epoch"
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in make_jobs() if j["arm"] in args.arms]
    pending = [j for j in jobs if not (outdir / f"{job_name(j)}.json").exists()]
    pending.sort(key=lambda j: (j["arm"], j["fold"], j["method"]))
    if args.limit:
        pending = pending[:args.limit]
    print(f"epoch: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    import revision.jobs as J
    J._STATE.clear()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                name, rec = fu.result()
                ag = rec.get("agree_cont") or rec.get("posthoc", {}).get("saliency", {}).get("agree_cont", {})
                b = rec["binariness"]
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {name}: {rec['seconds']:.0f}s "
                      f"ep {rec['best_epoch']} tau {rec['tau_at_best'] if rec['tau_at_best'] is None else round(rec['tau_at_best'],2)} "
                      f"valAUC {rec['val_auroc']:.3f} testAUC {rec['test_auroc']:.3f} "
                      f"pearson {ag.get('pearson', float('nan')):+.3f} bin {b if b is None else round(b,3)}",
                      flush=True)
            except Exception as e:
                print(f"FAILED {job_name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
