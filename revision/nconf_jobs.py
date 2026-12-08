"""Lead-3 confirmation of the nuisance-integration arms (PRECOMMIT_NUIS.md, Part B -- read it first).

Regions pac and eu, lead 3 days, 6 replicates x 6 folds. Comparators always: single TV-Mask at fixed lam_tv 0.2
(seeds 300+s) and ungated (seeds 300+s; saliency + ARD checkpoints). Arms only if promising in screening:
SG5 (seeds 400+r), LGV (seeds 500+r), ARD/ARDs on the ungated checkpoints. Files: results/jobs/nconf/.

Usage (server, from cnn_sst root):
  python3 revision/nconf_jobs.py --check                       # loader check, no training
  python3 revision/nconf_jobs.py --arms SG5,LGV,ARD --ard-var ARDs --workers 30 --threads 3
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
from revision.jobs import _init, N_FOLDS  # noqa: E402

# ------------------------------------------------------------------ pre-committed (do not edit)
REGIONS = {"pac": None, "eu": "results/wb_precip_box_eu.npz"}
LEAD = 3
REPS = range(6)
SEED0 = {"single": 300, "ung": 300, "SG5": 400, "LGV": 500}
_ST = {}


def data(region, fold):
    from revision.common import OUT, REPO, load_raw, make_folds, prepare
    key = (region, fold)
    if key not in _ST:
        if (region, "raw") not in _ST:
            c = REGIONS[region]; raw = load_raw(REPO / c if c else None)
            _ST[(region, "raw")] = raw; _ST[(region, "folds")] = make_folds(raw["time"], lead_days=LEAD)
        _ST[key] = prepare(_ST[(region, "raw")], _ST[(region, "folds")][fold], lead_days=LEAD)
    return _ST[key]


def name(j):
    return f"{j['kind']}_{j['region']}_r{j['rep']}_f{j['fold']}"


def run_job(j, outdir):
    out = outdir / f"{name(j)}.json"
    if out.exists():
        return out.stem, json.loads(out.read_text())
    import torch
    from revision.common import agreement, fit, posthoc
    t0 = time.time(); D = data(j["region"], j["fold"]); k = j["kind"]
    rec = dict(j, lead=LEAD)
    if k == "single":
        r = fit("tvmask_4x4", D, SEED0[k] + j["rep"], lam_sp=0.1, lam_tv=0.2, sp_norm="l1", arch="c16_32", traj=True)
        np.save(outdir / f"{out.stem}.npy", r["imap"]); np.savez(outdir / f"{out.stem}_traj.npz", z=r["traj"]["z"])
        rec.update(val_auroc=r["val_auroc"], test_auroc=r["test_auroc"], best_epoch=r["best_epoch"],
                   z_absmean=float(r["model"].gate.z.detach().abs().mean()), agree_cont=agreement(r["imap"], D["ref_cont"]))
    elif k == "ung":
        r = fit("ungated", D, SEED0[k] + j["rep"], lam_sp=0.0, lam_tv=0.0, sp_norm="l1", arch="c16_32", traj=True)
        torch.save(r["model"].state_dict(), outdir / f"{out.stem}.pt")
        maps = posthoc(r["model"], r["Xmap"]); np.savez(outdir / f"{out.stem}_posthoc.npz", **maps)
        np.savez(outdir / f"{out.stem}_traj.npz", sal=r["traj"]["sal"])
        rec.update(val_auroc=r["val_auroc"], test_auroc=r["test_auroc"], best_epoch=r["best_epoch"],
                   agree_cont=agreement(maps["saliency"], D["ref_cont"]))
    elif k in ("SG5", "LGV"):
        from revision.nuis_jobs import train
        r = train(D, SEED0[k] + j["rep"], 5 if k == "SG5" else 1, k == "LGV")
        np.save(outdir / f"{out.stem}.npy", r["imap"]); np.savez(outdir / f"{out.stem}_traj.npz", z=r["z"])
        rec.update({q: r[q] for q in ("val_auroc", "best_epoch", "test_auroc", "z_absmean", "mask_range")},
                   agree_cont=agreement(r["imap"], D["ref_cont"]))
    elif k == "ARD":
        from scipy.special import expit
        from sklearn.metrics import roc_auc_score
        from revision.common import ARCHES
        from revision.ard_jobs import ard, feats, GH, GW
        pt = outdir / f"{name(dict(j, kind='ung'))}.pt"
        model = ARCHES["c16_32"](D["H"], D["W"], None); model.load_state_dict(torch.load(pt, map_location="cpu"))
        f = D["fold"]; X, y = D["X"], D["y"]
        a = ard(feats(model, X[f["train"]]), y[f["train"]], j["var"] == "ARDs")
        Pte = feats(model, X[f["test"]])
        rel = np.kron(-a["la"].reshape(GH, GW), np.ones((4, 4)))[: D["H"], : D["W"]]
        np.save(outdir / f"{out.stem}.npy", rel)
        rec.update(test_auroc=float(roc_auc_score(y[f["test"]], expit(np.c_[Pte, np.ones(len(Pte))] @ a["w"]))),
                   conv_last=a["conv"][-1], agree_cont=agreement(rel, D["ref_cont"]))
    rec["seconds"] = time.time() - t0
    out.write_text(json.dumps(rec, indent=1))
    return out.stem, rec


def check():
    for reg in REGIONS:
        for f in range(N_FOLDS):
            D = data(reg, f)
            print(f"{reg} fold {f}: n train/val/test {len(D['fold']['train'])}/{len(D['fold']['val'])}/"
                  f"{len(D['fold']['test'])} pos {D['y'][D['fold']['test']].mean():.3f}", flush=True)
    print("CHECK DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="")
    ap.add_argument("--ard-var", default="ARDs")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(); return
    from revision.common import OUT
    outdir = OUT / "jobs" / "nconf"; outdir.mkdir(parents=True, exist_ok=True)
    arms = [a for a in args.arms.split(",") if a]
    grid = list(itertools.product(REGIONS, REPS, range(N_FOLDS)))
    first = [{"kind": k, "region": g, "rep": r, "fold": f} for k in ["SG5"] if k in arms for g, r, f in grid]
    first += [{"kind": k, "region": g, "rep": r, "fold": f} for k in ("ung", "single") for g, r, f in grid]
    first += [{"kind": "LGV", "region": g, "rep": r, "fold": f} for g, r, f in grid if "LGV" in arms]
    second = [{"kind": "ARD", "var": args.ard_var, "region": g, "rep": r, "fold": f} for g, r, f in grid if "ARD" in arms]
    t0 = time.time()
    for batch, w, th in ((first, args.workers, args.threads), (second, 12, 8)):
        pending = [j for j in batch if not (outdir / f"{name(j)}.json").exists()]
        if not pending:
            continue
        print(f"nconf: {len(pending)} pending ({w}x{th})", flush=True)
        with ProcessPoolExecutor(w, initializer=_init, initargs=(th,)) as ex:
            futs = {ex.submit(run_job, j, outdir): j for j in pending}
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    n, r = fu.result()
                    print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {n}: test {r['test_auroc']:.3f}", flush=True)
                except Exception as e:
                    print(f"FAILED {name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
