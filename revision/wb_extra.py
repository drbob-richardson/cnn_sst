"""Application-scope runs for R1.5 / R2.5b: second region, second lead, seasons, and lagged precipitation.

R1.5 asks for more than one target region, more lead times and seasons, and a model that includes lagged
precipitation (since persistence out-scores the Z500 CNN). This runs, per held-out 2-year block:

  settings : (region pac = E North Pacific / NW N America, region eu = Central Europe) x (lead 2, 3 days)
  models   : persistence logistic (target's own current precip), logistic on Z500, CNN on Z500,
             and CNN(Z500) + current precip appended to the head  ("CNN+persist")
  masks    : the 4x4 TV-Mask at the penalty pair selected for the MAIN setting (lam_sp = 0.1, lam_tv = 0.2).
             No re-tuning is done for the new settings, which is the conservative choice: the new results
             get no tuning advantage.
  seasons  : test metrics are additionally reported on DJF and JJA subsets, and (for the main setting)
             masks are trained on DJF-only and JJA-only data to see whether the attribution moves.

Writes revision/results/extra_*.csv.

Usage:  .venv/bin/python revision/wb_extra.py --workers 6 --threads 3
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

LAM_SP, LAM_TV, TILE = 0.1, 0.2, "4x4"          # selected on the main setting; reused, not re-tuned
REGIONS = {"pac": None, "eu": "results/wb_precip_box_eu.npz"}
SETTINGS = [("pac", 2), ("pac", 3), ("eu", 2), ("eu", 3)]
N_FOLDS = 6
_ST = {}


def _init(threads):
    import torch
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)


def get_data(region, lead):
    from revision.common import REPO, load_raw, make_folds, prepare
    key = (region, lead)
    if key not in _ST:
        cache = REGIONS[region]
        raw = load_raw(REPO / cache if cache else None)
        folds = make_folds(raw["time"], lead_days=lead)
        _ST[key] = (raw, folds, raw["month"])
    return _ST[key]


def season_mask(month_idx, season):
    if season == "all":
        return np.ones(len(month_idx), bool)
    return np.isin(month_idx, {"DJF": [12, 1, 2], "JJA": [6, 7, 8]}[season])


def predictive_table(D, months, fold):
    """Persistence / logistic / CNN / CNN+persistence on the same split (test AUROC)."""
    import torch
    import torch.nn as nn
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from revision.common import fit, auroc
    tr, te = fold["train"], fold["test"]
    X, y, per = D["X"], D["y"], D["persist"]
    out = {}
    sc = StandardScaler().fit(per[tr].reshape(-1, 1))
    lp = LogisticRegression(max_iter=1000).fit(sc.transform(per[tr].reshape(-1, 1)), y[tr])
    out["persistence"] = roc_auc_score(y[te], lp.predict_proba(sc.transform(per[te].reshape(-1, 1)))[:, 1])
    Xf = X[:, 0].reshape(len(X), -1)
    scf = StandardScaler().fit(Xf[tr])
    lf = LogisticRegression(max_iter=2000).fit(scf.transform(Xf[tr]), y[tr])
    out["logistic_z500"] = roc_auc_score(y[te], lf.predict_proba(scf.transform(Xf[te]))[:, 1])
    r = fit("ungated", D, seed=0)
    out["cnn_z500"] = r["test_auroc"]
    # CNN logit + current precip, combined by logistic regression fitted on the training block
    ltr = np.log(np.clip(auroc(r["model"], X[tr]), 1e-6, 1 - 1e-6) / (1 - np.clip(auroc(r["model"], X[tr]), 1e-6, 1 - 1e-6)))
    lte = np.log(np.clip(auroc(r["model"], X[te]), 1e-6, 1 - 1e-6) / (1 - np.clip(auroc(r["model"], X[te]), 1e-6, 1 - 1e-6)))
    Ztr = np.c_[ltr, per[tr]]; Zte = np.c_[lte, per[te]]
    sc2 = StandardScaler().fit(Ztr)
    lc = LogisticRegression(max_iter=1000).fit(sc2.transform(Ztr), y[tr])
    out["cnn_plus_persist"] = roc_auc_score(y[te], lc.predict_proba(sc2.transform(Zte))[:, 1])
    return out, r


def run_cell(region, lead, fid):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from revision.common import OUT, agreement, auroc, fit, posthoc, prepare
    from revision.faithfulness import GaussianFill, curves, summarize
    raw, folds, month = get_data(region, lead)
    fold = folds[fid]
    D = prepare(raw, fold, lead_days=lead)
    months = month[: len(D["X"])]
    t0 = time.time()
    rows = []
    pred, ung = predictive_table(D, months, fold)
    gf = GaussianFill(D["X"][fold["train"]])
    te = fold["test"]
    ph = posthoc(ung["model"], ung["Xmap"])["saliency"]
    entries = {"TV-Mask 4x4": None, "Saliency": ph}
    r_mask = fit(f"tvmask_{TILE}", D, seed=0, lam_sp=LAM_SP, lam_tv=LAM_TV)
    entries["TV-Mask 4x4"] = r_mask["imap"]
    for nm, imap in entries.items():
        model = r_mask["model"] if nm.startswith("TV") else ung["model"]
        de, ins = curves(model, D["X"][te], D["y"][te], imap, filler=gf)
        s = summarize(de, ins)
        rec = {"region": region, "lead": lead, "fold": fid, "method": nm,
               "test_auroc": r_mask["test_auroc"] if nm.startswith("TV") else ung["test_auroc"],
               **{f"agree_{k}": v for k, v in agreement(imap, D["ref_cont"]).items()},
               "del_norm": s["deletion_auc_norm"], "ins_norm": s["insertion_auc_norm"], **pred}
        # seasonal test AUROC for the model that produced this map
        p = auroc(model, D["X"][te])
        for season in ("DJF", "JJA"):
            m = season_mask(months[te], season)
            rec[f"auroc_{season}"] = (roc_auc_score(D["y"][te][m], p[m])
                                      if m.sum() > 20 and len(np.unique(D["y"][te][m])) > 1 else np.nan)
        rows.append(rec)
    np.savez(OUT / "extra" / f"maps_{region}_l{lead}_f{fid}.npz",
             tvmask=entries["TV-Mask 4x4"], saliency=entries["Saliency"], ref=D["ref_cont"])
    return region, lead, fid, rows, time.time() - t0


def run_season_cell(fid, season):
    """Main setting (pac, lead 2): train the mask on one season only, compare with the all-season mask."""
    import numpy as np
    from revision.common import OUT, agreement, fit, prepare
    raw, folds, month = get_data("pac", 2)
    fold = dict(folds[fid])
    D = prepare(raw, fold, lead_days=2)
    months = month[: len(D["X"])]
    for k in ("train", "val", "test"):
        fold[k] = fold[k][season_mask(months[fold[k]], season)]
    D["fold"] = fold
    t0 = time.time()
    r = fit(f"tvmask_{TILE}", D, seed=0, lam_sp=LAM_SP, lam_tv=LAM_TV)
    rec = {"region": "pac", "lead": 2, "fold": fid, "method": f"TV-Mask 4x4 ({season}-trained)",
           "test_auroc": r["test_auroc"], "n_train": len(fold["train"]),
           **{f"agree_{k}": v for k, v in agreement(r["imap"], D["ref_cont"]).items()}}
    np.savez(OUT / "extra" / f"maps_season_{season}_f{fid}.npz", tvmask=r["imap"], ref=D["ref_cont"])
    return "pac", 2, fid, [rec], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    from revision.common import OUT
    (OUT / "extra").mkdir(parents=True, exist_ok=True)
    jobs = [(run_cell, (r, l, f)) for (r, l), f in itertools.product(SETTINGS, range(N_FOLDS))]
    jobs += [(run_season_cell, (f, s)) for f, s in itertools.product(range(N_FOLDS), ("DJF", "JJA"))]
    print(f"extra: {len(jobs)} cells, {args.workers} workers x {args.threads} threads", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(fn, *a): a for fn, a in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                reg, lead, fid, rr, dt = fu.result()
                rows += rr
                print(f"[{i}/{len(jobs)} {time.time()-t0:.0f}s] {reg} lead{lead} fold{fid} ({dt:.0f}s)", flush=True)
            except Exception as e:
                print(f"FAILED {futs[fu]}: {e!r}", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "extra_all.csv", index=False)
    print(f"-> {OUT / 'extra_all.csv'}")


if __name__ == "__main__":
    main()
