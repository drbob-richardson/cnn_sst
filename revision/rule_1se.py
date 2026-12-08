"""Pre-committed 1-SE selection rule (replaces the noise-dominated argmax rule).

Motivation, from VALIDATION data only: within a fold the gap between the best and second-best
validation S = insertion_auc_norm - deletion_auc_norm is 0.008-0.033, while the spread of S across
configurations is ~0.1. The argmax is therefore dominated by sampling noise (on fold 3 it selected
lam_TV = 0.01 over a statistically indistinguishable lam_TV = 0.2).

RULE (fixed before any test-set numbers were recomputed):
  1. Within a fold and method group, keep configurations whose validation AUROC is within GUARD of the best.
  2. Compute S_val for each, and a moving-block bootstrap SE of S_val for the best configuration
     (30-day blocks, 200 resamples) on the validation block.
  3. Keep configurations with S_val >= max(S_val) - SE, and among those choose the MOST REGULARIZED:
     largest lam_TV, then largest tile, then largest lam_sp (for L0/STG, which have no TV term: largest
     sparsity weight). Ties are broken toward the structural prior the method assumes, as in the standard
     one-standard-error rule for the lasso.

This script computes and caches the per-fold, per-group SEs; revision/analyze_wb.py --rule 1se applies them.

Usage:  .venv/bin/python revision/rule_1se.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.analyze_wb import GUARD, load_jobs, rebuild, s_val  # noqa: E402
from revision.common import OUT, load_raw, make_folds, prepare  # noqa: E402
from revision.faithfulness import GaussianFill, block_bootstrap_se, curves  # noqa: E402


def groups(tv, base):
    """Candidate sets per method group, matching analyze_wb.py."""
    g = {"TV-Mask": tv}
    for t in ("pixel", "2x2", "4x4"):
        g[f"TV-Mask {t}"] = [r for r in tv if r["method"] == f"tvmask_{t}"]
    g["Mask 4x4 (no TV)"] = [r for r in tv if r["method"] == "tvmask_4x4" and r["lam_tv"] == 0]
    g["L0 gate"] = [r for r in base if r["method"] == "L0_gate"]
    g["STG gate"] = [r for r in base if r["method"] == "STG_gate"]
    return g


def main():
    sel, base_recs = load_jobs("select"), load_jobs("baselines")
    raw = load_raw(); folds = make_folds(raw["time"])
    ses = {}
    for fid in range(len(folds)):
        D = prepare(raw, folds[fid]); va = D["fold"]["val"]
        c = np.load(OUT / "cache" / f"gauss_fold{fid}.npz")
        gf = GaussianFill.__new__(GaussianFill); gf.mu, gf.S = c["mu"], c["S"]
        tv = [r for r in sel if r["fold"] == fid]
        bs = [r for r in base_recs if r["fold"] == fid]
        for gname, cands in groups(tv, bs).items():
            best_auroc = max(r["val_auroc"] for r in cands)
            ok = [r for r in cands if r["val_auroc"] >= best_auroc - GUARD]
            top = max(ok, key=s_val)
            model = rebuild(top, D["H"], D["W"])
            imap = np.load(top["path"] + ".npy")
            _, _, pdel, pins = curves(model, D["X"][va], D["y"][va], imap, filler=gf, return_preds=True)
            se = block_bootstrap_se(pdel, pins, D["y"][va], block=120, reps=200)
            ses[f"{fid}|{gname}"] = {"se": se, "best_S": s_val(top),
                                     "best_cfg": f"{top['method']} sp={top['lam_sp']:g} tv={top['lam_tv']:g}"}
            print(f"fold {fid} {gname:<18} best S {s_val(top):+.3f}  SE {se:.3f}  ({ses[f'{fid}|{gname}']['best_cfg']})",
                  flush=True)
    (OUT / "rule_1se_ses.json").write_text(json.dumps(ses, indent=1))
    print(f"-> {OUT / 'rule_1se_ses.json'}")


if __name__ == "__main__":
    main()
