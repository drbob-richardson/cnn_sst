"""Apply the validation-only selection rule to the `select` job grid (R1.3a).

Rule (fixed before looking at any results; reads VALIDATION fields only):
  1. Predictive guard: within a fold, keep configurations whose validation AUROC is within
     GUARD of that fold's best validation AUROC.
  2. Among those, pick the (tiling, lam_sp, lam_tv) with the largest validation faithfulness score
     S = insertion_auc_norm - deletion_auc_norm  (own model, conditional-Gaussian fill).
Selection is made per fold (nested: each fold's test block never informs its own choice). We also report a
single "consensus" configuration = the one with the best mean rank of S across folds, for the paper's
headline setting.

Usage:  .venv/bin/python revision/select_summary.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT  # noqa: E402

GUARD = 0.01
VAL_COLS = ["method", "fold", "lam_sp", "lam_tv", "val_auroc", "S_val"]


def load():
    rows = []
    for p in sorted((OUT / "jobs" / "select").glob("*.json")):
        r = json.loads(p.read_text())
        vf = r["val_faith"]
        rows.append({"method": r["method"], "fold": r["fold"], "lam_sp": r["lam_sp"], "lam_tv": r["lam_tv"],
                     "val_auroc": r["val_auroc"], "S_val": vf["insertion_auc_norm"] - vf["deletion_auc_norm"],
                     "val_del": vf["deletion_auc_norm"], "val_ins": vf["insertion_auc_norm"],
                     "val_agree": r["agree_cont"]["pearson"]})
    return pd.DataFrame(rows)


def main():
    df = load()
    print(f"{len(df)} completed selection fits over folds {sorted(df.fold.unique())}")
    picks = []
    for f, g in df.groupby("fold"):
        ok = g[g.val_auroc >= g.val_auroc.max() - GUARD]
        picks.append(ok.sort_values("S_val", ascending=False).iloc[0])
    picks = pd.DataFrame(picks)
    print("\nPer-fold selection (validation only):")
    print(picks[VAL_COLS + ["val_agree"]].to_string(index=False))
    df["rank"] = df.groupby("fold").S_val.rank(ascending=False)
    cons = (df.groupby(["method", "lam_sp", "lam_tv"])
              .agg(mean_rank=("rank", "mean"), S_val=("S_val", "mean"), val_auroc=("val_auroc", "mean"),
                   val_agree=("val_agree", "mean"), n=("fold", "size"))
              .sort_values("mean_rank"))
    print("\nConsensus ranking (mean validation rank across folds), top 10:")
    print(cons.head(10).to_string())
    picks.to_csv(OUT / "select_per_fold.csv", index=False); cons.to_csv(OUT / "select_consensus.csv")
    print(f"\n-> {OUT / 'select_per_fold.csv'}, {OUT / 'select_consensus.csv'}")


if __name__ == "__main__":
    main()
