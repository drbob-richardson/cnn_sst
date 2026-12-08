"""Summarize the revised simulation study (3 scenarios x 15 seeds), tuned on validation only.

Seeds regenerate the data here, so they are independent replicates: paired Wilcoxon against the
TV-Mask has a floor of p ~ 6e-5 at n = 15. Reports, per scenario: signal IoU and distractor IoU against
the known regions, test accuracy / F1, and how often the pre-committed 1-SE rule moved the pick away
from the validation argmax. For the redundant scenario it also reports dup_share, the fraction of mask
mass on the duplicate copy (0.5 = credit split evenly between the two equivalent supports).

Usage:  .venv/bin/python revision/sim_summary.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT  # noqa: E402

ORDER = ["TV-Mask pixel", "Mask pixel (no TV)", "TV-Mask 2x2", "Mask 2x2 (no TV)", "TV-Mask 4x4",
         "Mask 4x4 (no TV)", "L0 gate", "STG gate",
         "Attention", "Saliency", "Integrated Grad", "Gradient SHAP", "Grad-CAM", "Ungated CNN"]
REF = "TV-Mask pixel"


def main():
    rows = []
    for p in sorted((OUT / "sim").glob("*_s*.json")):
        if p.name.endswith("_maps.npz"):
            continue
        rows += json.loads(p.read_text())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sim_all.csv", index=False)
    pd.set_option("display.width", 220)
    for sc, g in df.groupby("scenario"):
        print(f"\n=== {sc} ({g.seed.nunique()} seeds) ===")
        ref = g[g.method == REF].set_index("seed")
        out = []
        for m in ORDER:
            s = g[g.method == m].set_index("seed")
            if s.empty:
                continue
            rec = {"method": m, "iou_signal": s.iou_signal.mean() if "iou_signal" in s else np.nan,
                   "sd": s.iou_signal.std() if "iou_signal" in s else np.nan,
                   "iou_distr": s.iou_distractor.mean() if "iou_distractor" in s else np.nan,
                   "acc": s.acc.mean(), "f1": s.f1.mean()}
            if m != REF and "iou_signal" in s and not ref.empty:
                common = ref.index.intersection(s.index)
                d = ref.loc[common].iou_signal - s.loc[common].iou_signal
                rec["ref_wins"] = int((d > 0).sum())
                rec["p_vs_ref"] = float(wilcoxon(ref.loc[common].iou_signal, s.loc[common].iou_signal).pvalue) \
                    if (d != 0).any() else np.nan
            if "dup_share" in s and s.dup_share.notna().any():
                rec["dup_share"] = s.dup_share.mean()
            if "n_tied" in s and s.n_tied.notna().any():
                rec["n_tied"] = s.n_tied.mean()
                rec["rule_moved"] = float(np.mean([str(a) != f"({b}, {c})" for a, b, c in
                                                   zip(s.argmax_cfg, s.lam_sp, s.lam_tv)]))
            out.append(rec)
        print(pd.DataFrame(out).round(3).to_string(index=False))
    print(f"\n(ref for paired tests = {REF}; n = 15 seeds)")
    print(f"-> {OUT / 'sim_all.csv'}")


if __name__ == "__main__":
    main()
