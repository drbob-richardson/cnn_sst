"""Final WeatherBench comparison for the revision: validation-selected methods scored on held-out test blocks.

Selection (validation fields only; rule fixed in revision/select_summary.py):
  per fold, keep configs within GUARD of the best validation AUROC, then maximize
  S_val = insertion_auc_norm - deletion_auc_norm (own model, conditional-Gaussian fill).
  - "TV-Mask"            : over all tilings x lam_sp x lam_tv (incl. the lam_tv extension)
  - "TV-Mask pixel/2x2/4x4": the same rule within each tiling (tiling comparison)
  - "Mask 4x4 (no TV)"   : the same rule over 4x4 configs with lam_tv = 0 (TV ablation)
  - "L0 gate", "STG gate": the same rule over their sparsity weight
  - attention and the ungated CNN (whose post-hoc maps are saliency / IG / gradient SHAP / Grad-CAM) are untuned.

Test metrics per fold (6 folds = six held-out 2-year blocks, the replicates):
  test AUROC; agreement (Pearson, Spearman, top-10% IoU) with the continuous and binary references;
  deletion / insertion AUC (skill-normalized); and the COARSENING CONTROL (D9): every map is averaged to 4x4
  tiles and re-scored on agreement and deletion/insertion with its own model.
Stability (R1.2c): mean pairwise correlation of each method's map across folds (temporal resamples), and of
the 4x4 TV-Mask across penalty configurations within a fold.

Paired comparisons against the selected TV-Mask use fold-level wins (k/6) and a two-sided Wilcoxon signed-rank
test (with n = 6 the smallest attainable p is 0.031).

Usage:  .venv/bin/python revision/analyze_wb.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT, agreement, coarsen, make_gate, load_raw, make_folds, prepare  # noqa: E402
from revision.faithfulness import GaussianFill, curves, summarize  # noqa: E402
from masking.wb_mask import GatedFlatCNN  # noqa: E402

GUARD = 0.01
POSTHOC = ["saliency", "integrated_grad", "gradient_shap", "grad_cam"]
METRICS = ["test_auroc", "pearson", "spearman", "iou10", "pearson_bin", "del_norm", "ins_norm", "S_test"]


def load_jobs(sub):
    recs = []
    for p in sorted((OUT / "jobs" / sub).glob("*.json")):
        r = json.loads(p.read_text()); r["path"] = str(p.with_suffix("")); recs.append(r)
    return recs


def s_val(r):
    vf = r["val_faith"]
    return vf["insertion_auc_norm"] - vf["deletion_auc_norm"]


def regularization_key(r):
    """Most-regularized ordering for the 1-SE tie-break: largest lam_tv, then largest tile, then largest lam_sp."""
    tile = {"tvmask_pixel": 1, "tvmask_2x2": 2, "tvmask_4x4": 4}.get(r["method"], 0)
    return (r["lam_tv"], tile, r["lam_sp"])


def select(recs, se=None):
    """Validation-only selection. se=None -> argmax rule; se given -> pre-committed 1-SE rule (revision/rule_1se.py)."""
    best = max(r["val_auroc"] for r in recs)
    ok = [r for r in recs if r["val_auroc"] >= best - GUARD]
    if se is None:
        return max(ok, key=s_val)
    thresh = max(s_val(r) for r in ok) - se
    return max([r for r in ok if s_val(r) >= thresh], key=regularization_key)


def rebuild(r, H, W):
    """Reload a fitted model. MaskGate temperature is not in the state dict, so restore it from the best epoch.

    Records written before 2026-11-20 carry no "arch"/"tau_sched"/"epochs" keys, so the defaults below
    reproduce them exactly: ARCHES["c16_32"] is GatedFlatCNN(H, W, gate) and tau_at("fixed40", ep, 40)
    is the old hard-coded 2.0 - 1.99 * ep / 39."""
    from revision.common import ARCHES, ARCH_DEFAULT, TAU_DEFAULT, tau_at
    gate = make_gate(r["method"], H, W, r["sp_norm"])
    model = ARCHES[r.get("arch", ARCH_DEFAULT)](H, W, gate)
    model.load_state_dict(torch.load(r["path"] + ".pt"))
    if hasattr(gate, "tau"):
        gate.tau = tau_at(r.get("tau_sched", TAU_DEFAULT), r["best_epoch"], r.get("epochs", 40))
    return model.eval()


def score(model, mp, D, gf, test_auroc):
    f = D["fold"]; te = f["test"]
    a, ab = agreement(mp, D["ref_cont"]), agreement(mp, D["ref_bin"])
    de, ins = curves(model, D["X"][te], D["y"][te], mp, filler=gf)
    s = summarize(de, ins)
    return {"test_auroc": test_auroc, "pearson": a["pearson"], "spearman": a["spearman"], "iou10": a["iou10"],
            "pearson_bin": ab["pearson"], "del_norm": s["deletion_auc_norm"], "ins_norm": s["insertion_auc_norm"],
            "S_test": s["insertion_auc_norm"] - s["deletion_auc_norm"], "del_curve": de, "ins_curve": ins}


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--rule", choices=["argmax", "1se"], default="argmax")
    args = ap.parse_args()
    tag = "" if args.rule == "argmax" else "_1se"
    ses = json.loads((OUT / "rule_1se_ses.json").read_text()) if args.rule == "1se" else {}
    sel_recs, base_recs = load_jobs("select"), load_jobs("baselines")
    raw = load_raw(); folds = make_folds(raw["time"])
    rows, maps, picks = [], {}, []
    for fid in range(len(folds)):
        D = prepare(raw, folds[fid]); H, W = D["H"], D["W"]
        c = np.load(OUT / "cache" / f"gauss_fold{fid}.npz"); gf = GaussianFill.__new__(GaussianFill); gf.mu, gf.S = c["mu"], c["S"]
        tv = [r for r in sel_recs if r["fold"] == fid]
        base = [r for r in base_recs if r["fold"] == fid]
        sef = lambda g: ses[f"{fid}|{g}"]["se"] if ses else None
        chosen = {"TV-Mask": select(tv, sef("TV-Mask"))}
        for t in ("pixel", "2x2", "4x4"):
            chosen[f"TV-Mask {t}"] = select([r for r in tv if r["method"] == f"tvmask_{t}"], sef(f"TV-Mask {t}"))
        chosen["Mask 4x4 (no TV)"] = select([r for r in tv if r["method"] == "tvmask_4x4" and r["lam_tv"] == 0],
                                            sef("Mask 4x4 (no TV)"))
        chosen["L0 gate"] = select([r for r in base if r["method"] == "L0_gate"], sef("L0 gate"))
        chosen["STG gate"] = select([r for r in base if r["method"] == "STG_gate"], sef("STG gate"))
        chosen["Attention"] = [r for r in base if r["method"] == "attention"][0]
        ung = [r for r in base if r["method"] == "ungated"][0]
        for nm, r in chosen.items():
            picks.append({"fold": fid, "method": nm, "config": f"{r['method']} sp={r['lam_sp']:g} tv={r['lam_tv']:g}"})
        entries = [(nm, r, np.load(r["path"] + ".npy")) for nm, r in chosen.items()]
        ph = np.load(ung["path"] + "_posthoc.npz")
        entries += [(p.replace("_", " ").title().replace("Shap", "SHAP").replace("Grad Cam", "Grad-CAM"), ung, ph[p])
                    for p in POSTHOC]
        for nm, r, mp in entries:
            model = rebuild(r, H, W)
            for variant, m in (("raw", mp), ("coarsened 4x4", coarsen(mp, 4))):
                if variant != "raw" and r["method"] == "tvmask_4x4":
                    sc = dict(rows[-1]); sc["variant"] = variant       # 4x4 masks are already tile-constant
                else:
                    sc = score(model, m, D, gf, r["test_auroc"])
                sc.update({"fold": fid, "method": nm, "variant": variant})
                rows.append(sc)
            maps.setdefault(nm, {})[fid] = mp
        print(f"fold {fid} scored", flush=True)
    df = pd.DataFrame(rows)
    curves_df = df[["fold", "method", "variant", "del_curve", "ins_curve"]]
    df = df.drop(columns=["del_curve", "ins_curve"])
    df.to_csv(OUT / f"wb_final{tag}_perfold.csv", index=False)
    pd.DataFrame(picks).to_csv(OUT / f"wb_final{tag}_picks.csv", index=False)
    np.savez(OUT / f"wb_final{tag}_curves.npz", **{f"{r.method}|{r.variant}|{r.fold}|{k}": getattr(r, k)
                                             for r in curves_df.itertuples() for k in ("del_curve", "ins_curve")})

    # ---- summary with fold-paired comparisons against the selected TV-Mask
    out = []
    for variant in ("raw", "coarsened 4x4"):
        ref = df[(df.method == "TV-Mask") & (df.variant == "raw")].set_index("fold")
        for nm, g in df[df.variant == variant].groupby("method", sort=False):
            g = g.set_index("fold").loc[ref.index]
            rec = {"variant": variant, "method": nm}
            for mtr in METRICS:
                rec[f"{mtr}_mean"], rec[f"{mtr}_sd"] = g[mtr].mean(), g[mtr].std()
            for mtr in ("pearson", "S_test"):
                d = ref[mtr] - g[mtr]
                rec[f"{mtr}_tvmask_wins"] = int((d > 0).sum())
                rec[f"{mtr}_p"] = float(wilcoxon(ref[mtr], g[mtr]).pvalue) if (d != 0).any() else np.nan
            out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(OUT / f"wb_final{tag}_summary.csv", index=False)

    # ---- stability across temporal resamples (folds) and across penalty configs
    stab = []
    for nm, fm in maps.items():
        ms = [np.abs(fm[f]).ravel() for f in sorted(fm)]
        cs = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(ms, 2)]
        stab.append({"method": nm, "across_folds_mean_corr": float(np.mean(cs)), "across_folds_min_corr": float(np.min(cs))})
    pen = []
    for fid in range(len(folds)):
        ms = [np.load(r["path"] + ".npy").ravel() for r in sel_recs
              if r["fold"] == fid and r["method"] == "tvmask_4x4" and r["lam_tv"] > 0]
        pen += [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(ms, 2)]
    stab.append({"method": "TV-Mask 4x4 across lam configs (lam_tv>0, within fold)",
                 "across_folds_mean_corr": float(np.mean(pen)), "across_folds_min_corr": float(np.min(pen))})
    pd.DataFrame(stab).to_csv(OUT / f"wb_final{tag}_stability.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["method", "test_auroc_mean", "pearson_mean", "pearson_sd", "pearson_tvmask_wins", "pearson_p",
            "spearman_mean", "iou10_mean", "pearson_bin_mean", "del_norm_mean", "ins_norm_mean", "S_test_mean",
            "S_test_sd", "S_test_tvmask_wins", "S_test_p"]
    for variant in ("raw", "coarsened 4x4"):
        print(f"\n=== {variant} maps (mean over 6 test blocks) ===")
        print(summ[summ.variant == variant][show].round(3).to_string(index=False))
    print("\n=== picks ===\n" + pd.DataFrame(picks).pivot(index="method", columns="fold", values="config").to_string())
    print("\n=== stability ===\n" + pd.DataFrame(stab).round(3).to_string(index=False))
    print(f"\n-> {OUT}/wb_final{tag}_*.csv  (rule: {args.rule})")


if __name__ == "__main__":
    main()
