"""Summarise the EXPLORATORY two-stage study (ts_jobs.py). Writes results/ts_report.txt.

Rows for every (lam_sp, lam_tv) for S2 and J, a guard rule (most regularised config whose validation AUROC
is within 0.01 of the best, larger lam_tv first, then larger lam_sp), and reference rows on the same
seeds/folds: saliency from the SAME stage-1 checkpoints, and the current joint TV-Mask (W=0) at fixed
lam_tv = 0.2 and under 1-SE selection (R0 readout).
"""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, za  # noqa: E402
from revision.reg_jobs import TV_SET  # noqa: E402
from revision.ts_jobs import SEEDS, SP_SET, name  # noqa: E402

FOLDS = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def main():
    from revision.common import OUT, load_raw, make_folds, prepare
    J = OUT / "jobs"; T = J / "ts"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    R, M = {}, {}
    for s, f, sp, tv in itertools.product(SEEDS, FOLDS, SP_SET, TV_SET):
        n = name({"seed": s, "fold": f, "lam_sp": sp, "lam_tv": tv})
        R[(s, f, sp, tv)] = json.loads((T / f"{n}.json").read_text()); M[(s, f, sp, tv)] = np.load(T / f"{n}.npz")
    anchors = [R[k]["anchor_ok"] for k in R]
    p("TWO-STAGE TV-MASK  (EXPLORATORY; Pacific, seeds 0-5, 6 folds, lead 2)")
    p(f"stage-1 anchor (checkpoint reproduces saved val AUROC exactly): {sum(anchors)}/{len(anchors)}")
    p("")

    def row(get):
        per = [cons([get(s, f) for f in FOLDS], za) for s in SEEDS]
        return (st.mean(per), min(per), st.mean(pear(get(s, f), ref[f]) for s in SEEDS for f in FOLDS),
                st.mean(cons([get(s, f) for s in SEEDS]) for f in FOLDS), per)

    hdr = f"{'config':<22}{'consF-lr':>9}{'min':>7}{'agree':>7}{'consS':>7}{'AUROC':>7}{'|z|':>7}{'range':>7}{'Jep':>5}   per-seed consF-lr"
    for stg in ("S2", "J"):
        p(f"== {stg} ({'frozen CNN, z only' if stg == 'S2' else 'joint fine-tune from S2, BN stats frozen'}) =="); p(hdr)
        for sp, tv in itertools.product(SP_SET, TV_SET):
            m, mn, ag, cs, per = row(lambda s, f: M[(s, f, sp, tv)][stg])
            rs = [R[(s, f, sp, tv)][stg] for s in SEEDS for f in FOLDS]
            jep = st.mean(R[(s, f, sp, tv)]["J"]["best_epoch"] for s in SEEDS for f in FOLDS) if stg == "J" else float("nan")
            p(f"{'sp ' + format(sp, 'g') + ' tv ' + format(tv, 'g'):<22}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}"
              f"{st.mean(r['test_auroc'] for r in rs):>7.3f}{st.mean(r['z_absmean'] for r in rs):>7.3f}"
              f"{st.mean(r['mask_max'] - r['mask_min'] for r in rs):>7.3f}{jep:>5.1f}   {[round(v, 2) for v in per]}")
        pick = {}
        for s, f in itertools.product(SEEDS, FOLDS):
            cand = [(sp, tv) for sp, tv in itertools.product(SP_SET, TV_SET)]
            best = max(R[(s, f) + c][stg]["val_auroc"] for c in cand)
            ok = [c for c in cand if R[(s, f) + c][stg]["val_auroc"] >= best - GUARD]
            pick[(s, f)] = max(ok, key=lambda c: (c[1], c[0]))
        m, mn, ag, cs, per = row(lambda s, f: M[(s, f) + pick[(s, f)]][stg])
        auc = st.mean(R[(s, f) + pick[(s, f)]][stg]["test_auroc"] for s in SEEDS for f in FOLDS)
        p(f"{'guard rule':<22}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}{auc:>7.3f}{'':>19}   {[round(v, 2) for v in per]}")
        p(f"  guard picks: {dict((c, sum(v == c for v in pick.values())) for c in sorted(set(pick.values())))}")
        p("")
    conv = [R[k]["S2"]["z_step_last"] for k in R]
    p(f"S2 convergence: mean |dz| over the last epoch {st.mean(conv):.4f} (max {max(conv):.4f})")
    p("")
    # reference rows on the same seeds/folds
    sal = lambda s, f: np.load((J / "reg" / f"ungated_reg_anchor_s{s}_f{f}_tv0_posthoc.npz") if s < 2 else
                               (J / "conf" / "ung" / f"ungated_c16_32_s{s}_f{f}_tv0_posthoc.npz"))["saliency"]
    def tvdir(s):
        return (J / "reg", "reg_anchor") if s < 2 else (J / "conf" / "warm0", "c16_32")
    def tv_rec(s, f, tv):
        d, a = tvdir(s); return json.loads((d / f"tvmask_4x4_{a}_s{s}_f{f}_tv{tv:g}.json").read_text())
    def tv_map(s, f, tv):
        d, a = tvdir(s); return np.load(d / f"tvmask_4x4_{a}_s{s}_f{f}_tv{tv:g}.npy")
    sel = {}
    for s, f in itertools.product(SEEDS, FOLDS):
        c = [tv_rec(s, f, tv) for tv in TV_SET]
        best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
        top = max(ok, key=sval)
        sel[(s, f)] = max([r for r in ok if sval(r) >= sval(top) - top["val_S_se"]], key=lambda r: r["lam_tv"])["lam_tv"]
    p("== reference (same seeds and folds) =="); p(hdr)
    for lab, g in (("saliency (same CNN)", sal), ("joint TV fixed 0.2 R0", lambda s, f: tv_map(s, f, 0.2)),
                   ("joint TV 1-SE R0", lambda s, f: tv_map(s, f, sel[(s, f)]))):
        m, mn, ag, cs, per = row(g)
        p(f"{lab:<22}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}{'':>26}   {[round(v, 2) for v in per]}")
    s1 = st.mean(R[(s, f, SP_SET[0], TV_SET[0])]["stage1_test"] for s in SEEDS for f in FOLDS)
    p(f"stage-1 (ungated) test AUROC: {s1:.3f}")
    (OUT / "ts_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'ts_report.txt'}")


if __name__ == "__main__":
    main()
