"""Diagnostic (no training): how much across-fold inconsistency comes from per-fold lambda_tv selection?

Reads saved fits only. Seeds 0-1: jobs/reg (reg_anchor, W=0) and jobs/warm/warm3; seeds 2-5: jobs/conf/warm{0,3}.
Reports, for every lambda_tv in the grid (none singled out), consistency/agreement/AUROC with lambda held
fixed across folds, next to the pre-committed 1-SE selection and saliency. Also splits the 1-SE maps'
fold-pair correlations by whether the two folds selected the same lambda.
Writes results/fixlam_report.txt.  DIAGNOSTIC ONLY -- not a method selection.
"""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.reg_jobs import TV_SET  # noqa: E402

SEEDS, FOLDS, ARMS = range(6), range(6), ("W0", "W3")
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def main():
    from revision.common import OUT, load_raw, make_folds, prepare, tau_at
    J = OUT / "jobs"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}

    def loc(arm, s):
        if s < 2:
            return (J / "reg", "reg_anchor") if arm == "W0" else (J / "warm" / "warm3", "c16_32")
        return J / "conf" / ("warm0" if arm == "W0" else "warm3"), "c16_32"

    R, M = {}, {}  # R[(arm,s,f,tv)] = record ; M[...] = {"R0","R2e"}
    for arm, s, f, tv in itertools.product(ARMS, SEEDS, FOLDS, TV_SET):
        d, a = loc(arm, s); stem = f"tvmask_4x4_{a}_s{s}_f{f}_tv{tv:g}"
        r = json.loads((d / f"{stem}.json").read_text()); R[(arm, s, f, tv)] = r
        e0 = r["best_epoch"]; tg = np.load(d / f"{stem}_traj.npz")
        M[(arm, s, f, tv)] = {"R0": np.load(d / f"{stem}.npy"),
                              "R2e": sig(tg["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40))}
    SEL = {}
    for arm, s, f in itertools.product(ARMS, SEEDS, FOLDS):
        c = [R[(arm, s, f, tv)] for tv in TV_SET]
        best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
        top = max(ok, key=sval)
        SEL[(arm, s, f)] = max([r for r in ok if sval(r) >= sval(top) - top["val_S_se"]], key=lambda r: r["lam_tv"])["lam_tv"]
    SAL = {}
    for s, f in itertools.product(SEEDS, FOLDS):
        d, a, sub = (J / "reg", "reg_anchor", "") if s < 2 else (J / "conf" / "ung", "c16_32", "")
        stem = f"ungated_{a}_s{s}_f{f}_tv0"; u = json.loads((d / f"{stem}.json").read_text())
        tu = np.load(d / f"{stem}_traj.npz")
        SAL[(s, f)] = {"R0": np.load(d / f"{stem}_posthoc.npz")["saliency"],
                       "R2e": np.mean([std(x) for x in tu["sal"][:u["best_epoch"] + 1]], 0), "auc": u["test_auroc"]}

    def row(get, auc=None):
        per = [cons([get(s, f) for f in FOLDS], za) for s in SEEDS]
        ag = st.mean(pear(get(s, f), ref[f]) for s in SEEDS for f in FOLDS)
        cs = st.mean(cons([get(s, f) for s in SEEDS]) for f in FOLDS)
        return st.mean(per), min(per), ag, cs, per

    hdr = f"{'config':<14}{'rd':<5}{'consF-lr':>9}{'min':>7}{'agree':>7}{'consS':>7}{'AUROC':>7}{'ep':>6}   per-seed consF-lr (s0..s5)"
    p("FIXED-LAMBDA DIAGNOSTIC  (seeds 0-5, 6 folds; no training; diagnostic only, not a selection)")
    for arm in ARMS:
        p(""); p(f"== arm {arm} (pen_warm = {0 if arm == 'W0' else 3}) =="); p(hdr)
        for rd in ("R0", "R2e"):
            m, mn, ag, cs, per = row(lambda s, f: M[(arm, s, f, SEL[(arm, s, f)])][rd])
            auc = st.mean(R[(arm, s, f, SEL[(arm, s, f)])]["test_auroc"] for s in SEEDS for f in FOLDS)
            ep = st.mean(R[(arm, s, f, SEL[(arm, s, f)])]["best_epoch"] for s in SEEDS for f in FOLDS)
            p(f"{'1-SE select':<14}{rd:<5}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}{auc:>7.3f}{ep:>6.1f}   {[round(v, 2) for v in per]}")
            for tv in TV_SET:
                m, mn, ag, cs, per = row(lambda s, f: M[(arm, s, f, tv)][rd])
                auc = st.mean(R[(arm, s, f, tv)]["test_auroc"] for s in SEEDS for f in FOLDS)
                ep = st.mean(R[(arm, s, f, tv)]["best_epoch"] for s in SEEDS for f in FOLDS)
                p(f"{'fixed ' + format(tv, 'g'):<14}{rd:<5}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}{auc:>7.3f}{ep:>6.1f}   {[round(v, 2) for v in per]}")
    p(""); p("== saliency (ungated) =="); p(hdr)
    for rd in ("R0", "R2e"):
        m, mn, ag, cs, per = row(lambda s, f: SAL[(s, f)][rd])
        auc = st.mean(SAL[(s, f)]["auc"] for s in SEEDS for f in FOLDS)
        p(f"{'saliency':<14}{rd:<5}{m:>9.3f}{mn:>7.3f}{ag:>7.3f}{cs:>7.3f}{auc:>7.3f}{'':>6}   {[round(v, 2) for v in per]}")

    p(""); p("== decomposition of 1-SE fold-pair correlations (lat-removed) ==")
    for arm, rd in itertools.product(ARMS, ("R0", "R2e")):
        same, diff = [], []
        for s in SEEDS:
            for f, g in itertools.combinations(FOLDS, 2):
                c = pear(za(M[(arm, s, f, SEL[(arm, s, f)])][rd]), za(M[(arm, s, g, SEL[(arm, s, g)])][rd]))
                (same if SEL[(arm, s, f)] == SEL[(arm, s, g)] else diff).append(c)
        p(f"  {arm} {rd}: same-lambda pairs {st.mean(same):.3f} (n={len(same)})   "
          f"different-lambda pairs {st.mean(diff):.3f} (n={len(diff)})")
    p(""); p("== within-fold sensitivity: mean corr between maps at different lambda, same seed & fold (lat-removed) ==")
    for arm, rd in itertools.product(ARMS, ("R0", "R2e")):
        v = [pear(za(M[(arm, s, f, a)][rd]), za(M[(arm, s, f, b)][rd]))
             for s, f in itertools.product(SEEDS, FOLDS) for a, b in itertools.combinations([0.2, 0.5, 1.0], 2)]
        p(f"  {arm} {rd}: among lambda in {{0.2,0.5,1}}: {st.mean(v):.3f}")
    p(""); p("selected lambda counts: " + "; ".join(
        f"{arm} " + str({tv: sum(SEL[(arm, s, f)] == tv for s in SEEDS for f in FOLDS) for tv in TV_SET}) for arm in ARMS))
    (OUT / "fixlam_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'fixlam_report.txt'}")


if __name__ == "__main__":
    main()
