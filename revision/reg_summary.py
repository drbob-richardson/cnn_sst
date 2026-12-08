"""Summarise the BatchNorm/dropout study against PRECOMMIT_REG.md. Writes results/reg_report.txt.
Pure JSON + numpy (prepare() is used only to rebuild each fold's reference)."""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.reg_jobs import ARCH_SET, SEEDS  # noqa: E402

FOLDS = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def main():
    from revision.common import OUT, load_raw, make_folds, prepare, tau_at
    R, C = OUT / "jobs" / "reg", OUT / "jobs" / "cap"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    recs = [json.loads(q.read_text()) for q in R.glob("*.json")]
    p(f"REGULARISATION STUDY  ({len(recs)} of 504 cells)   pre-committed in PRECOMMIT_REG.md")
    p("")
    # ---- anchor: every reg_anchor cell vs its cap c16_32 counterpart
    diffs = []
    for r in recs:
        if r["arch"] != "reg_anchor":
            continue
        c = C / f"{r['method']}_c16_32_s{r['seed']}_f{r['fold']}_tv{r['lam_tv']:g}.json"
        if c.exists():
            c = json.loads(c.read_text())
            diffs.append(r["val_auroc"] == c["val_auroc"] and r["best_epoch"] == c["best_epoch"])
    p(f"ANCHOR: {sum(diffs)} of {len(diffs)} reg_anchor cells identical to the capacity sweep's c16_32 "
      f"-> {'PASS' if diffs and all(diffs) else 'FAIL or incomplete -- do not read the rest'}")
    p("")
    ung = {(r["arch"], r["seed"], r["fold"]): r for r in recs if r["method"] == "ungated"}
    picks = {}
    for a, s, f in itertools.product(ARCH_SET, SEEDS, FOLDS):
        c = [r for r in recs if r["method"] != "ungated" and (r["arch"], r["seed"], r["fold"]) == (a, s, f)]
        if len(c) < 6 or (a, s, f) not in ung:
            continue
        best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
        top = max(ok, key=sval)
        tied = [r for r in ok if sval(r) >= sval(top) - top["val_S_se"]]
        picks[(a, s, f)] = max(tied, key=lambda r: r["lam_tv"])

    def maps(a, s, f):
        g, u = picks[(a, s, f)], ung[(a, s, f)]
        tg = np.load(R / f"{g['method']}_{a}_s{s}_f{f}_tv{g['lam_tv']:g}_traj.npz")
        tu = np.load(R / f"ungated_{a}_s{s}_f{f}_tv0_traj.npz")
        e0, u0 = g["best_epoch"], u["best_epoch"]
        tau = tau_at("fixed40", e0, 40)
        return {"TV R0": np.load(R / f"{g['method']}_{a}_s{s}_f{f}_tv{g['lam_tv']:g}.npy"),
                "TV R2b": sig(tg["zmean"][e0], tau), "TV R2e": sig(tg["z"][:e0 + 1].mean(0), tau),
                "Sal R0": np.load(R / f"ungated_{a}_s{s}_f{f}_tv0_posthoc.npz")["saliency"],
                "Sal R2e": np.mean([std(x) for x in tu["sal"][:u0 + 1]], 0)}

    RD = ["TV R0", "TV R2b", "TV R2e", "Sal R0", "Sal R2e"]
    p(f"{'arm':<12}{'readout':<9}{'agree':>7}{'consF':>7}{'consF-lr':>9}{'consS':>7}"
      f"{'gAUC':>7}{'uAUC':>7}{'ep g/u':>9}{'|z|':>7}{'range':>8}  picks(seed0)")
    T = {}
    for a in ARCH_SET:
        full = [s for s in SEEDS if all((a, s, f) in picks for f in FOLDS)]
        if not full:
            p(f"{a:<12}incomplete"); continue
        M = {(s, f): maps(a, s, f) for s in full for f in FOLDS}
        gs = [picks[(a, s, f)] for s in full for f in FOLDS]; us = [ung[(a, s, f)] for s in full for f in FOLDS]
        for rd in RD:
            ag = st.mean(pear(M[(s, f)][rd], ref[f]) for s in full for f in FOLDS)
            cf = st.mean(cons([M[(s, f)][rd] for f in FOLDS]) for s in full)
            cz = st.mean(cons([M[(s, f)][rd] for f in FOLDS], za) for s in full)
            cs = st.mean(pear(M[(0, f)][rd], M[(1, f)][rd]) for f in FOLDS) if len(full) == 2 else float("nan")
            T[(a, rd)] = (ag, cf, cz, cs)
            extra = ""
            if rd == "TV R0":
                extra = (f"{st.mean(g['test_auroc'] for g in gs):>7.3f}{st.mean(u['test_auroc'] for u in us):>7.3f}"
                         f"{st.mean(g['best_epoch'] for g in gs):>5.1f}/{st.mean(u['best_epoch'] for u in us):<4.1f}"
                         f"{st.mean(g['z_absmean'] for g in gs):>6.3f}"
                         f"{st.mean(g['mask_max'] - g['mask_min'] for g in gs):>8.3f}  "
                         f"{[picks[(a, full[0], f)]['lam_tv'] for f in FOLDS]}")
                T[(a, "auc")] = st.mean(g["test_auroc"] for g in gs)
                T[(a, "ep")] = st.mean(g["best_epoch"] for g in gs)
                T[(a, "z")] = st.mean(g["z_absmean"] for g in gs)
            p(f"{a if rd == 'TV R0' else '':<12}{rd:<9}{ag:>7.3f}{cf:>7.3f}{cz:>9.3f}{cs:>7.3f}{extra}")
        p("")
    p("agree = Pearson vs ref_cont; consF = across-fold, consF-lr = across-fold with latitude profile removed;")
    p("consS = across-seed, same fold; gAUC/uAUC = gated/ungated test AUROC; ep = selected epoch; range = mask max-min.")
    p("")
    b = "reg_anchor"
    if (b, "TV R0") in T:
        p("PREDICTIONS, SCORED (vs reg_anchor)")
        for a in ARCH_SET[1:]:
            if (a, "TV R0") not in T:
                continue
            dtv = T[(a, "TV R0")][2] - T[(b, "TV R0")][2]; dsal = T[(a, "Sal R0")][2] - T[(b, "Sal R0")][2]
            p(f"  {a:<11} epoch {T[(b,'ep')]:.1f}->{T[(a,'ep')]:.1f}  |z| {T[(b,'z')]:.3f}->{T[(a,'z')]:.3f}  "
              f"AUROC {T[(a,'auc')]-T[(b,'auc')]:+.3f}  lat-rm cons gain: TV {dtv:+.3f}, saliency {dsal:+.3f}")
        p("  1: stronger dropout (hd05, sd01, sd03) -> later epoch, larger |z|; nodrop the opposite")
        p("  2: dropout's consistency gain for TV-Mask no larger than for saliency")
        p("  3: nobn collapses the mask or changes little")
        p("  4: |AUROC change| < 0.01 except possibly nobn")
        p("")
        p("ADOPTION RULE vs reg_anchor, single-run R0 (a: TV lat-rm cons +0.03; b: agree not -0.03;")
        p("c: AUROC not -0.01; d: TV-minus-saliency consistency gap does not widen)")
        for a in ARCH_SET[1:]:
            if (a, "TV R0") not in T:
                continue
            ta, tb = T[(a, "TV R0")], T[(b, "TV R0")]
            ga = ta[2] - T[(a, "Sal R0")][2]; gb = tb[2] - T[(b, "Sal R0")][2]
            ok = [ta[2] - tb[2] > 0.03, ta[0] - tb[0] >= -0.03, T[(a, "auc")] - T[(b, "auc")] >= -0.01, ga >= gb]
            p(f"  {a:<11} a {'PASS' if ok[0] else 'fail'}  b {'PASS' if ok[1] else 'fail'}  "
              f"c {'PASS' if ok[2] else 'fail'}  d {'PASS' if ok[3] else 'fail'} (gap {gb:+.3f}->{ga:+.3f})"
              f"  => {'ADOPTABLE (author decides)' if all(ok) else 'not adopted'}")
    (OUT / "reg_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'reg_report.txt'}")


if __name__ == "__main__":
    main()
