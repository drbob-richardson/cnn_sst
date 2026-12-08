"""Summarise the penalty warm-up study against PRECOMMIT_WARM.md. Writes results/warm_report.txt.
Baseline and saliency = reg_anchor cells of the BatchNorm/dropout study (same network, same seeds)."""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.warm_jobs import WARM, SEEDS  # noqa: E402

FOLDS = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def main():
    from revision.common import OUT, load_raw, make_folds, prepare, tau_at
    R, W = OUT / "jobs" / "reg", OUT / "jobs" / "warm"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    p("PENALTY WARM-UP STUDY   pre-committed in PRECOMMIT_WARM.md")
    anc = OUT / "warm_anchor.log"
    p("ANCHOR (pen_warm=0 vs cap cell): " + (anc.read_text().strip().splitlines()[0] if anc.exists() else "log missing"))
    p("")
    arms = {"base (W=0)": (R, "reg_anchor")} | {f"W={w:g}": (W / f"warm{w:g}", "c16_32") for w in WARM}
    ung = {(s, f): json.loads((R / f"ungated_reg_anchor_s{s}_f{f}_tv0.json").read_text())
           for s, f in itertools.product(SEEDS, FOLDS) if (R / f"ungated_reg_anchor_s{s}_f{f}_tv0.json").exists()}
    T = {}
    p(f"{'arm':<12}{'readout':<9}{'agree':>7}{'consF':>7}{'consF-lr':>9}{'consS':>7}"
      f"{'gAUC':>7}{'ep':>6}{'|z|':>7}{'range':>8}{'pen@ep':>8}  picks seed0 / seed1")
    for arm, (d, a) in arms.items():
        picks = {}
        for s, f in itertools.product(SEEDS, FOLDS):
            c = [json.loads(q.read_text()) for q in d.glob(f"tvmask_4x4_{a}_s{s}_f{f}_tv*.json")]
            if len(c) < 6:
                continue
            best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
            top = max(ok, key=sval)
            tied = [r for r in ok if sval(r) >= sval(top) - top["val_S_se"]]
            picks[(s, f)] = max(tied, key=lambda r: r["lam_tv"])
        if len(picks) < 12 or len(ung) < 12:
            p(f"{arm:<12}incomplete ({len(picks)}/12 selections, {len(ung)}/12 saliency)"); continue
        M = {}
        for (s, f), g in picks.items():
            e0 = g["best_epoch"]; tau = tau_at("fixed40", e0, 40); stem = f"tvmask_4x4_{a}_s{s}_f{f}_tv{g['lam_tv']:g}"
            tg = np.load(d / f"{stem}_traj.npz"); tu = np.load(R / f"ungated_reg_anchor_s{s}_f{f}_tv0_traj.npz")
            u0 = ung[(s, f)]["best_epoch"]
            M[(s, f)] = {"TV R0": np.load(d / f"{stem}.npy"), "TV R2b": sig(tg["zmean"][e0], tau),
                         "TV R2e": sig(tg["z"][:e0 + 1].mean(0), tau),
                         "Sal R0": np.load(R / f"ungated_reg_anchor_s{s}_f{f}_tv0_posthoc.npz")["saliency"],
                         "Sal R2e": np.mean([std(x) for x in tu["sal"][:u0 + 1]], 0)}
        gs = list(picks.values())
        wv = 0.0 if arm.startswith("base") else float(arm.split("=")[1])
        penf = st.mean(1.0 if wv == 0 else min(1.0, (g["best_epoch"] + 1) / wv) for g in gs)
        for rd in ["TV R0", "TV R2b", "TV R2e"] + (["Sal R0", "Sal R2e"] if arm.startswith("base") else []):
            ag = st.mean(pear(M[(s, f)][rd], ref[f]) for s in SEEDS for f in FOLDS)
            cf = st.mean(cons([M[(s, f)][rd] for f in FOLDS]) for s in SEEDS)
            cz = st.mean(cons([M[(s, f)][rd] for f in FOLDS], za) for s in SEEDS)
            cs = st.mean(pear(M[(0, f)][rd], M[(1, f)][rd]) for f in FOLDS)
            T[(arm, rd)] = (ag, cf, cz, cs)
            extra = ""
            if rd == "TV R0":
                T[(arm, "auc")] = st.mean(g["test_auroc"] for g in gs)
                T[(arm, "z")] = st.mean(g["z_absmean"] for g in gs)
                T[(arm, "rng")] = st.mean(g["mask_max"] - g["mask_min"] for g in gs)
                extra = (f"{T[(arm,'auc')]:>7.3f}{st.mean(g['best_epoch'] for g in gs):>6.1f}{T[(arm,'z')]:>7.3f}"
                         f"{T[(arm,'rng')]:>8.3f}{penf:>8.2f}  {[picks[(0, f)]['lam_tv'] for f in FOLDS]} / "
                         f"{[picks[(1, f)]['lam_tv'] for f in FOLDS]}")
            p(f"{arm if rd == 'TV R0' else '':<12}{rd:<9}{ag:>7.3f}{cf:>7.3f}{cz:>9.3f}{cs:>7.3f}{extra}")
        p("")
    p("pen@ep = mean penalty factor in force at the end of the selected epoch. Saliency is shared by all arms.")
    p("")
    b = "base (W=0)"
    if (b, "TV R0") in T:
        p("PREDICTIONS / ADOPTION (vs base, single-run R0; a: lat-rm cons +0.03; b: agree not -0.03; c: AUROC not -0.01)")
        for w in WARM:
            a = f"W={w:g}"
            if (a, "TV R0") not in T:
                continue
            ta, tb = T[(a, "TV R0")], T[(b, "TV R0")]
            ok = [ta[2] - tb[2] > 0.03, ta[0] - tb[0] >= -0.03, T[(a, "auc")] - T[(b, "auc")] >= -0.01]
            p(f"  {a:<6} agree {ta[0]-tb[0]:+.3f}  lat-rm cons {ta[2]-tb[2]:+.3f}  across-seed {ta[3]-tb[3]:+.3f}  "
              f"AUROC {T[(a,'auc')]-T[(b,'auc')]:+.3f}  |z| {T[(b,'z')]:.3f}->{T[(a,'z')]:.3f}  "
              f"range {T[(b,'rng')]:.3f}->{T[(a,'rng')]:.3f}  => {'ADOPTABLE (author decides)' if all(ok) else 'not adopted'}")
        p("  predictions: 1 W=1 within noise; 2 W=3,10 raise |z| and range; 3 W=3,10 cons not > +0.03 and agreement falls;"
          " 4 |AUROC change| < 0.01")
    (OUT / "warm_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'warm_report.txt'}")


if __name__ == "__main__":
    main()
