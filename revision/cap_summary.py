"""Summarise the capacity/activation sweep against PRECOMMIT_CAPACITY_ACT.md.

Applies the pre-committed 1-SE penalty selection per (architecture, seed, fold) from the saved
records (each gated job stored its own bootstrap SE of validation S), then scores the two
predictions. Writes revision/results/cap_report.txt. Pure JSON + numpy; no torch.
"""

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CAPACITY = ["linear", "d1_w4", "d1_w8", "d1_w16", "d2_w8", "d2_w16", "d2_w32", "c16_32"]
ACTS = ["c16_32", "c16_32_gelu", "c16_32_tanh"]
ALL = CAPACITY + ACTS[1:]
GUARD = 0.01
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sval(r):
    v = r["val_faith"]; return v["insertion_auc_norm"] - v["deletion_auc_norm"]


def main():
    from revision.common import OUT
    D = OUT / "jobs" / "cap"
    recs = [json.loads(q.read_text()) | {"_stem": q.stem} for q in D.glob("*.json")]
    p(f"CAPACITY / ACTIVATION SWEEP  ({len(recs)} of 840 cells)")
    p("Pre-committed in PRECOMMIT_CAPACITY_ACT.md. Selection: 1-SE rule per (arch, seed, fold).")
    p("")

    # -------------------------------------------------------------- exactness checks
    p("EXACTNESS CHECKS (same machine) against identical `arch`-study cells")
    for cap_arch, arch_arch in (("c16_32", "c16_32"), ("d1_w8", "c8")):
        a = [r for r in recs if r["arch"] == cap_arch and r["seed"] == 0 and r["fold"] == 0
             and r["method"] != "ungated" and r["lam_tv"] == 0.2]
        ref = OUT / "jobs" / "arch" / f"tvmask_4x4_{arch_arch}_fixed40_f0_sp0.1_tv0.2.json"
        if a and ref.exists():
            a, b = a[0], json.loads(ref.read_text())
            same = abs(a["val_auroc"] - b["val_auroc"]) < 1e-12 and abs(a["test_auroc"] - b["test_auroc"]) < 1e-12 \
                and a["best_epoch"] == b["best_epoch"]
            p(f"  {cap_arch:<8} vs arch/{arch_arch:<7} val {a['val_auroc']:.10f}/{b['val_auroc']:.10f} "
              f"epoch {a['best_epoch']}/{b['best_epoch']} -> {'IDENTICAL' if same else 'DIFFERS'}")
        else:
            p(f"  {cap_arch}: not available")
    p("")

    # -------------------------------------------------------------- 1-SE selection
    picks, ung = {}, {}
    for r in recs:
        if r["method"] == "ungated":
            ung[(r["arch"], r["seed"], r["fold"])] = r
    for a in ALL:
        for s in (0, 1):
            for f in range(6):
                c = [r for r in recs if r["arch"] == a and r["seed"] == s and r["fold"] == f
                     and r["method"] != "ungated"]
                if len(c) < 6:
                    continue
                best = max(r["val_auroc"] for r in c)
                ok = [r for r in c if r["val_auroc"] >= best - GUARD]
                top = max(ok, key=sval)
                tied = [r for r in ok if sval(r) >= sval(top) - top["val_S_se"]]
                picks[(a, s, f)] = max(tied, key=lambda r: r["lam_tv"])

    bad = [k for k, r in picks.items()
           if max((x for x in recs if x["method"] != "ungated" and (x["arch"], x["seed"], x["fold"]) == k),
                  key=sval)["val_S_se"] > 0.5]
    p(f"DEGENERATE-SE CHECK: {len(bad)} of {len(picks)} (arch, seed, fold) selections had a best-config")
    p("  bootstrap SE > 0.5 (near-chance model inflating normalized S), where the 1-SE rule ties every")
    p(f"  config and defaults to the largest lam_tv. Affected: {sorted(set(k[0] for k in bad)) or 'none'}")
    p("")

    # -------------------------------------------------------------- per-arch table
    p(f"{'arch':<13}{'params':>8}{'conv':>7}{'gAUC':>7}{'uAUC':>7}{'TVMask':>8}{'salien':>8}"
      f"{'IG':>7}{'diff':>8}{'wins':>7}{'p':>7}{'stabF':>7}{'stabS':>7}")
    p("-" * 104)
    T = {}
    for a in ALL:
        keys = [(a, s, f) for s in (0, 1) for f in range(6) if (a, s, f) in picks and (a, s, f) in ung]
        if len(keys) < 12:
            p(f"{a:<13}  (incomplete: {len(keys)}/12 cells)"); continue
        tv = [picks[k]["agree_cont"]["pearson"] for k in keys]
        sal = [ung[k]["posthoc"]["saliency"]["agree_cont"]["pearson"] for k in keys]
        ig = [ung[k]["posthoc"]["integrated_grad"]["agree_cont"]["pearson"] for k in keys]
        d = [x - y for x, y in zip(tv, sal)]
        try:
            pv = wilcoxon(d).pvalue
        except ValueError:
            pv = float("nan")
        m = {k: np.load(str(D / (picks[k]["_stem"] + ".npy"))).ravel() for k in keys}
        stabF = st.mean([float(np.corrcoef(m[(a, s, i)], m[(a, s, j)])[0, 1])
                         for s in (0, 1) for i in range(6) for j in range(i + 1, 6)])
        stabS = st.mean([float(np.corrcoef(m[(a, 0, f)], m[(a, 1, f)])[0, 1]) for f in range(6)])
        r0 = picks[keys[0]]
        T[a] = dict(params=r0["n_params"], conv=r0["n_conv_params"], tv=st.mean(tv), sal=st.mean(sal),
                    gap=st.mean(d), gauc=st.mean(picks[k]["test_auroc"] for k in keys),
                    uauc=st.mean(ung[k]["test_auroc"] for k in keys))
        p(f"{a:<13}{r0['n_params']:>8,}{r0['n_conv_params']:>7,}{T[a]['gauc']:>7.3f}{T[a]['uauc']:>7.3f}"
          f"{st.mean(tv):>8.3f}{st.mean(sal):>8.3f}{st.mean(ig):>7.3f}{st.mean(d):>+8.3f}"
          f"{sum(1 for x in d if x > 0):>4}/12{pv:>7.3f}{stabF:>7.3f}{stabS:>7.3f}")
    p("")
    p("gAUC = gated test AUROC at the 1-SE pick; uAUC = ungated; stabF = across-fold mask correlation;")
    p("stabS = across-seed mask correlation, same fold; p = Wilcoxon on the 12 paired diffs.")
    p("")

    # -------------------------------------------------------------- predictions
    capd = [a for a in CAPACITY if a in T]
    if len(capd) >= 4:
        par = [T[a]["params"] for a in capd]
        conv = [T[a]["conv"] for a in capd]
        rho, pr = spearmanr(par, [T[a]["gap"] for a in capd])
        rs, ps = spearmanr(par, [T[a]["sal"] for a in capd])
        rt, pt = spearmanr(par, [T[a]["tv"] for a in capd])
        rc, pc = spearmanr(conv, [T[a]["gap"] for a in capd])
        p("PREDICTION 1: the gap widens as capacity falls, i.e. Spearman(params, gap) < 0")
        p(f"  Spearman(params, gap)       = {rho:+.3f}  (p {pr:.3f})  -> "
          f"{'SUPPORTED' if rho < 0 and pr < 0.05 else 'direction right, not significant' if rho < 0 else 'NOT SUPPORTED'}")
        p(f"  Spearman(params, saliency)  = {rs:+.3f}  (p {ps:.3f})")
        p(f"  Spearman(params, TV-Mask)   = {rt:+.3f}  (p {pt:.3f})")
        p(f"  secondary, conv params only: Spearman(conv, gap) = {rc:+.3f} (p {pc:.3f})")
        p("")
    if all(a in T for a in ACTS):
        p("PREDICTION 2: smooth activations help saliency more than the mask (gap shrinks vs ReLU)")
        b = T["c16_32"]
        for a in ACTS[1:]:
            e = T[a]
            p(f"  {a:<13} gap {e['gap']:+.3f} vs ReLU {b['gap']:+.3f} | saliency {e['sal']-b['sal']:+.3f}, "
              f"mask {e['tv']-b['tv']:+.3f} -> "
              f"{'SUPPORTED' if e['gap'] < b['gap'] and (e['sal']-b['sal']) > (e['tv']-b['tv']) else 'NOT SUPPORTED'}")
        p("")
    (OUT / "cap_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'cap_report.txt'}")


if __name__ == "__main__":
    main()
