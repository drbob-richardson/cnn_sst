"""Summarise the epoch-rule / temperature study and score its pre-committed predictions.

Writes a plain-text report to revision/results/epoch_report.txt so the result is readable without
rerunning anything. Judged against revision/PRECOMMIT_EPOCH_TAU2.md:

  prediction 1  epoch_1se improves agreement and stability
  prediction 2  tau_hi / tau_long do nothing beyond noise (6-fold mean noise ~0.03)
  prediction 3  epoch_final approximates the submitted (B1-buggy) numbers

  adoption rule a validation-tied agreement improves
                b no material test-AUROC loss
                c across-fold stability equal or better
  All three must hold, or `baseline` stays and this is a sensitivity analysis.

Usage: ~/nnexp_venv/bin/python3 revision/epoch_summary.py
"""

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARMS = ["baseline", "epoch_1se", "epoch_final", "wd", "tau_hi", "tau_long"]
NOISE_6FOLD = 0.03          # SE of a 6-fold mean given ~0.08 single-cell seed noise
AUROC_TOL = 0.01            # "material" AUROC loss, same guard the selection rule uses
out = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


def main():
    from revision.common import OUT
    D = OUT / "jobs" / "epoch"
    recs = [json.loads(q.read_text()) for q in D.glob("*.json")]
    if not recs:
        raise SystemExit("no cells in jobs/epoch")
    p(f"EPOCH-RULE / TEMPERATURE STUDY   ({len(recs)} of 72 cells)")
    p("Design and predictions pre-committed in PRECOMMIT_EPOCH_TAU2.md before any cell ran.")
    p("")

    def cell(arm, fold, meth):
        m = [r for r in recs if r["arm"] == arm and r["fold"] == fold and r["method"] == meth]
        return m[0] if m else None

    # ---------------------------------------------------------------- exactness control
    p("EXACTNESS CONTROL (same machine): baseline arm vs the identical `arch` cell")
    a = cell("baseline", 0, "tvmask_4x4")
    ref = OUT / "jobs" / "arch" / "tvmask_4x4_c16_32_fixed40_f0_sp0.1_tv0.5.json"
    if a and ref.exists():
        b = json.loads(ref.read_text())
        same = all(abs(a[k] - b[k]) < 1e-12 for k in ("val_auroc", "test_auroc")) \
            and a["best_epoch"] == b["best_epoch"]
        p(f"  val {a['val_auroc']:.12f} vs {b['val_auroc']:.12f}")
        p(f"  test {a['test_auroc']:.12f} vs {b['test_auroc']:.12f}")
        p(f"  epoch {a['best_epoch']} vs {b['best_epoch']}")
        p(f"  -> {'IDENTICAL: the code changes are behaviour-preserving' if same else 'DIFFERS -- investigate before reading anything else'}")
    else:
        p("  (not available yet)")
    p("")

    # ---------------------------------------------------------------- per-arm table
    p(f"{'arm':<12}{'epoch':>18}{'tau':>7}{'binar':>7}{'valAUC':>8}{'testAUC':>9}"
      f"{'TVMask':>8}{'salien':>8}{'diff':>8}{'wins':>6}{'stab':>7}")
    p("-" * 106)
    tab = {}
    for arm in ARMS:
        tv = [cell(arm, f, "tvmask_4x4") for f in range(6)]
        ug = [cell(arm, f, "ungated") for f in range(6)]
        if any(x is None for x in tv + ug):
            p(f"{arm:<12}  (incomplete: {sum(x is not None for x in tv)}/6 tvmask, "
              f"{sum(x is not None for x in ug)}/6 ungated)")
            continue
        ptv = [x["agree_cont"]["pearson"] for x in tv]
        psal = [x["posthoc"]["saliency"]["agree_cont"]["pearson"] for x in ug]
        d = [x - y for x, y in zip(ptv, psal)]
        maps = [np.load(str(OUT / "jobs" / "epoch" /
                            f"tvmask_4x4_{arm}_f{f}_tv{tv[f]['lam_tv']:g}.npy")).ravel() for f in range(6)]
        stab = st.mean([float(np.corrcoef(maps[i], maps[j])[0, 1])
                        for i in range(6) for j in range(i + 1, 6)])
        tab[arm] = dict(tv=ptv, sal=psal, diff=d, auroc=[x["test_auroc"] for x in tv], stab=stab,
                        iou=[x["agree_cont"]["iou10"] for x in tv],
                        sal_iou=[x["posthoc"]["saliency"]["agree_cont"]["iou10"] for x in ug])
        p(f"{arm:<12}{str([x['best_epoch'] for x in tv]):>18}"
          f"{st.mean(x['tau_at_best'] for x in tv):>7.2f}"
          f"{st.mean(x['binariness'] for x in tv):>7.3f}"
          f"{st.mean(x['val_auroc'] for x in tv):>8.3f}"
          f"{st.mean(x['test_auroc'] for x in tv):>9.3f}"
          f"{st.mean(ptv):>8.3f}{st.mean(psal):>8.3f}{st.mean(d):>+8.3f}"
          f"{sum(1 for x in d if x > 0):>4}/6{stab:>7.3f}")
    p("")
    for arm in tab:
        p(f"  {arm:<12} per-fold TV-Mask agreement {[round(x,3) for x in tab[arm]['tv']]}")
    p("")

    # ---------------------------------------------------------------- predictions scored
    if "baseline" in tab:
        base = tab["baseline"]
        p("PREDICTIONS, SCORED")
        if "epoch_1se" in tab:
            e = tab["epoch_1se"]
            da = st.mean(e["tv"]) - st.mean(base["tv"])
            ds = e["stab"] - base["stab"]
            p(f"  1. epoch_1se helps: agreement {da:+.3f} (noise ~{NOISE_6FOLD}), "
              f"stability {ds:+.3f} -> "
              f"{'SUPPORTED' if da > NOISE_6FOLD and ds >= 0 else 'NOT SUPPORTED'}")
        for arm in ("tau_hi", "tau_long"):
            if arm in tab:
                ref_arm = tab.get("epoch_1se", base)
                da = st.mean(tab[arm]["tv"]) - st.mean(ref_arm["tv"])
                p(f"  2. {arm} does nothing: agreement {da:+.3f} vs epoch_1se -> "
                  f"{'SUPPORTED (within noise)' if abs(da) <= NOISE_6FOLD else 'NOT SUPPORTED -- temperature DOES matter, re-examine R1.2b'}")
        if "epoch_final" in tab:
            p(f"  3. epoch_final ~ submitted: agreement {st.mean(tab['epoch_final']['tv']):.3f}, "
              f"binariness {st.mean([c['binariness'] for c in [cell('epoch_final', f, 'tvmask_4x4') for f in range(6)] if c]):.3f} "
              f"(submitted read the mask at tau=0.01, so near-binary is expected here)")
        p("")

        # ------------------------------------------------------------ adoption rule
        p("ADOPTION RULE (all three required, else baseline stays)")
        for arm in ARMS[1:]:
            if arm not in tab:
                continue
            e = tab[arm]
            ca = st.mean(e["tv"]) - st.mean(base["tv"]) > NOISE_6FOLD
            cb = st.mean(e["auroc"]) >= st.mean(base["auroc"]) - AUROC_TOL
            cc = e["stab"] >= base["stab"]
            p(f"  {arm:<12} (a) agreement {'PASS' if ca else 'fail'}"
              f"  (b) AUROC {'PASS' if cb else 'fail'} ({st.mean(e['auroc']):.3f} vs {st.mean(base['auroc']):.3f})"
              f"  (c) stability {'PASS' if cc else 'fail'} ({e['stab']:.3f} vs {base['stab']:.3f})"
              f"   => {'ADOPTABLE' if (ca and cb and cc) else 'sensitivity analysis only'}")
        p("")
        p("NOTE: adoption also requires the author's agreement; this script only applies the")
        p("pre-committed criteria. Any adopted change is disclosed in the response letter.")

    (OUT / "epoch_report.txt").write_text("\n".join(out) + "\n")
    print(f"\n-> {OUT / 'epoch_report.txt'}")


if __name__ == "__main__":
    main()
