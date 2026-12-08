"""Score the lead-3 confirmation against PRECOMMIT_NUIS.md Part B. Writes results/nconf_report.txt.
Usage: python3 revision/nconf_summary.py --arms SG5,LGV,ARD"""

import argparse
import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.nconf_jobs import REGIONS, REPS, data  # noqa: E402

F = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-np.clip(z / tau, -50, 50))), np.ones((4, 4)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", default=""); args = ap.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    from revision.common import OUT, tau_at
    C = OUT / "jobs" / "nconf"
    ref = {(g, f): data(g, f)["ref_cont"] for g in REGIONS for f in F}
    rec = lambda k, g, r, f: json.loads((C / f"{k}_{g}_r{r}_f{f}.json").read_text())
    M = {}
    for k in ["single"] + [a for a in arms if a in ("SG5", "LGV")]:
        for g, r, f in itertools.product(REGIONS, REPS, F):
            stem = C / f"{k}_{g}_r{r}_f{f}"; e0 = rec(k, g, r, f)["best_epoch"]
            M[(k, "R0", g, r, f)] = np.load(f"{stem}.npy")
            M[(k, "R2e", g, r, f)] = sig(np.load(f"{stem}_traj.npz")["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40))
    for g, r, f in itertools.product(REGIONS, REPS, F):
        stem = C / f"ung_{g}_r{r}_f{f}"; e0 = rec("ung", g, r, f)["best_epoch"]
        M[("sal", "R0", g, r, f)] = np.load(f"{stem}_posthoc.npz")["saliency"]
        M[("sal", "R2e", g, r, f)] = np.mean([std(x) for x in np.load(f"{stem}_traj.npz")["sal"][:e0 + 1]], 0)
        if "ARD" in arms:
            M[("ARD", "R0", g, r, f)] = np.load(C / f"ARD_{g}_r{r}_f{f}.npy")
    for g, r, f in itertools.product(REGIONS, REPS, F):
        for rd in ("R0", "R2e"):
            M[("avg5", rd, g, r, f)] = np.mean([std(M[("single", rd, g, s, f)]) for s in REPS if s != r], 0)

    U = list(itertools.product(REGIONS, REPS))
    cF = lambda k, rd, g, r: cons([M[(k, rd, g, r, f)] for f in F], za)
    ag = lambda k, rd, g, r: st.mean(pear(M[(k, rd, g, r, f)], ref[(g, f)]) for f in F)
    auc = lambda k, g, r: st.mean(rec(k, g, r, f)["test_auroc"] for f in F)

    p("LEAD-3 CONFIRMATION, NUISANCE INTEGRATION   pre-committed in PRECOMMIT_NUIS.md (Part B)")
    p(f"arms confirmed here: {arms}")
    p("")
    p(f"{'map':<10}{'rd':<5}" + "".join(f"{g + ' consF':>11}{g + ' agree':>11}" for g in REGIONS))
    for k in ["single", "avg5", "sal"] + [a for a in ("SG5", "LGV", "ARD") if a in arms]:
        for rd in (("R0",) if k == "ARD" else ("R0", "R2e")):
            p(f"{k:<10}{rd:<5}" + "".join(f"{st.mean(cF(k, rd, g, r) for r in REPS):>11.3f}"
                                         f"{st.mean(ag(k, rd, g, r) for r in REPS):>11.3f}" for g in REGIONS))
    p("test AUROC: " + "  ".join(f"{k} {st.mean(auc(k, g, r) for g, r in U):.3f}"
                                 for k in ["single", "ung"] + [a for a in ("SG5", "LGV", "ARD") if a in arms]))
    p("")
    p("PRIMARY TESTS (R0; 12 units = region x replicate)")
    for arm, comp, aucref in (("SG5", "avg5", "single"), ("LGV", "single", "single"), ("ARD", "sal", None)):
        if arm not in arms:
            continue
        for rd in (("R0", "R2e") if arm != "ARD" else ("R0",)):
            d = [cF(arm, rd, g, r) - cF(comp, rd, g, r) for g, r in U]
            da = st.mean(ag(arm, rd, g, r) - ag(comp, rd, g, r) for g, r in U)
            ok = st.mean(d) > 0.03 and sum(v > 0 for v in d) >= 8
            if arm == "ARD":
                ok &= da > 0; extra = f"agreement diff {da:+.3f} (need > 0)"
            else:
                dau = st.mean(auc(arm, g, r) - auc(aucref, g, r) for g, r in U)
                ok &= da > -0.02 and dau > -0.01
                extra = f"agreement diff {da:+.3f} (need > -0.02), AUROC diff {dau:+.3f} (need > -0.01)"
            tag = "PRIMARY" if rd == "R0" else "secondary"
            p(f"  {arm} vs {comp} [{rd}, {tag}]: d {[round(v, 3) for v in d]}")
            p(f"      mean {st.mean(d):+.3f} (need > 0.03), positive {sum(v > 0 for v in d)}/12 (need >= 8), {extra}"
              f"  => {'PASS' if ok else 'FAIL'}")
    (OUT / "nconf_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'nconf_report.txt'}")


if __name__ == "__main__":
    main()
