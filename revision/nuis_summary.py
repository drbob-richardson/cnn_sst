"""Summarise the nuisance-integration exploration (nuis_jobs.py, ard_jobs.py). EXPLORATORY, Pacific.
Writes results/nuis_report.txt."""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.ens_summary import cons, pear, std, za  # noqa: E402

F, R6 = range(6), range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-np.clip(z / tau, -50, 50))), np.ones((4, 4)))


def main():
    from revision.common import OUT, load_raw, make_folds, prepare, tau_at
    J = OUT / "jobs"; N = J / "nuis"; A = J / "ard"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in F}

    def row(lab, get, auc=None, extra=""):
        per = [cons([get(r, f) for f in F], za) for r in R6]
        ag = st.mean(pear(get(r, f), ref[f]) for r in R6 for f in F)
        cs = st.mean(cons([get(r, f) for r in R6]) for f in F)
        a = f"{auc:>7.3f}" if auc is not None else " " * 7
        p(f"{lab:<30}{st.mean(per):>9.3f}{min(per):>7.3f}{ag:>7.3f}{cs:>7.3f}{a}  {extra}  {[round(v, 2) for v in per]}")

    p("INTEGRATING OUT THE CNN WEIGHTS  (EXPLORATORY; Pacific, lead 2, 6 replicates x 6 folds)")
    p("")
    p(f"{'readout':<30}{'consF-lr':>9}{'min':>7}{'agree':>7}{'consS':>7}{'AUROC':>7}")
    for arm in ("SG5", "LGV"):
        R = {(r, f): json.loads((N / f"{arm}_r{r}_f{f}.json").read_text()) for r, f in itertools.product(R6, F)}
        M0 = {k: np.load(N / f"{arm}_r{k[0]}_f{k[1]}.npy") for k in R}
        M2 = {}
        for k, rec in R.items():
            tg = np.load(N / f"{arm}_r{k[0]}_f{k[1]}_traj.npz"); e0 = rec["best_epoch"]
            M2[k] = sig(tg["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40))
        auc = st.mean(r["test_auroc"] for r in R.values())
        ex = (f"ep {st.mean(r['best_epoch'] for r in R.values()):.1f} |z| {st.mean(r['z_absmean'] for r in R.values()):.3f} "
              f"range {st.mean(r['mask_range'] for r in R.values()):.3f}")
        lab = {"SG5": "shared-gate K=5", "LGV": "Langevin K=1"}[arm]
        row(f"{lab} R0", lambda r, f: M0[(r, f)], auc, ex)
        row(f"{lab} R2e", lambda r, f: M2[(r, f)], auc)
    p("")
    # comparators: single runs (seeds 0-5) and post-hoc averages of 5 (leave-one-seed-out sets)
    def tvd(s):
        return (J / "reg", "reg_anchor") if s < 2 else (J / "conf" / "warm0", "c16_32")
    def sald(s):
        return (J / "reg", "reg_anchor") if s < 2 else (J / "conf" / "ung", "c16_32")
    T0, T2, S0, S2, TA = {}, {}, {}, {}, []
    for s, f in itertools.product(R6, F):
        d, a = tvd(s); stem = f"tvmask_4x4_{a}_s{s}_f{f}_tv0.2"; rec = json.loads((d / f"{stem}.json").read_text())
        T0[(s, f)] = np.load(d / f"{stem}.npy"); tg = np.load(d / f"{stem}_traj.npz"); e0 = rec["best_epoch"]
        T2[(s, f)] = sig(tg["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40)); TA.append(rec["test_auroc"])
        d, a = sald(s); stem = f"ungated_{a}_s{s}_f{f}_tv0"; u = json.loads((d / f"{stem}.json").read_text())
        S0[(s, f)] = np.load(d / f"{stem}_posthoc.npz")["saliency"]; tu = np.load(d / f"{stem}_traj.npz")
        S2[(s, f)] = np.mean([std(x) for x in tu["sal"][:u["best_epoch"] + 1]], 0)
    loo = lambda G: (lambda r, f: np.mean([std(G[(s, f)]) for s in R6 if s != r], 0))
    p("comparators (same folds; 'avg5' = post-hoc mean of 5 independent runs, leave-one-seed-out; replicates overlap)")
    row("TV fixed 0.2 single R0", lambda r, f: T0[(r, f)], st.mean(TA))
    row("TV fixed 0.2 single R2e", lambda r, f: T2[(r, f)])
    row("TV fixed 0.2 avg5 R0", loo(T0))
    row("TV fixed 0.2 avg5 R2e", loo(T2))
    row("saliency single R0", lambda r, f: S0[(r, f)])
    row("saliency single R2e", lambda r, f: S2[(r, f)])
    row("saliency avg5 R0", loo(S0))
    row("saliency avg5 R2e", loo(S2))
    p("")
    p("ARD on the ungated CNN's head (weights integrated out by Laplace; same checkpoints as saliency)")
    RA = {(s, f): json.loads((A / f"ard_s{s}_f{f}.json").read_text()) for s, f in itertools.product(R6, F)}
    MA = {(s, f): np.load(A / f"ard_s{s}_f{f}.npz") for s, f in itertools.product(R6, F)}
    for var in ("ARD", "ARDs"):
        rs = [RA[k][var] for k in RA]
        ex = (f"val {st.mean(r['val_auroc'] for r in rs):.3f} conv {st.mean(r['conv_last'] for r in rs):.3g} "
              f"pruned {st.mean(r['n_pruned'] for r in rs):.1f}/128")
        row(f"{var} single", lambda r, f: MA[(r, f)][var], st.mean(r["test_auroc"] for r in rs), ex)
        row(f"{var} avg5", loo({k: MA[k][var] for k in MA}))
    p(f"stage-1 (ungated) test AUROC {st.mean(RA[k]['stage1_test'] for k in RA):.3f}")
    (OUT / "nuis_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'nuis_report.txt'}")


if __name__ == "__main__":
    main()
