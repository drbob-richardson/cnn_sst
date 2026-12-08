"""Seed-vs-fold variance decomposition of maps (no training). EXPLORATORY. Writes results/vardecomp_report.txt.

For a 6 seed x 6 fold grid of maps, each map is latitude-removed (za) and standardised. Per cell, the
variance across the 36 maps splits into between-fold (variation of the per-fold mean over seeds: data /
period) and within-fold between-seed (nuisance: initialisation and optimisation path). Summed over cells.
The between-fold share is corrected for the seed noise it contains (mean of 6 seeds still carries 1/6 of
the within variance). Also: consistency of the seed-averaged map across folds (what integrating out the
seed could at most give at K = 6).
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.ens_summary import cons, pear, std, za  # noqa: E402

S, F = range(6), range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-np.clip(z / tau, -50, 50))), np.ones((4, 4)))


def decompose(G):
    A = np.stack([[std(za(G[(s, f)])) for f in F] for s in S])        # seeds x folds x H x W
    fold_mean = A.mean(0)                                             # folds x H x W
    within = A.var(0, ddof=1).mean(0).sum()                           # seed variance within a fold
    between_raw = fold_mean.var(0, ddof=1).sum()
    between = max(0.0, between_raw - within / len(S))                 # remove seed noise in the fold means
    tot = between + within
    c1 = np.mean([cons([A[s, f] for f in F]) for s in S])
    c6 = cons([fold_mean[f] for f in F])
    return within / tot, between / tot, c1, c6


def main():
    from revision.common import OUT, tau_at
    J = OUT / "jobs"
    loc = {"pac": lambda s: (J / "reg", "reg_anchor") if s < 2 else (J / "conf" / "warm0", "c16_32"),
           "eu": lambda s: (J / "eu", "c16_32")}
    sal = {"pac": lambda s: (J / "reg", "reg_anchor") if s < 2 else (J / "conf" / "ung", "c16_32"),
           "eu": lambda s: (J / "eu", "c16_32")}
    p("SEED vs FOLD VARIANCE DECOMPOSITION (exploratory; maps lat-removed and standardised; 6 seeds x 6 folds)")
    p(f"{'region':<7}{'map':<22}{'seed share':>11}{'fold share':>11}{'consF single':>13}{'consF seed-avg(6)':>18}")
    for reg in ("pac", "eu"):
        G = {}
        for rd in ("R0", "R2e"):
            for s, f in itertools.product(S, F):
                d, a = loc[reg](s); stem = f"tvmask_4x4_{a}_s{s}_f{f}_tv0.2"
                if rd == "R0":
                    G[(s, f)] = np.load(d / f"{stem}.npy")
                else:
                    r = json.loads((d / f"{stem}.json").read_text()); tg = np.load(d / f"{stem}_traj.npz")
                    G[(s, f)] = sig(tg["z"][:r["best_epoch"] + 1].mean(0), tau_at("fixed40", r["best_epoch"], 40))
            w, b, c1, c6 = decompose(G)
            p(f"{reg:<7}{'TV fixed 0.2 ' + rd:<22}{w:>11.2f}{b:>11.2f}{c1:>13.3f}{c6:>18.3f}")
        for rd in ("R0", "R2e"):
            for s, f in itertools.product(S, F):
                d, a = sal[reg](s); stem = f"ungated_{a}_s{s}_f{f}_tv0"
                if rd == "R0":
                    G[(s, f)] = np.load(d / f"{stem}_posthoc.npz")["saliency"]
                else:
                    r = json.loads((d / f"{stem}.json").read_text()); tu = np.load(d / f"{stem}_traj.npz")
                    G[(s, f)] = np.mean([std(x) for x in tu["sal"][:r["best_epoch"] + 1]], 0)
            w, b, c1, c6 = decompose(G)
            p(f"{reg:<7}{'saliency ' + rd:<22}{w:>11.2f}{b:>11.2f}{c1:>13.3f}{c6:>18.3f}")
    p("")
    p("seed share = within-fold between-seed variance / total (nuisance); fold share = between-fold (data).")
    p("consF uses lat-removed maps (same as consF-lr elsewhere).")
    (OUT / "vardecomp_report.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
