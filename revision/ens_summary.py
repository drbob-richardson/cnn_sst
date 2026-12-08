"""Summarise Study ENS against PRECOMMIT_ENS_EXT.md. Writes results/ens_report.txt.

Readouts R0 (current), R2a (EMA of z), R2b (running mean of z), R3 (smoothed-epoch), ensembles over
K in {1, 2, 5, 10} disjoint member groups (seed and subsample), and stability-selection frequency
maps (SS). Saliency receives the identical treatment. torch is imported only to read the exactness
anchor's saved logits.
"""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEEDS, SUBS, FOLDS = list(range(10)), list(range(100, 110)), range(6)
NOISE = 0.03
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def std(m):
    return (m - m.mean()) / (m.std() + 1e-30)


def za(m):
    return m - m.mean(1, keepdims=True)


def pear(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def cons(maps, f=lambda x: x):
    return float(np.mean([pear(f(a), f(b)) for a, b in itertools.combinations(maps, 2)]))


def smooth_argmax(v):
    v = np.asarray(v)
    s = np.array([v[max(0, i - 1):i + 2].mean() for i in range(len(v))])
    return int(np.argmax(s))


def tile_top(m, q=0.10):
    t = m.reshape(8, 4, 16, 4).mean((1, 3)); k = int(round(q * t.size))
    sel = np.zeros_like(t); sel.flat[np.argsort(t.ravel())[-k:]] = 1
    return sel


def main():
    import torch
    from revision.common import OUT, load_raw, make_folds, prepare
    E, B = OUT / "jobs" / "ens", OUT / "jobs" / "epoch"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    picks = {int(k): v for k, v in json.loads((OUT / "arch_tau_picks.json").read_text()).items()}

    M = {}                                   # (method, member, fold) -> dict of readout maps etc.
    for f, m in itertools.product(FOLDS, SEEDS + SUBS):
        g, u = E / f"tvmask_4x4_m{m}_f{f}", E / f"ungated_m{m}_f{f}"
        if not (g.with_suffix(".npz").exists() and u.with_suffix(".npz").exists()):
            continue
        a, b = np.load(g.with_suffix(".npz")), np.load(u.with_suffix(".npz"))
        e0, e3 = int(np.argmax(a["val"])), smooth_argmax(a["val"])
        u0, u3 = int(np.argmax(b["val"])), smooth_argmax(b["val"])
        M[("tv", m, f)] = {"R0": sig(a["z"][e0], a["tau"][e0]), "R2a": sig(a["ema"][e0], a["tau"][e0]),
                           "R2b": sig(a["mean"][e0], a["tau"][e0]), "R3": sig(a["z"][e3], a["tau"][e3]),
                           "auc0": float(a["test"][e0]), "auc3": float(a["test"][e3]), "ep0": e0, "ep3": e3,
                           "z0": a["z"][e0]}
        M[("sal", m, f)] = {"R0": b["sal"][u0], "R3": b["sal"][u3], "auc0": float(b["test"][u0]),
                            "auc3": float(b["test"][u3]), "ep0": u0, "ep3": u3}
    nf = sum(1 for k in M if k[0] == "tv")
    p(f"STUDY ENS  ({nf} of 120 member-fold pairs complete)")
    p("Pre-committed in PRECOMMIT_ENS_EXT.md before any cell ran.")
    p("")

    # ---------------------------------------------------------------- exactness anchor
    p("EXACTNESS ANCHOR: seed-0 full-data member vs the `epoch` study's baseline")
    ok = True
    for f in FOLDS:
        if ("tv", 0, f) not in M:
            p(f"  fold {f}: not yet available"); ok = False; continue
        zs = torch.load(B / f"tvmask_4x4_baseline_f{f}_tv{picks[f]:g}.pt", map_location="cpu")["gate.z"].numpy()
        dz = float(np.abs(M[("tv", 0, f)]["z0"] - zs).max())
        ss = np.load(B / f"ungated_baseline_f{f}_tv0_posthoc.npz")["saliency"]
        ds = float(np.abs(M[("sal", 0, f)]["R0"] - ss).max())
        p(f"  fold {f}: mask max|dz| = {dz:.2e}   saliency max|d| = {ds:.2e}")
        ok &= dz < 1e-6 and ds < 1e-6
    p("  -> " + ("PASS: every readout below starts from the saved baseline" if ok
                 else "FAIL or incomplete -- do not read the rest"))
    p("")

    def have(meth, members):
        return [m for m in members if all((meth, m, f) in M for f in FOLDS)]

    # ---------------------------------------------------------------- single-run readouts
    p("SINGLE-RUN READOUTS (mean over the 10 seed members; across-fold consistency per member)")
    p(f"{'':<10}{'readout':<8}{'agree':>8}{'cons raw':>10}{'cons lat-rm':>13}{'test AUROC':>12}{'epochs (member 0)':>22}")
    S = {}
    for meth, rds in (("tv", ("R0", "R2a", "R2b", "R3")), ("sal", ("R0", "R3"))):
        mem = have(meth, SEEDS)
        for r in rds:
            if not mem:
                continue
            ag = st.mean(pear(M[(meth, m, f)][r], ref[f]) for m in mem for f in FOLDS)
            cr = st.mean(cons([M[(meth, m, f)][r] for f in FOLDS]) for m in mem)
            cz = st.mean(cons([M[(meth, m, f)][r] for f in FOLDS], za) for m in mem)
            au = st.mean(M[(meth, m, f)]["auc3" if r == "R3" else "auc0"] for m in mem for f in FOLDS)
            eps = [M[(meth, mem[0], f)]["ep3" if r == "R3" else "ep0"] for f in FOLDS]
            S[(meth, r)] = (ag, cr, cz, au)
            p(f"{'TV-Mask' if meth == 'tv' else 'Saliency':<10}{r:<8}{ag:>8.3f}{cr:>10.3f}{cz:>13.3f}{au:>12.3f}{str(eps):>22}")
    p("")

    # ---------------------------------------------------------------- ensembles
    p("ENSEMBLES over disjoint member groups (standardised maps averaged); values are means over groups")
    p(f"{'':<10}{'set':<6}{'K':>3}{'groups':>8}{'agree':>8}{'cons raw':>10}{'cons lat-rm':>13}")
    EN = {}
    for meth, (sname, members) in itertools.product(("tv", "sal"), (("seed", SEEDS), ("sub", SUBS))):
        mem = have(meth, members)
        for K in (1, 2, 5, 10):
            groups = [mem[i:i + K] for i in range(0, len(mem) - K + 1, K)] if len(mem) >= K else []
            if not groups:
                continue
            ags, crs, czs = [], [], []
            for grp in groups:
                maps = [np.mean([std(M[(meth, m, f)]["R0"]) for m in grp], 0) for f in FOLDS]
                ags.append(st.mean(pear(mp, ref[f]) for mp, f in zip(maps, FOLDS)))
                crs.append(cons(maps)); czs.append(cons(maps, za))
            EN[(meth, sname, K)] = (st.mean(ags), st.mean(crs), st.mean(czs))
            p(f"{'TV-Mask' if meth == 'tv' else 'Saliency':<10}{sname:<6}{K:>3}{len(groups):>8}"
              f"{st.mean(ags):>8.3f}{st.mean(crs):>10.3f}{st.mean(czs):>13.3f}")
    p("")
    p("SPLIT-HALF RELIABILITY within a fold (mean of members 0-4 vs 5-9 of each set), mean over folds")
    for meth, (sname, members) in itertools.product(("tv", "sal"), (("seed", SEEDS), ("sub", SUBS))):
        mem = have(meth, members)
        if len(mem) == 10:
            r = st.mean(pear(np.mean([std(M[(meth, m, f)]["R0"]) for m in mem[:5]], 0),
                             np.mean([std(M[(meth, m, f)]["R0"]) for m in mem[5:]], 0)) for f in FOLDS)
            p(f"  {'TV-Mask' if meth == 'tv' else 'Saliency':<10}{sname:<6}{r:.3f}")
    p("")

    # ---------------------------------------------------------------- stability selection
    p("STABILITY SELECTION: share of the 10 subsample members selecting each tile (top 10% of tiles)")
    SSr = {}
    for meth in ("tv", "sal"):
        mem = have(meth, SUBS)
        if len(mem) < 10:
            continue
        freq = [np.kron(np.mean([tile_top(M[(meth, m, f)]["R0"]) for m in mem], 0), np.ones((4, 4))) for f in FOLDS]
        ag = st.mean(pear(fr, ref[f]) for fr, f in zip(freq, FOLDS))
        SSr[meth] = (ag, cons(freq), cons(freq, za))
        p(f"  {'TV-Mask' if meth == 'tv' else 'Saliency':<10} agree {ag:.3f}  cons raw {cons(freq):.3f}  cons lat-rm {cons(freq, za):.3f}")
    p("")

    # ---------------------------------------------------------------- predictions + adoption
    if ("tv", "seed", 1) in EN and ("tv", "seed", 10) in EN and ("sal", "seed", 10) in EN:
        g1 = EN[("tv", "seed", 1)][2] - EN[("sal", "seed", 1)][2]
        g10 = EN[("tv", "seed", 10)][2] - EN[("sal", "seed", 10)][2]
        p("PREDICTIONS, SCORED")
        p(f"  1. ensembling helps both, gap persists: TV-Mask lat-rm cons K=1 {EN[('tv','seed',1)][2]:.3f} -> K=10 "
          f"{EN[('tv','seed',10)][2]:.3f}; saliency {EN[('sal','seed',1)][2]:.3f} -> {EN[('sal','seed',10)][2]:.3f}; "
          f"gap {g1:+.3f} -> {g10:+.3f} -> {'SUPPORTED' if g10 < -NOISE else 'NOT SUPPORTED (gap closed or reversed)'}")
    if ("tv", "R0") in S:
        b = S[("tv", "R0")]
        for r in ("R2a", "R2b"):
            if ("tv", r) in S:
                d = S[("tv", r)]
                p(f"  2. {r}: cons lat-rm {d[2]-b[2]:+.3f}, agreement {d[0]-b[0]:+.3f} -> "
                  f"{'SUPPORTED' if d[2]-b[2] > 0 and abs(d[0]-b[0]) <= NOISE else 'NOT SUPPORTED'}")
        if ("tv", "R3") in S:
            d = S[("tv", "R3")]
            p(f"  3. R3 changes little: cons {d[2]-b[2]:+.3f}, agreement {d[0]-b[0]:+.3f} -> "
              f"{'SUPPORTED' if abs(d[2]-b[2]) <= NOISE and abs(d[0]-b[0]) <= NOISE else 'NOT SUPPORTED'}")
    if ("tv", "sub", 10) in EN and ("tv", "seed", 10) in EN:
        p(f"  4. (no prior) subsample vs seed ensemble at K=10, TV-Mask lat-rm cons: "
          f"{EN[('tv','sub',10)][2]:.3f} vs {EN[('tv','seed',10)][2]:.3f}")
    p("")
    if ("tv", "R0") in S:
        b, bs_ = S[("tv", "R0")], S.get(("sal", "R0"))
        p("ADOPTION RULE vs R0 (consistency +0.03 lat-rm, agreement not -0.03, AUROC not -0.01,")
        p("and always shown against saliency given the same treatment)")
        cands = [(r, S[("tv", r)], S.get(("sal", r))) for r in ("R2a", "R2b", "R3") if ("tv", r) in S]
        cands += [(f"E-{s}-10", (EN[("tv", s, 10)][0], EN[("tv", s, 10)][1], EN[("tv", s, 10)][2], b[3]),
                   (EN[("sal", s, 10)][0], EN[("sal", s, 10)][1], EN[("sal", s, 10)][2], bs_[3] if bs_ else 0))
                  for s in ("seed", "sub") if ("tv", s, 10) in EN and ("sal", s, 10) in EN]
        if "tv" in SSr and "sal" in SSr:
            cands.append(("SS", SSr["tv"] + (b[3],), SSr["sal"] + (bs_[3] if bs_ else 0,)))
        for name, d, sd in cands:
            ca, cb, cc = d[2] - b[2] > NOISE, d[0] - b[0] >= -NOISE, d[3] - b[3] >= -0.01
            vs = f" | same treatment for saliency: cons {sd[2]:.3f}, agree {sd[0]:.3f}" if sd else ""
            p(f"  {name:<10} cons {d[2]:.3f} ({'PASS' if ca else 'fail'})  agree {d[0]:.3f} ({'PASS' if cb else 'fail'})  "
              f"AUROC {d[3]:.3f} ({'PASS' if cc else 'fail'}) => {'ADOPTABLE' if ca and cb and cc else 'sensitivity only'}{vs}")
        p("")
        p("Ensemble AUROC is the single-member value (per-sample predictions were not saved; see the")
        p("amendment in PRECOMMIT_ENS_EXT.md). Adoption also requires the author's agreement.")
    (OUT / "ens_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'ens_report.txt'}")


if __name__ == "__main__":
    main()
