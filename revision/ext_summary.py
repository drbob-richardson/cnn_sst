"""Summarise Study EXT against PRECOMMIT_ENS_EXT.md (prediction 5). Writes results/ext_report.txt.

Compares each extended-data fit (1979-2021 training) with the SAME seed on the original data:
  seed 0 -> the `epoch` study's baseline cells (and mask_mechanism.json for gradient coherence)
  seed 1 -> Study ENS member 1 (full data), R0 readout
Primary scoring reference = each fold's ORIGINAL reference. torch only reads saved logits.
"""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FOLDS = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def pear(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def za(m):
    return m - m.mean(1, keepdims=True)


def cons(maps, f=lambda x: x):
    return float(np.mean([pear(f(a), f(b)) for a, b in itertools.combinations(maps, 2)]))


def main():
    import torch
    from revision.common import OUT, load_raw, make_folds, prepare
    X, B, E = OUT / "jobs" / "ext", OUT / "jobs" / "epoch", OUT / "jobs" / "ens"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    picks = {int(k): v for k, v in json.loads((OUT / "arch_tau_picks.json").read_text()).items()}
    mech = json.loads((OUT / "mask_mechanism.json").read_text())

    def orig(seed, f):
        """Original-data counterpart: (mask map, z, best epoch, test AUROC, saliency map, coherence)."""
        if seed == 0:
            g = json.loads((B / f"tvmask_4x4_baseline_f{f}_tv{picks[f]:g}.json").read_text())
            mp = np.load(B / f"tvmask_4x4_baseline_f{f}_tv{picks[f]:g}.npy")
            z = torch.load(B / f"tvmask_4x4_baseline_f{f}_tv{picks[f]:g}.pt", map_location="cpu")["gate.z"].numpy()
            sal = np.load(B / f"ungated_baseline_f{f}_tv0_posthoc.npz")["saliency"]
            return mp, z, g["best_epoch"], g["test_auroc"], sal, mech[str(f)]["coherence_mean"]
        a = E / f"tvmask_4x4_m1_f{f}.npz"; b = E / f"ungated_m1_f{f}.npz"
        if not (a.exists() and b.exists()):
            return None
        a, b = np.load(a), np.load(b)
        e0, u0 = int(np.argmax(a["val"])), int(np.argmax(b["val"]))
        z = a["z"][e0]
        return np.kron(1 / (1 + np.exp(-z / a["tau"][e0])), np.ones((4, 4))), z, e0, float(a["test"][e0]), b["sal"][u0], None

    recs = {}
    for q in X.glob("*.json"):
        r = json.loads(q.read_text()); recs[(r["method"], r["seed"], r["fold"])] = r
    p(f"STUDY EXT  ({len(recs)} of 24 cells)   training 1979-2021 vs 2010-2021; same val/test blocks")
    p("Pre-committed in PRECOMMIT_ENS_EXT.md. Primary reference = each fold's ORIGINAL reference.")
    p("")
    p(f"{'seed':<5}{'fold':<5}{'n_train':>8}{'epoch o/e':>11}{'steps e':>9}{'AUROC o/e':>13}{'|z| o/e':>13}"
      f"{'range e':>14}{'coh o/e (rw)':>20}{'agree o/e':>13}{'agree e(extref)':>16}{'sal o/e':>13}")
    rows = []
    for s, f in itertools.product((0, 1), FOLDS):
        g, u = recs.get(("tvmask_4x4", s, f)), recs.get(("ungated", s, f))
        o = orig(s, f)
        if g is None or u is None or o is None:
            continue
        mo, zo, eo, ao, so, co = o
        me = np.load(X / f"tvmask_4x4_s{s}_f{f}.npy"); se = np.load(X / f"ungated_s{s}_f{f}_posthoc.npz")["saliency"]
        row = dict(s=s, f=f, eo=eo, ee=g["best_epoch"], ao=ao, ae=g["test_auroc"], zo=float(np.abs(zo).mean()),
                   ze=g["z_absmean"], co=co, ce=g["coherence"], rw=g["coherence_randomwalk"],
                   go=pear(mo, ref[f]), ge=g["agree_orig"]["pearson"], gx=g["agree_ext"]["pearson"],
                   so=pear(so, ref[f]), se=u["posthoc"]["saliency"]["agree_orig"]["pearson"],
                   mo=mo, me=me, smo=so, sme=se, range=(g["mask_min"], g["mask_max"]),
                   uao=None, uae=u["test_auroc"])
        rows.append(row)
        p(f"{s:<5}{f:<5}{g['n_train']:>8}{eo:>5}/{g['best_epoch']:<5}{g['steps_to_best']:>9}"
          f"{ao:>7.3f}/{g['test_auroc']:.3f}{row['zo']:>7.3f}/{row['ze']:.3f}"
          f"{row['range'][0]:>8.3f}-{row['range'][1]:.3f}"
          f"{(f'{co:.3f}' if co is not None else '  -  '):>8}/{g['coherence']:.3f} ({g['coherence_randomwalk']:.3f})"
          f"{row['go']:>7.3f}/{row['ge']:.3f}{row['gx']:>16.3f}{row['so']:>7.3f}/{row['se']:.3f}")
    p("")
    if rows:
        m = lambda k: st.mean(r[k] for r in rows if r[k] is not None)
        p("MEANS over available (seed, fold) cells  [o = original 2010-2021 training, e = extended 1979-2021]")
        p(f"  selected epoch        {m('eo'):.1f} -> {m('ee'):.1f}")
        p(f"  test AUROC (gated)    {m('ao'):.3f} -> {m('ae'):.3f}")
        p(f"  mean |z|              {m('zo'):.3f} -> {m('ze'):.3f}")
        p(f"  gradient coherence    {m('co'):.3f} -> {m('ce'):.3f}   (random walk at the extended steps: {m('rw'):.3f})")
        p(f"  agreement, TV-Mask    {m('go'):.3f} -> {m('ge'):.3f}   (vs extended reference: {m('gx'):.3f})")
        p(f"  agreement, saliency   {m('so'):.3f} -> {m('se'):.3f}")
        p(f"  gap TV-Mask - sal     {m('go')-m('so'):+.3f} -> {m('ge')-m('se'):+.3f}")
        for s in (0, 1):
            rs = sorted([r for r in rows if r["s"] == s], key=lambda r: r["f"])
            if len(rs) == 6:
                p(f"  seed {s} across-fold consistency, lat-removed: TV-Mask {cons([r['mo'] for r in rs], za):.3f} -> "
                  f"{cons([r['me'] for r in rs], za):.3f}; saliency {cons([r['smo'] for r in rs], za):.3f} -> "
                  f"{cons([r['sme'] for r in rs], za):.3f}   (raw: TV {cons([r['mo'] for r in rs]):.3f} -> "
                  f"{cons([r['me'] for r in rs]):.3f}, sal {cons([r['smo'] for r in rs]):.3f} -> {cons([r['sme'] for r in rs]):.3f})")
        p("")
        p("PREDICTION 5 (more data -> later epoch, more coherent gate gradient, larger mask range, more")
        p("consistency, higher AUROC; no prior on agreement): scored by the means above.")
    (OUT / "ext_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'ext_report.txt'}")


if __name__ == "__main__":
    main()
