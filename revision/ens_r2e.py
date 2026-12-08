"""R2e readout (PRECOMMIT_ENS_EXT.md amendment 2026-11-23 21:15). numpy only. Writes results/ens_r2e_report.txt."""
import itertools, statistics as st, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.ens_summary import SEEDS, FOLDS, sig, std, za, pear, cons
from revision.common import OUT, load_raw, make_folds, prepare

E = OUT / "jobs" / "ens"
raw = load_raw(); folds = make_folds(raw["time"])
ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
M = {}
for m, f in itertools.product(SEEDS, FOLDS):
    a, b = np.load(E / f"tvmask_4x4_m{m}_f{f}.npz"), np.load(E / f"ungated_m{m}_f{f}.npz")
    e0, u0 = int(np.argmax(a["val"])), int(np.argmax(b["val"]))
    M[m, f] = {"TV R0": sig(a["z"][e0], a["tau"][e0]),
               "TV R2b": sig(a["mean"][e0], a["tau"][e0]),
               "TV R2e": sig(a["z"][:e0 + 1].mean(0), a["tau"][e0]),
               "Sal R0": b["sal"][u0],
               "Sal R2e": np.mean([std(s) for s in b["sal"][:u0 + 1]], 0),
               "Sal R2e-raw": b["sal"][:u0 + 1].mean(0),
               "e0": e0, "u0": u0}
out = ["R2e (epoch-level running mean), 10 seed members, as amended before computing", "",
       f"{'readout':<14}{'agree':>8}{'cons raw':>10}{'cons lat-rm':>13}"]
R = {}
for r in ("TV R0", "TV R2b", "TV R2e", "Sal R0", "Sal R2e", "Sal R2e-raw"):
    ag = st.mean(pear(M[m, f][r], ref[f]) for m in SEEDS for f in FOLDS)
    cr = st.mean(cons([M[m, f][r] for f in FOLDS]) for m in SEEDS)
    cz = st.mean(cons([M[m, f][r] for f in FOLDS], za) for m in SEEDS)
    R[r] = (ag, cr, cz); out.append(f"{r:<14}{ag:>8.3f}{cr:>10.3f}{cz:>13.3f}")
ep = [M[m, f]["e0"] for m in SEEDS for f in FOLDS]; up = [M[m, f]["u0"] for m in SEEDS for f in FOLDS]
out += ["", f"epochs averaged (R0 epoch + 1): TV median {np.median(ep)+1:.0f}, share with e0=0 {np.mean(np.array(ep)==0):.2f}; "
        f"saliency median {np.median(up)+1:.0f}, share u0=0 {np.mean(np.array(up)==0):.2f}", ""]
dtv, dsal = R["TV R2e"][2] - R["TV R0"][2], R["Sal R2e"][2] - R["Sal R0"][2]
share = dtv / (R["TV R2b"][2] - R["TV R0"][2])
out += [f"like-for-like (lat-rm cons gain over R0): TV-Mask R2e {dtv:+.3f}, saliency R2e {dsal:+.3f}",
        f"TV R2e captures {share:.0%} of R2b's gain ({R['TV R2b'][2]-R['TV R0'][2]:+.3f})",
        f"TV R2b vs saliency R2e (not like-for-like): cons lat-rm {R['TV R2b'][2]:.3f} vs {R['Sal R2e'][2]:.3f}; "
        f"agree {R['TV R2b'][0]:.3f} vs {R['Sal R2e'][0]:.3f}"]
print("\n".join(out)); (OUT / "ens_r2e_report.txt").write_text("\n".join(out) + "\n")
