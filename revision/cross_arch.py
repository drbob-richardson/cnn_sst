"""R2.4: cross-architecture map agreement from saved arch-study maps (no training). See RESPONSE_TRACKER.md."""
import itertools, json, statistics as st
from pathlib import Path
import numpy as np
J = Path(__file__).resolve().parent / "results" / "jobs" / "arch"
ARCH = ["c8", "c16_32", "c16_32_64", "pool48"]
F = range(6)
pear = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
za = lambda m: np.asarray(m) - np.asarray(m).mean(1, keepdims=True)  # remove latitude profile (rows = latitude)
def maps(a, f):
    out = {"TV-Mask 4x4": np.load(J / f"tvmask_4x4_{a}_fixed40_f{f}_sp0.1_tv0.2.npy")}
    ph = np.load(J / f"ungated_{a}_fixed40_f{f}_sp0_tv0_posthoc.npz")
    out.update({k: ph[k] for k in ph.files})
    return out
M = {(a, f): maps(a, f) for a in ARCH for f in F}
lines = []
p = lambda s: (print(s), lines.append(s))
p("Cross-architecture map agreement (seed 0, 6 folds, 4 architectures, 6 pairs per fold); TV-Mask at lam_sp 0.1, lam_tv 0.2")
p(f"shape {M[('c16_32', 0)]['TV-Mask 4x4'].shape}; post-hoc keys {list(M[('c16_32', 0)].keys())}")
p(f"{'method':<20}{'original':>10}{'min fold':>10}{'lat-removed':>13}")
for m in M[("c16_32", 0)]:
    r = [st.mean(pear(M[(a, f)][m], M[(b, f)][m]) for a, b in itertools.combinations(ARCH, 2)) for f in F]
    z = [st.mean(pear(za(M[(a, f)][m]), za(M[(b, f)][m])) for a, b in itertools.combinations(ARCH, 2)) for f in F]
    p(f"{m:<20}{st.mean(r):>10.3f}{min(r):>10.3f}{st.mean(z):>13.3f}")
p("TV-Mask pairs (original, mean over folds):")
for a, b in itertools.combinations(ARCH, 2):
    p(f"  {a}/{b}: {st.mean(pear(M[(a, f)]['TV-Mask 4x4'], M[(b, f)]['TV-Mask 4x4']) for f in F):+.3f}")
p("agreement with reference at lam_tv 0.2, TV-Mask by arch: " + ", ".join(
    f"{a} {st.mean(json.load(open(J / f'tvmask_4x4_{a}_fixed40_f{f}_sp0.1_tv0.2.json'))['agree_cont']['pearson'] for f in F):.3f}" for a in ARCH))
(J.parents[1] / "cross_arch.txt").write_text("\n".join(lines) + "\n")
