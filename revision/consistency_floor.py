import sys, itertools, numpy as np
sys.path.insert(0, ".")
from revision.common import load_raw, make_folds, prepare

raw = load_raw(); folds = make_folds(raw["time"])
refs = [prepare(raw, f) for f in folds]

def pair_mean(maps):
    return np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in itertools.combinations(maps, 2)])

print("CEILING: the reference itself, re-estimated on each fold (mean pairwise corr over 6 folds)")
print(f"  continuous-precip reference : {pair_mean([r['ref_cont'] for r in refs]):.3f}")
print(f"  binary-target reference     : {pair_mean([r['ref_bin'] for r in refs]):.3f}")
print()
rng = np.random.default_rng(0)
iid = [np.corrcoef(rng.standard_normal(2048), rng.standard_normal(2048))[0, 1] for _ in range(4000)]
til = [np.corrcoef(np.kron(rng.standard_normal((8, 16)), np.ones((4, 4))).ravel(),
                   np.kron(rng.standard_normal((8, 16)), np.ones((4, 4))).ravel())[0, 1] for _ in range(4000)]
print("FLOOR 1: pure noise")
print(f"  iid per cell (2048 cells)    : mean {np.mean(iid):+.3f}, 95% of pairs within +/-{np.quantile(np.abs(iid), .95):.3f}")
print(f"  iid per 4x4 tile (128 tiles) : mean {np.mean(til):+.3f}, 95% of pairs within +/-{np.quantile(np.abs(til), .95):.3f}")
print()
D = "revision/results/jobs/epoch"
picks = [0.5, 0.2, 0.2, 0.2, 0.5, 0.2]
tv = [np.load(f"{D}/tvmask_4x4_baseline_f{f}_tv{v:g}.npy") for f, v in zip(range(6), picks)]
ph = [np.load(f"{D}/ungated_baseline_f{f}_tv0_posthoc.npz") for f in range(6)]
meth = {"TV-Mask 4x4": tv, "Saliency": [p["saliency"] for p in ph],
        "Integrated Grad": [p["integrated_grad"] for p in ph], "Grad-CAM": [p["grad_cam"] for p in ph],
        "reference": [r["ref_cont"] for r in refs]}
print("FLOOR 2: each method's own maps, fold j rolled 16-48 cells in longitude")
print("         (smoothness and marginal kept, location scrambled)")
print(f"  {'method':<16}{'actual':>8}{'shifted null':>14}{'null 95th pct':>15}")
for m, maps in meth.items():
    act = pair_mean(maps)
    nul = [np.corrcoef(a.ravel(), np.roll(b, k, axis=1).ravel())[0, 1]
           for a, b in itertools.combinations(maps, 2) for k in range(16, 49, 4)]
    print(f"  {m:<16}{act:>8.3f}{np.mean(nul):>14.3f}{np.quantile(nul, .95):>15.3f}")
print()
print("ZONAL-ANOMALY CONSISTENCY: subtract each map's latitude profile (row means), then correlate")
print("  -- measures agreement on WHERE along a latitude band the importance sits")
def za(m): return m - m.mean(axis=1, keepdims=True)
for m, maps in meth.items():
    zm = [za(x) for x in maps]
    act = pair_mean(zm)
    nul = [np.corrcoef(a.ravel(), np.roll(b, k, axis=1).ravel())[0, 1]
           for a, b in itertools.combinations(zm, 2) for k in range(16, 49, 4)]
    frac = np.mean([np.var(x.mean(axis=1, keepdims=True) * np.ones_like(x)) / np.var(x) for x in maps])
    print(f"  {m:<16} zonal-anomaly corr {act:>6.3f}   shifted null {np.mean(nul):+.3f}   "
          f"share of map variance that is pure latitude profile {frac:.2f}")
