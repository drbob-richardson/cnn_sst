"""Background-smoothness simulation (PRECOMMIT_SMOOTH.md -- read it first).

Contiguous scenario; background noise Gaussian-filtered with sd ELL pixels, rescaled to sd 0.5; everything
else is sim_run.run_cell unchanged. Seeds 1000-1014 shared across levels (paired).

Usage (server, from cnn_sst root):
  python3 revision/sim_smooth.py --check                      # ell=0 identity + data sanity, no training
  python3 revision/sim_smooth.py --workers 60 --threads 3     # 60 cells
  python3 revision/sim_smooth.py --summary                    # -> results/sim_smooth_report.txt
"""

import argparse
import itertools
import json
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision import sim_scenarios as S  # noqa: E402
from revision.sim_run import _init, run_cell  # noqa: E402

# ------------------------------------------------------------------ pre-committed (do not edit)
ELLS = [0, 2, 4, 8]
SEEDS = range(1000, 1015)
SCEN = "contiguous"
PRIMARY = "TV-Mask pixel"
GRAD = ("Integrated Grad", "Gradient SHAP")
_ORIG = S.simulate


def simulate_smooth(scenario, rng, ell):
    """Identical to sim_scenarios.simulate except the background noise is smoothed (ell > 0)."""
    from scipy.ndimage import gaussian_filter
    A, B, dup, dis = S.regions(scenario)
    X = rng.standard_normal((S.N, 1, S.H, S.W)) * 0.5
    if ell > 0:
        X = gaussian_filter(X, sigma=(0, 0, ell, ell), mode="reflect")
        X *= 0.5 / X.std()
    cA, cB = rng.standard_normal((S.N, 1, 1, 1)), rng.standard_normal((S.N, 1, 1, 1))
    for m in A:
        X += cA * 1.0 * m
    for m in B:
        X += cB * -1.0 * m
    if dup is not None:
        for m in dup:
            X += cA * 1.0 * m
    for w, m in zip((0.8, -0.8), dis):
        X += rng.standard_normal((S.N, 1, 1, 1)) * w * m
    uA, uB = np.clip(sum(A), 0, 1), np.clip(sum(B), 0, 1)
    a = (X * uA).sum((1, 2, 3)) / uA.sum()
    b = (X * uB).sum((1, 2, 3)) / uB.sum()
    y = ((a > 0.5) ^ (b > 0.5)).astype(np.float32)
    return X.astype(np.float32), y, uA, uB, (np.clip(sum(dup), 0, 1) if dup is not None else None), np.clip(sum(dis), 0, 1)


def job(ell, seed):
    S.simulate = lambda sc, rng: simulate_smooth(sc, rng, ell)
    try:
        return run_cell(SCEN, seed)
    finally:
        S.simulate = _ORIG


def outdir():
    from revision.common import OUT
    d = OUT / "sim_smooth"; d.mkdir(parents=True, exist_ok=True); return d


def check():
    for s in (0, 7, 1000):
        a = _ORIG(SCEN, np.random.default_rng(s)); b = simulate_smooth(SCEN, np.random.default_rng(s), 0)
        assert all((x is None and y is None) or np.array_equal(x, y) for x, y in zip(a, b)), "ell=0 not identical"
    print("ell=0 identical to sim_scenarios.simulate: OK")
    for ell in ELLS:
        X, y, uA, *_ = simulate_smooth(SCEN, np.random.default_rng(1000), ell)
        bg = X[:, 0][:, uA == 0]
        r1 = np.corrcoef(X[:, 0, :, :-1].ravel(), X[:, 0, :, 1:].ravel())[0, 1]
        print(f"ell {ell}: background sd {bg.std():.3f}, lag-1 corr {r1:.2f}, P(y=1) {y.mean():.3f}")
    print("CHECK DONE")


def run(workers, threads):
    d = outdir()
    cells = [(e, s) for e, s in itertools.product(ELLS, SEEDS) if not (d / f"ell{e}_s{s}.json").exists()]
    print(f"sim_smooth: {len(cells)} cells pending ({workers}x{threads})", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(threads,)) as ex:
        futs = {ex.submit(job, e, s): (e, s) for e, s in cells}
        for i, fu in enumerate(as_completed(futs), 1):
            e, s = futs[fu]
            try:
                _, _, rows, maps, dt = fu.result()
                (d / f"ell{e}_s{s}.json").write_text(json.dumps(rows, indent=1))
                np.savez(d / f"ell{e}_s{s}_maps.npz", **maps)
                iou = {r["method"]: r.get("iou_signal", float("nan")) for r in rows}
                print(f"[{i}/{len(cells)} {time.time()-t0:.0f}s] ell {e} seed {s} ({dt:.0f}s) "
                      f"TV pixel {iou[PRIMARY]:.2f} IG {iou['Integrated Grad']:.2f} gSHAP {iou['Gradient SHAP']:.2f}",
                      flush=True)
            except Exception as ex_:
                print(f"FAILED ell {e} seed {s}: {ex_!r}", flush=True)


def summary():
    from scipy.stats import spearmanr, wilcoxon
    d = outdir(); out = []
    p = lambda *a: (print(*a, flush=True), out.append(" ".join(str(x) for x in a)))
    R = {(e, s): {r["method"]: r for r in json.loads((d / f"ell{e}_s{s}.json").read_text())}
         for e, s in itertools.product(ELLS, SEEDS)}
    Mp = {(e, s): np.load(d / f"ell{e}_s{s}_maps.npz") for e, s in R}
    gap = lambda e, s, m=PRIMARY: R[(e, s)][m]["iou_signal"] - max(R[(e, s)][g]["iou_signal"] for g in GRAD)
    p("BACKGROUND SMOOTHNESS (pre-committed in PRECOMMIT_SMOOTH.md; contiguous, seeds 1000-1014)")
    p("")
    p("PRIMARY: gap = IoU(TV-Mask pixel) - max(IoU IG, IoU gSHAP), per seed")
    for e in ELLS:
        g = [gap(e, s) for s in SEEDS]
        p(f"  ell {e}: mean gap {st.mean(g):+.3f}  (TV-Mask better in {sum(v > 0 for v in g)}/15)")
    dd = [gap(8, s) - gap(0, s) for s in SEEDS]
    pw = wilcoxon(dd, alternative="greater").pvalue
    ok = st.mean(dd) > 0 and pw < 0.05
    p(f"  gap(8) - gap(0): mean {st.mean(dd):+.3f}, one-sided Wilcoxon p {pw:.4f}  => {'PASS' if ok else 'FAIL'}")
    rho = spearmanr([e for e in ELLS for s in SEEDS], [gap(e, s) for e in ELLS for s in SEEDS])
    p(f"  secondary: Spearman(gap, ell) over 60 cells {rho.statistic:+.3f} (p {rho.pvalue:.3g})")
    for m in ("TV-Mask 2x2", "TV-Mask 4x4"):
        p(f"  secondary: {m} gap by ell " + "  ".join(f"{st.mean(gap(e, s, m) for s in SEEDS):+.3f}" for e in ELLS))
    p("")
    methods = [m for m in R[(0, SEEDS[0])] if "iou_signal" in R[(0, SEEDS[0])][m]]
    for key, lab in (("iou_signal", "signal IoU"), ("iou_distractor", "distractor IoU"), ("f1", "F1"), ("acc", "accuracy")):
        p(f"{lab:<22}" + "".join(f"{'ell ' + str(e):>9}" for e in ELLS))
        for m in methods + (["Ungated CNN"] if key in ("f1", "acc") else []):
            p(f"  {m:<20}" + "".join(f"{st.mean(R[(e, s)][m][key] for s in SEEDS):>9.3f}" for e in ELLS))
        p("")
    pear = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
    p("across-seed map consistency (mean pairwise Pearson, 105 pairs; nan pairs dropped and counted)")
    p(f"  {'':<20}" + "".join(f"{'ell ' + str(e):>9}" for e in ELLS))
    for m in methods:
        vals, nn = [], 0
        for e in ELLS:
            ps = [pear(Mp[(e, a)][m], Mp[(e, b)][m]) for a, b in itertools.combinations(SEEDS, 2)]
            nn += int(np.sum(np.isnan(ps))); vals.append(np.nanmean(ps))
        p(f"  {m:<20}" + "".join(f"{v:>9.3f}" for v in vals) + (f"   ({nn} nan pairs)" if nn else ""))
    p("")
    p("TV-Mask pixel selected (lam_sp, lam_tv) by ell:")
    for e in ELLS:
        p(f"  ell {e}: " + ", ".join(f"({R[(e, s)][PRIMARY]['lam_sp']}, {R[(e, s)][PRIMARY]['lam_tv']})" for s in SEEDS))
    (d.parent / "sim_smooth_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {d.parent / 'sim_smooth_report.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=60); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    check() if a.check else summary() if a.summary else run(a.workers, a.threads)
