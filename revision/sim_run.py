"""Run the revised simulation study: 3 scenarios x seeds x methods, tuned on validation only.

For each (scenario, seed): simulate data, split 60/20/20, tune every penalized method on the validation
split with the SAME rule as WeatherBench (accuracy guard, then max insertion-minus-deletion under
conditional-Gaussian fill), then score the selected fit against the known regions on the test split.
Ground-truth IoU never enters tuning (fixes B5). Tiled TV-Mask variants are included (fixes B6).

Usage:  .venv/bin/python revision/sim_run.py --seeds 15 --workers 4 --threads 3
"""

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCENARIOS = ["contiguous", "fragmented", "redundant"]
SP_GRID = [1e-3, 1e-2, 1e-1, 3e-1]
TV_GRID = [0.0, 1e-2, 5e-2, 2e-1]
GATE_GRID = [1e-2, 1e-1, 1.0]
TILINGS = ["pixel", "2x2", "4x4"]
GUARD = 0.01


def _init(threads):
    import torch
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)


def run_cell(scenario, seed):
    import torch
    from captum.attr import Saliency, IntegratedGradients, GradientShap, LayerGradCam, LayerAttribution
    from revision import sim_scenarios as S
    from revision.faithfulness import GaussianFill, block_bootstrap_se, curves, summarize
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y, uA, uB, dup, dis = S.simulate(scenario, rng)
    tr, va, te = S.splits(rng)
    gf = GaussianFill(X[tr])
    t0 = time.time()

    def score_val(model, imap, with_se=False):
        out = curves(model, X[va], y[va], imap, filler=gf, return_preds=with_se)
        de, ins = out[0], out[1]
        s = summarize(de, ins)
        sv = s["insertion_auc_norm"] - s["deletion_auc_norm"]
        if not with_se:
            return sv
        return sv, block_bootstrap_se(out[2], out[3], y[va], block=1, reps=200)   # i.i.d. samples here

    def tuned(name, grid):
        """Same pre-committed 1-SE rule as WeatherBench (revision/rule_1se.py): accuracy guard, then among
        configs within one bootstrap SE of the best validation S, take the MOST REGULARIZED."""
        cands = []
        for lam_sp, lam_tv in grid:
            r = S.fit(name, X, y, tr, va, lam_sp, lam_tv, seed=seed)
            cands.append({"lam_sp": lam_sp, "lam_tv": lam_tv, "val_acc": r["val_acc"],
                          "S_val": score_val(r["model"], r["imap"]), "r": r})
        best = max(c["val_acc"] for c in cands)
        ok = [c for c in cands if c["val_acc"] >= best - GUARD]
        top = max(ok, key=lambda c: c["S_val"])
        _, se = score_val(top["r"]["model"], top["r"]["imap"], with_se=True)
        tied = [c for c in ok if c["S_val"] >= top["S_val"] - se]
        pick = max(tied, key=lambda c: (c["lam_tv"], c["lam_sp"]))
        pick["se"] = se; pick["n_tied"] = len(tied); pick["argmax_cfg"] = (top["lam_sp"], top["lam_tv"])
        pick["candidates"] = [{k: c[k] for k in ("lam_sp", "lam_tv", "val_acc", "S_val")} for c in cands]
        return pick

    rows, maps = [], {}

    def record(method, r, lam_sp, lam_tv, extra=None):
        m = np.abs(r["imap"])
        rows.append({"scenario": scenario, "seed": seed, "method": method, "lam_sp": lam_sp, "lam_tv": lam_tv,
                     **S.sim_metrics(m, uA, uB, dup, dis), **S.test_scores(r["model"], X, y, te),
                     "S_val": score_val(r["model"], r["imap"]), **(extra or {})})
        maps[method] = m

    tv_grid = [(sp, tv) for sp, tv in itertools.product(SP_GRID, TV_GRID)]
    sel_info = lambda c: {"se": c["se"], "n_tied": c["n_tied"], "argmax_cfg": str(c["argmax_cfg"]),
                          "candidates": c["candidates"]}
    for tile in TILINGS:
        c = tuned(f"tvmask_{tile}", tv_grid)
        record(f"TV-Mask {tile}", c["r"], c["lam_sp"], c["lam_tv"], sel_info(c))
    for tile in TILINGS:                                             # TV ablation at EVERY tiling
        c = tuned(f"tvmask_{tile}", [(sp, 0.0) for sp in SP_GRID])
        record(f"Mask {tile} (no TV)", c["r"], c["lam_sp"], 0.0, sel_info(c))
    for nm, key in [("L0 gate", "L0_gate"), ("STG gate", "STG_gate")]:
        c = tuned(key, [(lam, 0.0) for lam in GATE_GRID])
        record(nm, c["r"], c["lam_sp"], 0.0, sel_info(c))
    r = S.fit("attention", X, y, tr, va, 0.0, 0.0, seed=seed)
    record("Attention", r, 0.0, 0.0)

    # ungated model + post-hoc attributions
    ru = S.fit("ungated", X, y, tr, va, 0.0, 0.0, seed=seed)
    inp = torch.tensor(X[va][:200]).requires_grad_(True); base = torch.zeros_like(inp)
    model = ru["model"]
    ph = {"Saliency": Saliency(model).attribute(inp, target=0),
          "Integrated Grad": IntegratedGradients(model).attribute(inp, baselines=base, target=0),
          "Gradient SHAP": GradientShap(model).attribute(inp, baselines=base, target=0, n_samples=8, stdevs=0.1)}
    ph = {k: v.detach().abs().mean(dim=(0, 1)).numpy() for k, v in ph.items()}
    gc = LayerGradCam(model, model.conv2).attribute(inp, target=0)
    ph["Grad-CAM"] = LayerAttribution.interpolate(gc, (S.H, S.W)).detach().relu().mean(dim=(0, 1)).numpy()
    for nm, mp in ph.items():
        rows.append({"scenario": scenario, "seed": seed, "method": nm, "lam_sp": np.nan, "lam_tv": np.nan,
                     **S.sim_metrics(mp, uA, uB, dup, dis), **S.test_scores(model, X, y, te),
                     "S_val": score_val(model, mp)})
        maps[nm] = np.abs(mp)
    rows.append({"scenario": scenario, "seed": seed, "method": "Ungated CNN", "lam_sp": np.nan, "lam_tv": np.nan,
                 **S.test_scores(model, X, y, te)})
    return scenario, seed, rows, maps, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    args = ap.parse_args()
    from revision.common import OUT
    outdir = OUT / "sim"; outdir.mkdir(parents=True, exist_ok=True)
    cells = [(sc, s) for sc, s in itertools.product(args.scenarios, range(args.seeds))
             if not (outdir / f"{sc}_s{s}.json").exists()]
    print(f"sim: {len(cells)} cells pending, {args.workers} workers x {args.threads} threads", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_cell, sc, s): (sc, s) for sc, s in cells}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                sc, s, rows, maps, dt = fu.result()
                (outdir / f"{sc}_s{s}.json").write_text(json.dumps(rows, indent=1))
                np.savez(outdir / f"{sc}_s{s}_maps.npz", **maps)
                iou = {r["method"]: round(r.get("iou_signal", float("nan")), 2) for r in rows}
                print(f"[{i}/{len(cells)} {time.time()-t0:.0f}s] {sc} seed {s} ({dt:.0f}s) "
                      f"TV-Mask 4x4 IoU {iou.get('TV-Mask 4x4')} | no-TV {iou.get('Mask 4x4 (no TV)')} "
                      f"| saliency {iou.get('Saliency')}", flush=True)
            except Exception as e:
                print(f"FAILED {futs[fu]}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
