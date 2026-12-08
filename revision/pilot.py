"""Step-1 pilot on one fold, one seed: timing, checkpoint-bug size, L1 vs L2 mask, scale invariance.

  (a) wall-clock per fit under the new pipeline
  (b) B1: best-validation checkpoint vs final-epoch test AUROC
  (c) D3: 4x4 TV-Mask with L1 vs L2 sparsity at the submitted pair -> AUROC, reference agreement, and
      the correlation between the two masks (does switching the norm change the attribution?)
  (d) D4: the training loss is invariant to a uniform rescaling of the mask (x (.) c*m = c*(x (.) m)),
      because BatchNorm in train mode follows the first conv; eval-mode (running stats) is not

Usage:  .venv/bin/python revision/pilot.py --fold 0 --threads 8
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT, load_raw, make_folds, prepare, fit, posthoc, agreement  # noqa: E402


def scale_check(model, X, y, cs=(0.1, 0.5, 2.0, 10.0), n=512):
    """BCE with the first-layer input scaled by c: BN in batch-stat mode, dropout off."""
    bce = nn.BCEWithLogitsLoss()
    xb, yb = torch.tensor(X[:n]), torch.tensor(y[:n]).view(-1, 1)
    model.eval()
    for m in model.features:
        if isinstance(m, nn.BatchNorm2d):
            m.train(); m.momentum = 0.0            # batch statistics, without updating running stats
    out = {}
    with torch.no_grad():
        base = bce(model(xb), yb).item()
        for c in cs:
            out[f"train_mode_c{c}"] = abs(bce(model(c * xb), yb).item() - base)
    model.eval()
    with torch.no_grad():
        base_e = bce(model(xb), yb).item()
        for c in cs:
            out[f"eval_mode_c{c}"] = abs(bce(model(c * xb), yb).item() - base_e)
    out["base_loss"] = base
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw(); fold = make_folds(raw["time"])[args.fold]; D = prepare(raw, fold)
    print(f"pilot fold {args.fold} (test {fold['test_years']}): train {len(fold['train'])} "
          f"val {len(fold['val'])} test {len(fold['test'])}", flush=True)
    res, maps = {}, {}
    for key, name, norm in [("ungated", "ungated", "l1"), ("tvmask4_l2", "tvmask_4x4", "l2"),
                            ("tvmask4_l1", "tvmask_4x4", "l1")]:
        t0 = time.time(); r = fit(name, D, seed=0, sp_norm=norm, epochs=args.epochs); dt = time.time() - t0
        rec = {"seconds": dt, "val_auroc": r["val_auroc"], "test_auroc": r["test_auroc"],
               "test_auroc_final_epoch": r["test_auroc_final_epoch"], "best_epoch": r["best_epoch"]}
        if r["imap"] is not None:
            maps[key] = r["imap"]
            rec["mask_mean"], rec["mask_min"], rec["mask_max"] = map(float, (r["imap"].mean(), r["imap"].min(), r["imap"].max()))
            rec["agree_cont"] = agreement(r["imap"], D["ref_cont"]); rec["agree_bin"] = agreement(r["imap"], D["ref_bin"])
            rec["scale_check"] = scale_check(r["model"], D["X"][fold["train"]], D["y"][fold["train"]])
        else:
            t1 = time.time(); ph = posthoc(r["model"], r["Xmap"]); rec["posthoc_seconds"] = time.time() - t1
            rec["posthoc_agree_cont"] = {k: agreement(v, D["ref_cont"]) for k, v in ph.items()}
        res[key] = rec
        print(f"  {key:<12} {dt:6.0f}s  val {r['val_auroc']:.3f}  test {r['test_auroc']:.3f} "
              f"(final-epoch {r['test_auroc_final_epoch']:.3f}, best ep {r['best_epoch']})"
              + (f"  agree {rec['agree_cont']['pearson']:+.3f}" if "agree_cont" in rec else ""), flush=True)
    res["corr_l1_l2_masks"] = float(np.corrcoef(maps["tvmask4_l1"].ravel(), maps["tvmask4_l2"].ravel())[0, 1])
    print(f"  corr(L1 mask, L2 mask) = {res['corr_l1_l2_masks']:.3f}")
    print("  scale check (|dBCE|):", json.dumps(res["tvmask4_l1"]["scale_check"]))
    (OUT / f"pilot_fold{args.fold}.json").write_text(json.dumps(res, indent=2))
    np.savez(OUT / f"pilot_fold{args.fold}_maps.npz", ref_cont=D["ref_cont"], ref_bin=D["ref_bin"], **maps)
    print(f"-> {OUT / f'pilot_fold{args.fold}.json'}")


if __name__ == "__main__":
    main()
