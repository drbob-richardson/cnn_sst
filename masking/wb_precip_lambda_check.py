"""Decide the headline penalty pair: is high-lambda_TV genuinely better, or just mechanically smooth?

Two reference-free / control checks on the WeatherBench precip task:
  (A) DELETION/INSERTION at lambda_TV in {0, 0.05 (headline), 0.2 (stability-selected)} for the 4x4
      TV-Mask, plus plain saliency and a Gaussian-SMOOTHED saliency. If high-TV does not beat the
      headline on these (reference-free) faithfulness scores, the agreement gain is suspect.
  (B) SMOOTH-CONTROL agreement null: agreement of (i) Gaussian-smoothed saliency and (ii) many random
      smooth lobes (matched smoothness) with the correlation reference. If a smooth blob alone reaches
      the TV-Mask's agreement, the metric is mechanical; if the TV-Mask is well above the null, it is
      finding the right region, not just being smooth.

Usage:  .venv/bin/python masking/wb_precip_lambda_check.py --seeds 2
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.wb_mask import fit as fit_ungated, posthoc  # noqa: E402
from masking.wb_precip_lambda import fit as fit_mask  # noqa: E402 (parameterized lam_sp,lam_tv)

REPO = Path(__file__).resolve().parents[1]
ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
FRACS = np.linspace(0, 1, 11)


def curve(model, Xte, yte, imp, mode):
    order = np.argsort(np.abs(imp).ravel())[::-1]; ncell = imp.size
    flat = Xte.reshape(len(Xte), -1); aucs = []
    for fr in FRACS:
        idx = order[:int(round(fr * ncell))]
        if mode == "deletion":
            Xp = Xte.copy(); Xp.reshape(len(Xp), -1)[:, idx] = 0.0
        else:
            Xp = np.zeros_like(Xte); Xp.reshape(len(Xp), -1)[:, idx] = flat[:, idx]
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(Xp.astype(np.float32)))).numpy().ravel()
        aucs.append(roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else 0.5)
    return np.trapz(np.array(aucs), FRACS)


def agree(m, refabs):
    return float(np.corrcoef(np.abs(m).ravel(), refabs.ravel())[0, 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lead-days", type=int, default=2); args = ap.parse_args()
    d = np.load(ZCACHE); z, month = d["z"], d["month"]; precip = np.load(PCACHE)["precip"]
    T = min(len(z), len(precip)); z, month, precip = z[:T], month[:T], precip[:T]
    ntr = int(0.8 * T); clim = np.stack([z[:ntr][month[:ntr] == m].mean(0) for m in range(1, 13)])
    anom = (z - clim[month - 1]).astype(np.float32); k = args.lead_days * 4
    ptgt = precip[k:]; X = anom[:len(ptgt), None]; N = len(ptgt); a, b = int(0.6 * N), int(0.8 * N)
    y = (ptgt > np.quantile(ptgt[:b], 2 / 3)).astype(np.float32); Xte, yte = X[b:], y[b:]
    H, W = X.shape[2], X.shape[3]
    refabs = np.abs(np.corrcoef(np.vstack([X[:a, 0].reshape(a, -1).T, ptgt[:a]]))[-1, :-1]).reshape(H, W)
    print(f"lambda-check | N={N} seeds={args.seeds}", flush=True)

    PAIRS = [("TV-Mask tv=0", 1e-2, 0.0), ("TV-Mask tv=0.05", 1e-2, 5e-2), ("TV-Mask tv=0.2", 1e-3, 0.2)]
    acc = {nm: {"del": [], "ins": [], "ag": []} for nm, _, _ in PAIRS}
    for nm in ("Saliency", "Saliency+blur"):
        acc[nm] = {"del": [], "ins": [], "ag": []}
    t0 = time.time()
    for s in range(args.seeds):
        ung = fit_ungated(None, X, y, a, b, s); model = ung["model"]; model.eval()
        for nm, lsp, ltv in PAIRS:
            m = fit_mask(lsp, ltv, X, y, a, b, s)["map"]
            acc[nm]["del"].append(curve(model, Xte, yte, m, "deletion"))
            acc[nm]["ins"].append(curve(model, Xte, yte, m, "insertion")); acc[nm]["ag"].append(agree(m, refabs))
        sal = posthoc(model, Xte[:400], refabs)["posthoc_saliency"][0]
        salb = gaussian_filter(sal, 2.0)
        for nm, mp in [("Saliency", sal), ("Saliency+blur", salb)]:
            acc[nm]["del"].append(curve(model, Xte, yte, mp, "deletion"))
            acc[nm]["ins"].append(curve(model, Xte, yte, mp, "insertion")); acc[nm]["ag"].append(agree(mp, refabs))
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    # smooth-control null: agreement of random smooth lobes (matched smoothness sigma=2)
    rng = np.random.RandomState(0)
    null = [agree(gaussian_filter(rng.randn(H, W), 2.0), refabs) for _ in range(2000)]
    null = np.abs(null)
    print(f"\n{'method':<18}{'deletion AUC':>13}{'insertion AUC':>14}{'agreement':>11}")
    rows = []
    for nm in [p[0] for p in PAIRS] + ["Saliency", "Saliency+blur"]:
        dm, im, ag = np.mean(acc[nm]["del"]), np.mean(acc[nm]["ins"]), np.mean(acc[nm]["ag"])
        rows.append({"method": nm, "deletion_auc": dm, "insertion_auc": im, "agreement": ag})
        print(f"{nm:<18}{dm:>13.3f}{im:>14.3f}{ag:>11.3f}")
    print(f"\nrandom smooth-lobe agreement null (|corr|, sigma=2, n=2000): "
          f"mean={null.mean():.3f}  p95={np.percentile(null,95):.3f}  max={null.max():.3f}")
    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results" / "wb_precip_lambda_check.csv", index=False)
    print(f"\nTotal {time.time()-t0:.0f}s -> results/wb_precip_lambda_check.csv")


if __name__ == "__main__":
    main()
