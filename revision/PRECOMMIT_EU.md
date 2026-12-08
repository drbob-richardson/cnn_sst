# Pre-commitment: fixed lambda_tv = 0.2 vs 1-SE selection, tested on the Central Europe region

**Written 2026-11-24, before any cell of this study was run.** Nothing below is edited once the first
cell runs; corrections go in a dated amendment.

## Why

The FIXLAM diagnostic (`fixlam_diag.py`, `results/fixlam_report.txt`; saved Pacific fits, seeds 0-5,
no training) found that holding lambda_tv = 0.2 fixed across folds, instead of selecting it per fold
by the 1-SE rule, raised latitude-removed across-fold consistency of the single-run R0 mask from
0.525 to 0.665 (saliency R0: 0.644) and agreement from 0.429 to 0.481 (saliency 0.402), at the same test
AUROC. It also showed a cliff: 0.30 at lambda_tv = 0.5 and 0.04 at 1.0.

That diagnostic looked at 24 cells on seeds already seen. lambda_tv = 0.2 itself was not chosen from it:
it is the value selected on the main Pacific setting in September 2026 and already reused for the D6
Europe runs. This study tests the fixed-0.2 rule on data that played no part in the diagnostic: a
different target region, Central Europe (45-58 N, 0-20 E), never fitted under the current pipeline.
Its result decides what the response letter may say about the penalty rule; it is not a further search.

## Design: 252 fits

Same as PRECOMMIT_CONF.md (the W = 0 arm) except the target:
- `c16_32`, 4x4 tiles, lam_sp = 0.1 (L1), lam_tv in {0, 0.01, 0.05, 0.2, 0.5, 1.0}, 40 epochs,
  tau 2.0 -> 0.01 (`fixed40`), argmax epoch rule, no warm-up, trajectories recorded.
- Lead 2 days.
- Target: `results/wb_precip_box_eu.npz`. Same Z500 input, folds, buffers and train-only
  preprocessing as the Pacific runs. The reference map `ref_cont` is recomputed for the Europe target.
- **Seeds 0-5** x 6 folds x 6 lam_tv = 216 gated fits, plus 36 ungated (saliency) fits.
- Code path: `common.py` / `reg_jobs.py` unchanged since the CONF run. The only new code is the data
  loader, which points `load_raw` at the Europe series and uses a region-specific Gaussian-fill cache.
  Before launch, a check confirms that the new loader with the Pacific series returns arrays identical
  to the existing loader.

## Readouts and rules compared

- **FIX:** lambda_tv = 0.2 in every fold.
- **SEL:** the 1-SE rule exactly as in CONF (AUROC guard 0.01, block-bootstrap SE of validation S,
  largest lambda_tv among tied configs).
- **SAL:** saliency from the ungated model.
- Each is read out as **R0** (argmax epoch) and **R2e** (epoch-level running mean up to the R0 epoch).

## Primary tests, fixed in advance (R0 readout, latitude-removed across-fold consistency, per seed)

- **H1 (fixed beats selected):** d_s = FIX minus SEL consistency. PASS if mean(d_s) > 0.03 AND d_s > 0
  in at least 4 of the 6 seeds, AND mean test AUROC of FIX is not more than 0.01 below SEL.
- **H2 (fixed matches saliency):** e_s = FIX minus SAL consistency, and a_s = FIX minus SAL agreement
  (Pearson with `ref_cont`, mean over folds). PASS if mean(e_s) > -0.02 AND mean(a_s) > 0 with
  a_s > 0 in at least 4 of the 6 seeds.

## What each outcome licenses

- **H1 and H2 pass:** the paper may state fixed lambda_tv = 0.2 as the operating point. Both regions
  are reported, and the Pacific diagnostic is disclosed as where the rule came from.
- **H1 passes, H2 fails:** fixed lambda is reported as better than per-fold selection. The stability
  limitation relative to saliency stays in the paper.
- **H1 fails:** 1-SE selection stays primary, and FIXLAM is reported as an exploratory, unreplicated
  finding.

## Secondary, reported regardless

- R2e versions of H1 and H2.
- Raw (not latitude-removed) consistency and across-seed consistency.
- The full fixed-lambda row for every lambda_tv in the grid, to show whether the cliff recurs.
- The selected-lambda counts, the same-lambda vs different-lambda pair decomposition, test AUROC per
  rule, mean |z| and mask range.

## Predictions

1. H1 passes with mean d_s in +0.05 to +0.15.
2. H2 passes on agreement (the D6 Europe runs had TV-Mask ahead of saliency by +0.12). On consistency
   it is a coin flip.
3. The cliff recurs above 0.2, though not necessarily at the same lambda.

## Compute

stat-f01, `~/nnexp_venv`, 24 workers x 3 threads. Launched detached.

## Amendments

(none)
