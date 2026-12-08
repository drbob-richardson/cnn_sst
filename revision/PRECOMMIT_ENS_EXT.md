# Pre-commitment: ensembling, trajectory averaging, smoothed epoch selection, and more data

**Written 2026-11-23, before any cell of these studies was run.** Same rules as the earlier
pre-commitments: nothing below may be edited once the first cell runs; corrections go in a dated
amendment at the bottom.

## Why

Measured on WeatherBench (see RESPONSE_TRACKER.md, 2026-11-23):

- The per-tile data gradient on the gate logits is mostly noise: sign coherence 0.074 against 0.031
  for a pure random walk. The penalty pushes back with nearly equal net force (ratio 0.85). So the
  logits drift only a few hundredths from zero and the map is a weak signal in a lot of noise.
- Effective sample size is ~100 (six-hourly samples, strongly autocorrelated); the predictor
  overfits by a median epoch of 3.
- Which epoch gets selected swings the mask; that drives seed-to-seed instability.
- Across-fold consistency is 0.515-0.557 (latitude profile removed: ~0.50) against a ceiling of 0.915
  for the reference itself; saliency 0.73 (0.62), IG 0.91 (0.68).
- A free check on existing seed pairs: averaging K = 2 seeds raised across-fold consistency for the
  TV-Mask 0.515/0.583 -> 0.632 and for saliency 0.727/0.784 -> 0.841. Equal gains; the gap did not
  close.

Ideas 1-3 attack the noise; idea 4 attacks its cause (too little effective data). R1.2c asked us to
REPORT stability, not to fix it, so anything adopted from here is a method change made during
revision and is disclosed as such. `c16_32`, 4x4, the argmax epoch rule and single-run readout
remain the paper's primary method unless the adoption rule below is met AND the author agrees.

## Study ENS (ideas 1, 2, 3) -- 240 fits

Primary architecture `c16_32`, tiling 4x4, lam_sp = 0.1, each fold at its own 1-SE lam_tv from the
`arch` study (`results/arch_tau_picks.json`), 40 epochs, tau 2.0 -> 0.01 as now. No penalty re-tuning.

Members, each fitted for BOTH `tvmask_4x4` and `ungated` (so saliency is ensembled identically):

- **seed ensemble:** seeds 0-9, full training data.
- **subsample ensemble (stability selection):** seeds 100-109, each trained on a random half of the
  fold's training CALENDAR YEARS (4 of 8, drawn with the member's seed; buffers as usual). Validation
  and test blocks unchanged.

6 folds x 20 members x 2 methods = 240 fits. Deletion/insertion is NOT computed (no claim rests on it,
and it is the expensive part). Every fit records, at the end of every epoch: validation and test
AUROC; for gated fits the logits z, an exponential moving average of z (decay 0.99 per step), and the
running mean of z over all steps so far; for ungated fits the saliency map on 400 validation inputs.

Readouts, all computed from those records:

| id | readout | idea |
|---|---|---|
| R0 | mask at the argmax-of-validation-AUROC epoch (current method) | -- |
| R2a | EMA of z, read at the R0 epoch | 2 |
| R2b | running mean of z over all steps up to the R0 epoch | 2 |
| R3 | mask at the argmax of a centred 3-epoch moving average of validation AUROC | 3 |
| E-seed-K | average of standardised R0 maps over seed members 0..K-1, K in {1, 2, 5, 10} | 1 |
| E-sub-K | same over subsample members, K in {1, 2, 5, 10} | 1 |
| SS | stability-selection frequency: share of the 10 subsample members whose top-10% tiles include each tile | 1 |

Saliency gets the identical treatment wherever it applies (R0-epoch saliency, R3-epoch saliency,
E-seed-K, E-sub-K, SS). Maps are standardised before averaging because the mask's scale is not
identified (R1.2b).

Metrics: reference agreement (Pearson primary; Spearman, IoU@10%), against the fold's continuous
reference; across-fold consistency raw and with the latitude profile removed; for ensembles,
split-half reliability within a fold (members 0-4 vs 5-9); test AUROC of a single member and of the
averaged prediction.

**Exactness anchor:** the seed-0 full-data member's R0 must reproduce the existing `epoch`-study
`baseline` mask bit for bit. If not, nothing from ENS is read.

## Study EXT (idea 4) -- 24 fits

**Data.** Extend the training data back to 1979 from the same WeatherBench2 archive
(`gs://weatherbench2/datasets/era5/1959-2022-6h-64x32_equiangular_conservative.zarr`), identical
variables and processing as `masking/wb_pull.py` and `masking/wb_precip.py`: Z500 on the 64x32 grid,
6-hourly; 24-h precipitation averaged over 40-58N, 200-245E. 1979 is chosen because it is the start
of the satellite era; nothing earlier is used. **Verification:** January 2010 is pulled again through
the new script and must match the existing cache exactly; if not, EXT is not run.

**Folds.** The six test blocks and six validation blocks are UNCHANGED (2010-2021, 2-year blocks).
Training = the fold's original training blocks plus all of 1979-2009, with the usual 14-day buffers
(the 2009/2010 boundary is buffered like any other). Climatology and tercile threshold are fitted on
the extended training set only.

**Fits.** `tvmask_4x4` and `ungated`, seeds 0 and 1, each fold at its original lam_tv pick (not
re-tuned), 40 epochs, argmax epoch rule. 6 x 2 x 2 = 24 fits. Comparison: the same seeds on the
original data (seed 0 from the `epoch` study; seed 1 from ENS's full-data member).

**Scoring.** Primary reference = each fold's ORIGINAL reference (2010-2021 training years only), so
the target does not move when the training data change. Secondary = the reference recomputed on the
extended training set.

## Predictions, recorded before running

1. **Ensembling raises consistency for both methods and does NOT close the gap** with equally
   ensembled saliency. (The K = 2 check showed equal gains.)
2. **Trajectory averaging (R2a, R2b) raises single-run consistency modestly** over R0, with agreement
   unchanged within noise.
3. **Smoothed epoch selection (R3) changes little.** The argmax already lands at the right stage.
4. No strong prior on whether the subsample ensemble beats the seed ensemble at equal K.
5. **More data moves the selected epoch later, raises the gate's gradient coherence and mask range,
   raises consistency, and raises AUROC.** No prior on agreement.

## What gets reported, regardless of outcome

Every readout, every K, both methods, both studies, including any that make the TV-Mask look worse.
For EXT also: selected epochs, mask range, |z|, and per-tile gradient coherence (same definition as
`mask_mechanism.py`), so prediction 5's mechanism is checked, not just its outcome.

## Adoption rule, fixed in advance

A readout or ensembling scheme replaces R0 in the paper only if: (a) across-fold consistency
improves beyond noise (> 0.03 on the 6-fold mean); (b) reference agreement does not fall beyond
noise; (c) test AUROC does not fall by more than 0.01; and (d) it is compared against saliency given
the SAME treatment. Better test agreement alone is not grounds (the R1.3a error). For EXT, adopting
the extended data would change the application's data span; that is an author decision on scope,
not a mechanical rule, and the study is reported as a sensitivity analysis unless the author decides
otherwise.

## Compute

stat-gpu01's CPUs, which reproduce stat-f01 bit for bit (verified 2026-11-23: val/test AUROC, epoch,
and max |dz| = 0 on an existing cell). Same venv (`~/nnexp_venv`, torch 2.14.0+cpu). A CUDA venv
(`~/nnexp_cuda`) exists but is NOT used for any result here, because GPU kernels would break the
exactness anchors.

## Amendments

(none)

**2026-11-23, after ENS launched, before any result was read.** `ens_jobs.py` records per-epoch
validation and test AUROC and the maps, but not per-sample predictions, so the pre-committed "test
AUROC of the averaged prediction" for ensembles cannot be computed. ENS therefore reports the
single-member test AUROC only. The ensemble maps are unaffected; no other change.

**2026-11-23 21:15, after the ENS report was read; written before the readout below is computed.**
Adoption rule (d) requires saliency under the same treatment as R2a/R2b, which the summary did not
compute. Step-level saliency was never recorded, so no exact analogue of R2b exists. Defined now,
before computing, as a same-resolution comparison:

- **R2e (epoch-level running mean).** TV-Mask: sigmoid of the mean of the epoch-end logits z over
  epochs 0..e0 (e0 = R0 epoch), at tau[e0]. Saliency: the mean of the standardised epoch-end saliency
  maps over epochs 0..u0 (u0 = saliency's own R0 epoch). Secondary for saliency: the same mean without
  standardisation.
- Both are scored exactly as the other single-run readouts (10 seed members; agreement Pearson vs
  `ref_cont`; across-fold consistency, raw and latitude-removed). R2b is also reported beside them.
- Reading: R2b vs saliency-R2e is not like-for-like (step- vs epoch-resolution). The like-for-like
  test of rule (d) is TV-Mask R2e vs saliency R2e. If TV-Mask R2e captures little of R2b's gain, the
  R2b gain cannot be tested against saliency with the saved records, and that is reported as such.
  EMA (R2a) has no saliency analogue and stays untested under (d).
