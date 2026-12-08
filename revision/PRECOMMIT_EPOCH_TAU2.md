# Pre-commitment: epoch-selection rule and temperature range (WeatherBench)

**Written 2026-11-23, before any cell of this study was run.** Same rules as
`PRECOMMIT_ARCH_TAU.md`: nothing here may be edited once the first cell runs; corrections go in a
dated amendment at the bottom.

## Why, and what is already known

Measured, not assumed:

- The simulation gate needs **~15-34 epochs** to localize (IoU reaches 95% of final at epochs
  [8, 13, 15, 18, 31] over 5 seeds), and the simulation's best-validation epoch is **37-49 of 50**.
- WeatherBench's best-validation epoch is **median 3 of 40**, with 80% of 108 recorded fits stopping
  before epoch 10. So **WeatherBench gives the gate roughly a tenth of the training the simulation
  needs.** Its masks have binariness 0.000; the simulation's are 0.68-0.96.
- Annealing is **cosmetic**: at constant tau = 0.5 the simulation reaches an identical final IoU
  (0.829 both arms) with a wholly graded mask, and binariness only appears at epoch 39, *after*
  localization is complete at epoch 34.

So the deficiency on WeatherBench is **how long the gate trains**, not the temperature. Epoch
selection is a raw argmax over a noisy validation curve -- the identical pathology we already fixed
for penalty selection with the pre-committed 1-SE rule on 2026-09-18, left unfixed for epochs.

## Predictions, recorded before running

1. **`epoch_1se` improves reference agreement and stability** relative to the argmax rule, because
   the gate trains longer. This is the arm I expect to work.
2. **The temperature arms (`tau_hi`, `tau_long`) do essentially nothing** to agreement. Separation
   of mask values is cosmetic: every metric we report is rank-based or scale-invariant, and by R1.2b
   the mask is identified only up to positive scale. If `tau_hi` or `tau_long` moves agreement by
   more than seed noise (~0.08 on a single cell, ~0.03 on a 6-fold mean), prediction 2 is wrong and
   that is the interesting result.
3. **`epoch_final` is roughly what the submitted paper reported**, since the B1 bug returned the
   final-epoch model. Included as a bridge to the submitted numbers, not as a candidate.

These are falsifiable and will be reported against the outcome either way.

## Arms (fixed)

Primary architecture `c16_32`, tiling 4x4, each fold at its own 1-SE lam_tv from the `arch` study
(`{0: 0.5, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.5, 5: 0.2}`), lam_sp = 0.1. **No penalty re-tuning** -- a
penalty grid on top of this would confound the epoch rule with penalty selection.

| arm | epoch rule | tau | predictor |
|---|---|---|---|
| `baseline` | argmax of val AUROC (current) | 2.0 -> 0.01 over 40 | as now |
| `epoch_1se` | **latest** epoch within 1 bootstrap SE of best val AUROC | 2.0 -> 0.01 over 40 | as now |
| `epoch_final` | final epoch, no selection | 2.0 -> 0.01 over 40 | as now |
| `wd` | `epoch_1se` | 2.0 -> 0.01 over 40 | + weight decay 1e-3 |
| `tau_hi` | `epoch_1se` | **5.0** -> 0.01 over 40 | as now |
| `tau_long` | `epoch_1se` | 2.0 -> 0.01 over **120** epochs | as now |

The 1-SE epoch rule, fixed now: compute validation AUROC at every epoch; take the best; compute a
moving-block bootstrap SE of that AUROC on the validation block (30-day blocks = 120 six-hourly
steps, 200 resamples, as in `rule_1se.py`); then restore the **latest** epoch whose validation AUROC
is at least `best - SE`. "Latest" is the most-regularized direction in the sense that matters here:
the gate has had the most training. This mirrors the penalty rule, which takes the most regularized
configuration among those statistically tied.

Each arm is run for **both** `tvmask_4x4` and `ungated`, so every arm's saliency baseline is the
gradient of a predictor selected by that arm's own rule. 6 arms x 2 methods x 6 folds = **72 fits**.

## What gets reported, regardless of outcome

1. Per-arm, per-fold: chosen epoch, tau at that epoch, mask binariness, validation and test AUROC,
   reference agreement (Pearson, Spearman, IoU@10%), and the paired TV-Mask-minus-saliency difference
   **within that arm**.
2. The `baseline` arm must reproduce the `arch` study's `c16_32` cells on the same machine. This is
   an exactness check on the code changes, not a cross-environment check -- both run on stat-f01.
3. Stability: across-fold mask correlation per arm, so an arm that improves agreement by becoming
   less reproducible is visible as such.
4. The predictions above, scored.

## Outcomes that would count against us, reported anyway

- **`epoch_1se` improves agreement but worsens test AUROC.** Likely: later epochs overfit. If the
  predictor's skill drops materially, the method is buying interpretability with accuracy, which
  contradicts the paper's "no accuracy cost" claim and must be stated as a trade-off.
- **`epoch_1se` improves agreement but lowers stability.** Then the R1.2c weakness is not fixed,
  only moved.
- **Nothing helps.** Then the WeatherBench parity with saliency is a property of the setting, not an
  artefact of undertraining, and we say so and stop.
- **The temperature arms help.** Prediction 2 is wrong and the scale-invariance argument in R1.2b
  needs re-examination.

## Adoption rule, fixed in advance

A change of epoch rule in the paper's main results requires: (a) better validation AUROC-tied
agreement, (b) no material loss of test AUROC, and (c) equal or better across-fold stability. If any
of the three fails, `baseline` stays and this study is reported as a sensitivity analysis. **Better
test agreement alone is not grounds** -- that is the R1.3a error.

Any adopted change is disclosed in the response letter as having been made during revision, with
the reason (measured gate undertraining) and this file's date.

## Amendments

(none)
