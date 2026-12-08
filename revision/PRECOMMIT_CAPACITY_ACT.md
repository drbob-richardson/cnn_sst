# Pre-commitment: capacity and activation sweep (WeatherBench)

**Written 2026-11-23, before any cell of this study was run.** Same rules as the two previous
pre-commitments: nothing below may be edited once the first cell runs; corrections go in a dated
amendment at the bottom.

## Why

The `arch` study (single seed, argmax selection, so provisional) found the TV-Mask's edge over
saliency was largest on the smallest model tried and reversed on larger ones:

| arch | TV-Mask | saliency | diff |
|---|---|---|---|
| `c8` (4,321 params) | 0.372 | 0.225 | +0.148 |
| `c16_32` (primary) | 0.361 | 0.412 | -0.051 |
| `c16_32_64` | 0.328 | 0.441 | -0.113 |

At `c8` the forecast skill was nearly the primary's (test AUROC 0.811 vs 0.815) but saliency
collapsed while the mask held. If that is a mechanism -- gradient attribution degrades on
low-capacity models and a learned mask does not -- it should show up as a monotone relationship
when capacity is varied systematically, with width and depth separated, below `c8`, with more than
one seed. Activation was never varied (ReLU throughout).

`c16_32` (ReLU) **remains the paper's primary architecture regardless of the outcome.** This is a
mechanism / sensitivity study, not a search for a better backbone.

## Predictions, recorded before running

1. **The TV-Mask-minus-saliency gap widens as capacity falls**, across the ReLU capacity arms:
   Spearman(parameter count, gap) < 0. Mechanism: saliency's agreement falls with capacity faster
   than the mask's does.
2. **Smooth activations help saliency more than the mask.** ReLU gradients are piecewise constant,
   so saliency on a ReLU network is noisy almost by construction; GELU and tanh give smooth
   gradients. Predicted: the gap at `c16_32_gelu` and `c16_32_tanh` is *smaller* than at `c16_32`
   (ReLU). If true, this cuts against us and is reported with the same prominence.
3. The no-convolution `linear` arm is expected to have clearly lower forecast skill; it is included
   as the capacity floor, not as a candidate.

## Arms (fixed): 10 architectures

Capacity, ReLU, flatten head, BatchNorm, dropout 0.3, 3x3 kernels -- width separated from depth by
holding width constant across layers:

| name | channels | role |
|---|---|---|
| `linear` | none: gated input -> dropout -> linear | capacity floor |
| `d1_w4` | (4,) | depth 1 |
| `d1_w8` | (8,) | depth 1 (= `c8` of the `arch` study) |
| `d1_w16` | (16,) | depth 1 |
| `d2_w8` | (8, 8) | depth 2 |
| `d2_w16` | (16, 16) | depth 2 |
| `d2_w32` | (32, 32) | depth 2 |
| `c16_32` | (16, 32) | **PRIMARY** |

Activation, at the primary body:

| name | channels | activation |
|---|---|---|
| `c16_32_gelu` | (16, 32) | GELU |
| `c16_32_tanh` | (16, 32) | tanh |

## Protocol (fixed)

- Tiling 4x4, lam_sp = 0.1, lam_tv in {0.0, 0.01, 0.05, 0.2, 0.5, 1.0} -- the same grid as the
  `arch` study. Penalties are **re-selected within each (architecture, seed, fold)**.
- **Two seeds** (0, 1). Single-cell seed noise is ~0.08 and several earlier architecture differences
  were 0.05-0.15, so one seed cannot separate them.
- Epoch selection: argmax of validation AUROC -- the `baseline` rule, which the epoch study just
  showed is the best of six tested on every pre-committed criterion.
- Penalty selection: **the pre-committed 1-SE rule** (AUROC guard 0.01; bootstrap SE of the best
  configuration's validation S, 120-step blocks, 200 resamples; most regularized within 1 SE). The SE
  is computed inside each job and stored, so selection in the summary is a pure function of the
  saved records.
- Every architecture's saliency, IG and gradient SHAP come from **its own** ungated fit with the
  same seed.
- 10 architectures x 2 seeds x 6 folds x (6 gated + 1 ungated) = **840 fits**, stat-f01 only.

## What gets reported, regardless of outcome

1. Per architecture: parameter count, test AUROC, TV-Mask agreement, saliency agreement, the paired
   difference (over 12 fold x seed cells), wins, across-fold stability, and **across-seed**
   stability (now measurable).
2. Both predictions scored, with Spearman correlations and the activation-arm gaps.
3. Saliency agreement vs capacity and mask agreement vs capacity **separately**, so a widening gap
   can be attributed to the right side.
4. Exactness checks: `c16_32` seed 0 and `d1_w8` seed 0 must reproduce the identical `arch`-study
   cells on the same machine.

## Outcomes that count against us, reported anyway

- The gap does not widen as capacity falls: the `c8` result was seed noise.
- Smooth activations close or reverse the gap: then "the mask beats saliency on small models" is
  partly "ReLU saliency is noisy", and the honest comparison is against smooth-activation saliency.
- The small architectures where the mask wins have materially worse forecast skill: then the
  advantage is bought with accuracy.

## Amendments

(none)
