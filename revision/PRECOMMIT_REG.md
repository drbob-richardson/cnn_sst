# Pre-commitment: BatchNorm and dropout in the predictor

**Written 2026-11-23, before any cell of this study was run.** Same rules as the earlier
pre-commitments: nothing below may be edited once the first cell runs; corrections go in a dated
amendment at the bottom.

## Why

The author asked whether BatchNorm or dropout could help on WeatherBench. Every architecture used so
far already has BatchNorm after each convolution and dropout 0.3 before the linear head
(`masking/wb_mask.py:GatedFlatCNN`). So this study removes or strengthens them. Motivation, from
RESPONSE_TRACKER.md: the predictor overfits by a median epoch of ~3, so the gate gets few useful
steps; the extended-data study showed that delaying overfitting moves the gate (|z| 0.05 -> 0.40)
but helped saliency's consistency far more than the mask's. Dropout is a cheaper way to delay
overfitting. BatchNorm after the first convolution makes the network insensitive to a uniform
rescaling of its input, which bears on how the mask's overall level is (not) identified (R1.2b).

No reviewer asked for this. It is exploration; anything adopted is a method change made during
revision and disclosed as such.

## Design -- 504 fits

`c16_32`, tiling 4x4, lam_sp = 0.1 (L1), lam_tv in {0, 0.01, 0.05, 0.2, 0.5, 1.0}, 40 epochs, tau
2.0 -> 0.01 (`fixed40`), argmax epoch rule, seeds 0 and 1, six folds, plus an ungated model per
(arm, seed, fold) so saliency is computed on the identical network. Arms (`revision/common.py`,
`GatedRegCNN`):

| arm | change from baseline |
|---|---|
| `reg_anchor` | none (the baseline rebuilt; supplies trajectories the capacity sweep did not save) |
| `reg_nobn` | BatchNorm removed |
| `reg_nodrop` | head dropout 0.3 -> 0 |
| `reg_hd05` | head dropout 0.3 -> 0.5 |
| `reg_sd01` | channel dropout (Dropout2d) 0.1 after each conv block, added |
| `reg_sd03` | channel dropout 0.3 after each conv block, added |

Penalty selection: the pre-committed 1-SE rule per (arm, seed, fold), exactly as `cap_summary.py`.
No penalty re-tuning beyond that grid.

Every fit records per-epoch validation and test AUROC; gated fits also the epoch-end logits z and the
step-level running mean of z; ungated fits the epoch-end saliency map on 400 validation inputs.

**Exactness anchor:** `reg_anchor` with trajectory recording on must reproduce the saved capacity-sweep
`c16_32` cells (seed 0, fold 0, tv 0.2 gated and ungated) bit for bit: same validation AUROC, same
epoch, every state-dict entry max |d| = 0. If not, nothing runs. After the run, every `reg_anchor`
cell is also compared with its `cap` counterpart.

## Readouts and metrics

At each (arm, seed, fold)'s 1-SE pick: R0 (current mask), R2b (step-level running mean of z to the R0
epoch), R2e (epoch-level running mean, as in the ENS amendment); saliency R0 and R2e. Metrics:
agreement (Pearson vs `ref_cont`; Spearman, IoU@10% secondary), across-fold consistency raw and
latitude-removed, across-seed consistency, test AUROC, selected epoch, mask range, mean |z|.

## Predictions, recorded before running

1. **Stronger dropout (`reg_hd05`, `reg_sd01`, `reg_sd03`) moves the selected epoch later and raises
   mean |z|**; `reg_nodrop` does the opposite.
2. **Consistency gains from dropout are no larger for the mask than for saliency** (the EXT pattern).
3. **`reg_nobn` either collapses the mask or changes little;** no strong prior on agreement.
4. **Test AUROC changes by less than 0.01 in every arm** except possibly `reg_nobn`.

## Adoption rule, fixed in advance

An arm replaces the baseline only if, against `reg_anchor` and with saliency on the same network:
(a) TV-Mask latitude-removed across-fold consistency improves by > 0.03; (b) TV-Mask agreement does not
fall by > 0.03; (c) test AUROC does not fall by > 0.01; (d) the TV-Mask minus saliency gap on
consistency does not widen. Adoption also needs the author's agreement. Every arm is reported, including
those that make the TV-Mask look worse.

## Compute

stat-gpu01 and stat-f01 CPUs (bit-identical to each other, verified 2026-11-23), `~/nnexp_venv`,
torch 2.14.0+cpu, shared filesystem, one runner forward and one reversed. GPUs not used (anchor).

## Amendments

(none)
