# Pre-commitment: penalty warm-up

**Written 2026-11-23, before any cell of this study was run, and before any result of the
BatchNorm/dropout study (PRECOMMIT_REG.md, running) was read.** Same rules as before: nothing below
is edited once the first cell runs; corrections go in a dated amendment.

## Why

The author asked to try a penalty warm-up. Mechanism (RESPONSE_TRACKER.md, 2026-11-23): the data
gradient on the gate logits is weakly coherent (0.074 vs 0.031 for a random walk) and the penalty
pushes back with nearly equal force (net ratio 0.85), so z drifts only a few hundredths from 0.
Warm-up lets the gate move on the data signal alone first, then adds the penalty.

**A known hazard, stated now:** the argmax epoch rule selects early epochs (median ~3-5). With a
long warm-up the selected mask was trained with only part of its penalty, so it may behave like a
weakly penalised (no-TV-like) mask rather than a better TV-Mask. That is a prediction to test, not a
reason to change the epoch rule.

No reviewer asked for this; anything adopted is a revision-time method change and is disclosed.

## Design -- 216 fits

`c16_32`, 4x4, lam_sp = 0.1 (L1), lam_tv in {0, 0.01, 0.05, 0.2, 0.5, 1.0}, 40 epochs, tau 2.0 ->
0.01 (`fixed40`, unchanged), argmax epoch rule, seeds 0 and 1, six folds. The penalty
(lam_sp * sparsity + lam_tv * TV) is multiplied by min(1, step / (W * steps_per_epoch)), step
counted from 0, for **W in {1, 3, 10} epochs**. 3 x 2 x 6 x 6 = 216 gated fits.

- **Baseline:** `reg_anchor` gated cells from the BatchNorm/dropout study (W = 0; identical to the
  capacity sweep's `c16_32`, verified), which also carry trajectories.
- **Saliency:** `reg_anchor` ungated cells. The penalty does not touch the ungated model, so no new
  ungated fits are needed; saliency is the same for every arm.
- **Selection:** the pre-committed 1-SE rule per (arm, seed, fold), as `cap_summary.py`.
- **Exactness anchor:** `fit(..., pen_warm=0)` must reproduce the capacity sweep's `c16_32` seed 0,
  fold 0, tv 0.2 cell bit for bit (validation AUROC, epoch, every state entry). If not, nothing runs.

## Readouts and metrics

As PRECOMMIT_REG.md: R0, R2b (step-level running mean of z), R2e (epoch-level); agreement (Pearson
vs `ref_cont`), across-fold consistency raw and latitude-removed, across-seed consistency, test
AUROC, selected epoch, mean |z|, mask range, selected lam_tv. Also reported: the penalty factor in
force at each selected epoch.

## Predictions, recorded before running

1. **W = 1 changes little** against the baseline (all metrics within noise).
2. **W = 3 and W = 10 raise mean |z| and the mask range at the selected epoch.**
3. **W = 3 and W = 10 do not raise consistency by more than 0.03, and lower agreement**, because the
   selected mask carries less TV smoothing.
4. **Test AUROC changes by less than 0.01 in every arm.**

## Adoption rule, fixed in advance

Same as PRECOMMIT_REG.md, against the baseline: (a) TV-Mask latitude-removed across-fold consistency
+0.03; (b) agreement not -0.03; (c) test AUROC not -0.01; (d) the TV-Mask minus saliency
consistency gap does not widen (saliency is identical across arms, so (d) follows from (a)). Author
agreement also required. Every arm is reported.

## Compute

stat-gpu01 CPUs (about 60 idle cores alongside the running study), `~/nnexp_venv`, torch
2.14.0+cpu, 16 workers x 3 threads.

## Amendments

(none)
