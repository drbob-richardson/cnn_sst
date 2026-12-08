# Pre-commitment: architecture and temperature-schedule study

**Written 2026-11-20, before any cell of this study was run.** Fixed in advance so that the
selection cannot be influenced by the outcome. Nothing in this file may be edited after the first
cell runs; corrections go in a dated amendment at the bottom.

## Why this is being run, stated plainly

The revised WeatherBench result is that the TV-Mask **ties plain saliency** on reference agreement
(0.480 vs 0.412, 5/6 folds, p = 0.156), loses top-10% IoU outright (0.263 vs 0.285), and has no
claim left on deletion/insertion. We are running this study *after* seeing that.

That timing is exactly the hazard Referee 1 identified in R1.3a, so the rules below exist to keep
this from becoming the same error one level up:

1. **The paper's primary architecture does not change as a result of this study.** `c16_32` stays
   primary whatever the numbers say. If we later want to change it, that is a separate decision,
   taken openly, and disclosed in the response letter as a post-hoc change.
2. **Selection is on validation only**, by the 1-SE rule already pre-committed on 2026-09-18, and
   applied identically within each architecture.
3. **Everything runs gets reported** — every architecture, every schedule, including the arms that
   make us look worse. No arm may be dropped after the fact.
4. The purpose is to answer **R2.4** (implementation invariance: "if you fit two different networks
   to the same dataset, and this yields two different masks, how can one perform attribution?") and
   **R2.S6/R2.S7** (why does scheduling tau matter; what is the endpoint). It is not to find a
   backbone that beats saliency.

There is a genuine gap being filled here: the WeatherBench architecture was **never tuned at all**.
`channels=(16, 32)` was inherited from the earlier SST scripts in `masking/`. So this is not a
second search after a first one failed; it is the first look. That does not change the rules above.

## Fixed architecture set (4 arms)

Parameter counts are for H, W = 32, 64 and are exact (computed before the study):

| name | model | params | conv | head | role |
|---|---|---|---|---|---|
| `c8` | `channels=(8,)`, flatten head | 4,193 | 96 | 4,097 | simpler |
| `c16_32` | `channels=(16, 32)`, flatten head | 8,993 | 4,896 | 4,097 | **PRIMARY — the submitted/revised model** |
| `c16_32_64` | `channels=(16, 32, 64)`, flatten head | 25,569 | 23,520 | 2,049 | deeper/wider |
| `pool48` | `channels=(16, 32)`, adaptive-pool to 4x8 then linear | 5,921 | 4,896 | 1,025 | different *head*, same body |

`pool48` is included because the flatten-to-linear head is the least defensible part of the current
network: it has no spatial structure and holds 4,097 of 8,993 parameters. Average-pooling to a 4x8
grid (not to 1x1, which would destroy position entirely; 4x8 preserves the lat/lon aspect ratio of
the 8x16 feature map) is a change that can be motivated in the text rather than justified by its
result. Note it makes the model *smaller*, not larger -- it is a head-structure arm, not a capacity
arm; capacity is covered by `c8` and `c16_32_64`. It is the only head variant; we are not sweeping
head designs.

**Not included, deliberately:** anything selected adaptively, any architecture added after seeing
these results, and the learned-gate baselines (L0/STG) across architectures. The last is a real
scope cut: "beats every learned gate" will remain established at `c16_32` only, which is what the
referees asked for. Saliency, integrated gradients, gradient SHAP and Grad-CAM come free from each
architecture's ungated fit, so the comparison that matters is covered at every arm.

## Fixed penalty grid

Tiling is fixed at **4x4**, which validation selection already chose in all 6 folds. `lam_sp` is
fixed at **0.1**, the consensus pick. `lam_tv` sweeps the full set already used:

    lam_tv in {0.0, 0.01, 0.05, 0.2, 0.5, 1.0}

So 6 configurations per (architecture, fold). `lam_tv = 0` is the no-TV ablation and is part of the
grid, not a separate run. Penalties are **re-selected within each architecture** — reusing
`c16_32`'s pick would confound an architecture effect with a mis-tuned penalty.

## Fixed temperature-schedule set (4 arms, at `c16_32` only)

Current code is `gate.tau = 2.0 - 1.99 * ep / (epochs - 1)`, i.e. 2.0 -> 0.01 linearly over 40
epochs. The pilot already documented the defect: the best validation epoch is around 18, where
tau is still about 1.1, so **early stopping fires before annealing has sharpened the mask**. The
resulting WeatherBench masks are not near-binary at all — they span roughly 0.45 to 0.58 — which
contradicts Section 2.4's "near-binary selection" language.

| name | schedule | what it tests |
|---|---|---|
| `fixed40` | 2.0 -> 0.01 over 40 epochs | **PRIMARY — current behaviour, unchanged** |
| `fast20` | 2.0 -> 0.01 over 20 epochs, then held at 0.01 | sharp by the time early stopping typically fires |
| `const05` | tau = 0.5 throughout | is annealing needed at all (R2.S6) |
| `const10` | tau = 1.0 throughout | ditto, at the temperature the selected model actually sits near |

Each schedule is run at each fold's own validation-selected `lam_tv` from the architecture study
above, so the schedule arm is 4 x 6 = 24 fits and is not confounded with penalty selection.

## What gets reported, regardless of outcome

1. **Validation** AUROC and S for every (architecture, fold, config) — the full grid.
2. **Test** reference agreement (Pearson, Spearman, IoU@10%) for the selected configuration in each
   architecture, with the paired TV-Mask-vs-saliency difference **computed within each
   architecture**, since saliency is the gradient of that architecture's own ungated model.
3. **Cross-architecture mask agreement** — the pairwise correlation between the selected TV-Mask
   maps of different architectures, per fold. This is the direct answer to R2.4 and it is the
   number most likely to be bad for us.
4. **Mask binariness** — the fraction of mask cells outside [0.4, 0.6], and tau at the selected
   epoch, for every schedule arm. This is the evidence for or against the Section 2.4 language.
5. A replication control: `c16_32` + `fixed40` must reproduce the existing
   `wb_final_1se_*` numbers. If it does not, the study is not comparable with the main results and
   the discrepancy is reported before anything else is.

## Outcomes that would count against us, and are reported anyway

- **Masks disagree across architectures.** If cross-architecture agreement is low, R2.4's objection
  stands and the honest answer is that a global mask is identified relative to a fitted predictor,
  not to the data. We say that. It is consistent with what we already concede about scale
  non-identifiability (R1.2b) and with the risk-equivalence propositions.
- **Saliency improves more than the TV-Mask at a better architecture.** Plausible: saliency is the
  gradient of a better-fit function. If the gap closes or reverses anywhere, that arm is reported
  with the same prominence as the others.
- **A deeper network lowers agreement.** Also plausible, and it would mean the method works best on
  the kind of small model the referees already called "a deliberately simplified classifier"
  (R1.5). That is a scope limitation and goes in the text.
- **The best-validation architecture is not `c16_32`.** Then `c16_32` is still the primary and the
  other is reported as a sensitivity analysis. Rule 1 above is not negotiable.
- **A different tau schedule gives better agreement.** We may adopt it only if it is also better on
  validation and on the binariness diagnostic, and the change is disclosed as having been made
  during revision. Better test agreement alone is not grounds.

## Cost and location

192 fits (168 architecture + 24 schedule) at roughly 360 s per fit, from the timings in
`results/select_grid.log`. About 5 hours wall on the laptop at 4 workers x 3 threads, or about half
an hour on stat-f01 at 45 concurrent. WeatherBench has so far been run **locally** because the
server's torch/numpy differ (2.14/2.5 vs 2.4/1.26); if this study runs on the server, item 5 of the
reporting list above is what establishes that the two environments agree, and it must pass before
any other number from the study is read.

## Amendments

**2026-11-20, before any cell ran.** The fourth architecture was written as `pool4`, pooling to
4x4, with a parameter count of 17,185. Both were wrong: the count was never computed (the real
figure is 5,921, since a 4x4x32 pooled map gives a 513-parameter head, not a 12,289-parameter one),
and pooling to 4x4 does not preserve the aspect ratio of the 8x16 feature map. Renamed `pool48` and
defined as an adaptive average pool to 4x8. Corrected before the first cell was run, so no result
was seen at the time of the change. The exact counts for all four arms were then computed from the
code and are the ones in the table above.

**2026-11-20, after 1 cell had run.** Run location changed from the laptop to stat-f01 at the
author's direction. This changes the nature of the replication control in item 5 of the reporting
list, and the change is recorded rather than hidden:

- The laptop is torch 2.4.1 / numpy 1.26.4; stat-f01 is torch 2.14.0+cpu / numpy 2.5.3 (captum 0.9.0
  on both). Fits across the two are therefore **not** expected to be bit-identical, so a server
  result that differs from the recorded `wb_final_1se_*` numbers is ambiguous between an environment
  effect and an architecture effect.
- Mitigation: the one cell that had already run on the laptop (`c16_32`, `fixed40`, fold 0,
  lam_sp = 0.1, lam_tv = 0.2) is retained in `results/jobs/arch_laptop_control/` and the server
  re-runs the same cell in `results/jobs/arch/`. The difference between those two cells is a direct
  measurement of the environment effect, which is strictly more information than the original
  single-environment control would have given.
- Before the laptop run was stopped, that cell had already reproduced the pre-existing recorded
  values **exactly** -- val AUROC 0.7949392727029966, test AUROC 0.7851311363622145, best epoch 18,
  Pearson 0.4571905871471083, all to the last digit. So the code changes of 2026-11-20 are
  established as behaviour-preserving independently of where the study runs; what remains open is
  only the torch/numpy difference.
- If the cross-environment difference turns out to be large relative to the differences between
  architectures, the architecture study is not comparable with the main WeatherBench results and
  must be re-run locally. That judgement is made on the control cell alone, before any arm
  comparison is read.

Also recorded from that control cell, since it bears on R2.S6/R2.S7 and is not an arm comparison:
at the selected epoch (18, tau = 1.082) the mask's **binariness is 0.000** -- not one cell lies more
than 0.10 from 0.5. The Section 2.4 "near-binary selection" language is contradicted at the primary
architecture and the selected configuration.
