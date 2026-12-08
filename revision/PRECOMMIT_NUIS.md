# Pre-commitment: screening rule for the nuisance-integration exploration, and its confirmation

**Written 2026-11-24, while the exploratory runs (`nuis_jobs.py`, `ard_jobs.py`; Pacific, lead 2, fixed
lambda_tv = 0.2) were running and before any of their results were seen.** Nothing below is edited
afterwards; corrections go in a dated amendment. The author has authorised launching the confirmation
unattended if the screening rule passes.

## Part A: screening rule (applied to `results/nuis_report.txt`)

Consistency means latitude-removed across-fold consistency, averaged over 6 replicates. R0 is the
argmax-epoch readout, and the comparators are the rows of the same report.

- **SG5 (shared-gate ensemble, K = 5) is PROMISING if all three hold:**
  - consistency is at least that of "TV fixed 0.2 avg5 R0" + 0.03, i.e. it beats post-hoc averaging of
    5 runs at equal compute;
  - agreement is at least that of avg5 − 0.02;
  - test AUROC is at least that of the single run − 0.01.
- **LGV (Langevin, K = 1) is PROMISING if all three hold:**
  - consistency is at least that of "TV fixed 0.2 single R0" + 0.05;
  - agreement is at least that of the single run − 0.02;
  - test AUROC is at least that of the single run − 0.01.
- **ARD or ARDs is PROMISING if both hold:**
  - consistency is at least that of "saliency single R0" + 0.03;
  - agreement is above that of saliency single R0.

  If both ARD variants pass, only the one with the higher consistency goes forward.

Arms that are not promising are reported as negative exploratory results and are not confirmed. If no
arm is promising, nothing is launched.

## Part B: confirmation (run only for promising arms)

**Data never fitted under this pipeline:** lead 3 days, in both regions (Pacific and Central Europe).
Same folds, buffers and train-only preprocessing. Fresh seeds.

**Fits per region:**
- Comparators, always run:
  - 6 single TV-Mask fits at fixed lambda_tv = 0.2 (seeds 300-305);
  - 6 ungated fits (seeds 300-305), which supply saliency and the ARD checkpoints.
- Arms, run only if promising:
  - SG5 (seeds 400 + r);
  - LGV (seeds 500 + r);
  - ARD on the ungated checkpoints.
- Every arm uses 6 replicates x 6 folds. Settings are as in the exploration otherwise: c16_32, 4x4 tiles,
  lam_sp 0.1, lam_tv 0.2, 40 epochs, fixed40, argmax epoch.

**Tests.** Units are (region, replicate), so there are 12 units. Readout is R0; consistency is latitude-removed
across-fold consistency within a unit.

| arm | d_u = arm minus | PASS requires |
|---|---|---|
| SG5 | the leave-one-out average of the other 5 single TV-Mask runs in the same region | mean d > 0.03, d > 0 in at least 8/12 units, mean agreement difference > −0.02, mean test-AUROC difference vs single runs > −0.01 |
| LGV | single TV-Mask run r | same thresholds as SG5 |
| ARD | saliency from the same checkpoint | mean d > 0.03, d > 0 in at least 8/12 units, mean agreement difference > 0 |

**Secondary, reported regardless:**
- R2e readouts;
- the per-region breakdown;
- across-replicate consistency;
- the same comparisons against saliency;
- the variance decomposition at lead 3.

**Licence.**
- A confirmed arm may be described as a stabilising estimator, with both the exploration and the
  confirmation reported.
- An arm that is not confirmed is reported as a selected, unconfirmed exploratory finding.

## Compute

stat-f03 (or stat-f01 if f03 is busy), `~/nnexp_venv`, detached.

## Amendments

(none)
