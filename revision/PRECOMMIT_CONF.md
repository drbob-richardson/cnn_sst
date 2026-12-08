# Pre-commitment: fresh-seed confirmation of the W = 3 penalty warm-up

**Written 2026-11-24, before any cell of this study was run.** Nothing below is edited once the first
cell runs; corrections go in a dated amendment.

## Why

The W = 3 warm-up (PRECOMMIT_WARM.md) raised latitude-removed across-fold consistency 0.492 -> 0.637
and agreement 0.472 -> 0.498 on seeds 0 and 1. It is the best of roughly a dozen variants tried since
2026-11-23 (ENS readouts, five REG arms, three WARM arms), and was judged on the seeds that selected it.
This study tests it on seeds that played no part in that choice. Its result decides what the response
letter may say; it is not itself a further search.

## Design -- 312 fits

Identical to PRECOMMIT_WARM.md except the seeds: `c16_32`, 4x4, lam_sp = 0.1 (L1), lam_tv in
{0, 0.01, 0.05, 0.2, 0.5, 1.0}, 40 epochs, tau 2.0 -> 0.01 (`fixed40`), argmax epoch rule, 1-SE penalty
selection per (arm, seed, fold), trajectories recorded.

- **Seeds 2, 3, 4, 5** (never used for any WeatherBench fit of these arms).
- **Arms:** W = 0 (baseline) and W = 3. 2 x 4 x 6 x 6 = 288 gated fits.
- **Saliency:** ungated `c16_32`, same seeds, 24 fits.
- Code path: unchanged since the WARM anchor passed (server and local `common.py` / `reg_jobs.py`
  md5-identical, checked 2026-11-24). No new anchor is possible (fresh seeds have no saved cell).

## Primary test, fixed in advance

For each seed s, d_s = (W=3 minus W=0) latitude-removed across-fold consistency of the single-run R0
mask. **The warm-up is CONFIRMED if mean(d_s) > 0.03 AND d_s > 0 for at least 3 of the 4 seeds**, and
additionally mean agreement does not fall by more than 0.03 and mean test AUROC does not fall by more
than 0.01. Otherwise it is NOT CONFIRMED, and the WARM result is reported as a selected, unconfirmed
finding.

## Secondary, reported regardless

- Effect size against the original (seed 0-1) gain of +0.146.
- W = 3 single-run consistency vs saliency R0 consistency, and agreement vs saliency.
- Epoch-level running mean (R2e) for W = 3 vs saliency R2e, on consistency and agreement.
- Raw across-fold consistency, across-seed consistency (pairs among seeds 2-5), mean |z|, mask range,
  selected epoch, selected lam_tv.

## Predictions

1. Confirmed, with a smaller effect than on seeds 0-1 (regression to the mean): mean d_s in +0.05 to +0.12.
2. W = 3 single-run consistency within 0.05 of saliency's; agreement above saliency's.

## Compute

stat-gpu01 CPUs, `~/nnexp_venv`, torch 2.14.0+cpu, 30 workers x 3 threads.

## Amendments

(none)
