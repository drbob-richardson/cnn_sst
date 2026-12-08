# Pre-commitment: does background-field smoothness change the TV-Mask vs gradient-method comparison?

**Written 2026-11-30, before any cell runs.** Nothing below is edited afterwards; corrections go in a dated
amendment. The result is reported in the paper whichever way it falls.

## Motivation

In the simulations (white-noise background) integrated gradients and gradient SHAP localize best (signal
IoU about 0.82, tied with the TV-Mask). On WeatherBench (a smooth Z500 field) they agree poorly with the
reference (Pearson 0.16) and anti-rank it. Hypothesis: when neighbouring pixels are strongly correlated they
become near-substitutes (a continuous form of Proposition 2), so gradient credit spreads off the true support,
while a smoothness prior matches the field. The opposite outcome (the TV-Mask degrading faster) is equally
possible and will be reported.

## Design (`revision/sim_smooth.py`)

- **One factor:** the background noise correlation length ell in {0, 2, 4, 8} pixels. Each sample's i.i.d.
  N(0, 0.5^2) background is passed through a Gaussian filter of standard deviation ell pixels (reflect
  boundary), then rescaled so its overall standard deviation is 0.5 again. ell = 0 is the existing simulation
  (verified bit-identical to `sim_scenarios.simulate`).
- **Everything else unchanged:** contiguous scenario, discs, distractors, XOR label, N = 500, 60/20/20 split,
  all 13 methods, the same grids and the same 1-SE validation rule (`sim_run.run_cell`), 50 epochs.
- **Seeds 1000-1014, shared across the four levels**, so each seed's base noise is the same and only its
  smoothness changes (paired design). 60 cells.
- **Known confound:** smoother noise makes the disc-average label noisier, so the task gets harder with ell.
  F1 and accuracy are reported at each level; no correction is applied.

## Primary test

Per seed s and level ell: gap(s, ell) = signal IoU of **TV-Mask pixel** minus max(signal IoU of integrated
gradients, signal IoU of gradient SHAP) for that seed. TV-Mask pixel is the primary because it is the
simulation's reference arm (`RESPONSE_TRACKER.md`, revised simulation); other tilings are secondary.

**PASS** requires: mean over seeds of gap(s, 8) - gap(s, 0) > 0 AND one-sided paired Wilcoxon p < 0.05 (n = 15).

## Secondary, reported regardless

- Gap at each level; Spearman correlation of gap with ell over all 60 cells.
- Every method's signal IoU, distractor IoU, F1, accuracy at each level; TV-Mask 2x2 and 4x4 gaps.
- Across-seed map consistency at each level (same definition as `sim_consistency.py`).
- Selected (lam_sp, lam_tv) for the TV-Mask at each level.

## Licence

- PASS: "the TV-Mask's localization advantage over gradient methods grows with background smoothness" may be
  stated as a conditional, simulation-based result, and offered as one explanation of the simulation /
  WeatherBench discrepancy. It does not license a general superiority claim.
- FAIL: reported as a negative result; the discrepancy stays unexplained in the text.

## Compute

stat-f01 (stat-f03 if busy), `~/nnexp_venv`, detached. Outputs `results/sim_smooth/`, report
`results/sim_smooth_report.txt`.

## Amendments

(none)
