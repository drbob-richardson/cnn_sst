# Total-variation input masking (TV-Mask)

Code for **"Total-Variation Input Masking for Spatial Attribution, with Application to
Precipitation Forecasting"** (R. Richardson, Department of Statistics, BYU).

A TV-Mask is a single global input mask, trained jointly with a CNN. The mask multiplies the input
field, `x̃ = x ⊙ m`, with `m = E_K u` and tile values `u_k = σ(z_k / τ)`. The loss is the binary
cross-entropy plus an L1 penalty on the tile values and an L1 total-variation penalty on
differences between neighbouring tiles, both divided by the number of tiles `M`
(Equation 1 in the paper). The paper applies it to simulations with known signal regions and
to forecasting top-tercile precipitation from 500 hPa geopotential in WeatherBench 2.

Section S1 of the paper's Supporting Information collects the preprocessing, training, penalty grids, selection rule, attribution
settings, seeds and computing details for the main comparisons. The `PRECOMMIT_*.md` files give
the protocols for the additional studies. This README links the reported tables and figures to
their fitting and analysis scripts.

> **Earlier El Niño work.** The repository began as an El Niño (sea-surface temperature) project.
> That code is in `experiments/`, `saliency/`, `src/`, `notebooks/` and the `masking/sst_*.py`
> scripts. Those forecasting experiments are not part of this paper. The revision reuses the
> `MaskGate` helper class from `masking/sst_masking.py`, whose module also imports `src/data.py`.

## Layout

```
revision/   Pipeline for the revised comparisons and additional studies (start here)
  common.py        data folds, preprocessing, gates, networks, training loop, post-hoc maps
  faithfulness.py  deletion/insertion curves with conditional-Gaussian fill, block bootstrap
  sim_scenarios.py simulation scenarios (contiguous, fragmented, redundant) and training loop
  PRECOMMIT_*.md   analysis plans written before the corresponding runs
masking/    Gate classes and data download used by revision/, plus the original scripts
            (the descriptive penalty sweeps in Supporting Information S2 and S3 still use these)
results/, revision/results/   saved outputs (see below)
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every script from the repository root, for example `python revision/sim_run.py`. Results in
the paper were produced on CPU.

`requirements.txt` and `revision/environments/laptop.json` record the retained laptop environment
checked during the revision. They include Dask for the chunked xarray data reads. These are
snapshots of the available environment, rather than package manifests saved with each historical
fit. `revision/environments/server-recorded.json` lists the server versions retained in the
analysis notes and identifies the missing details. It is a partial record, not an installation
lock file.

To record another environment without training a model:

```bash
python revision/environment.py --json environment.json --requirements requirements-local.txt
```

## Data

The data are read anonymously from the public WeatherBench 2 bucket
(`gs://weatherbench2/datasets/era5/1959-2022-6h-64x32_equiangular_conservative.zarr`) and cached
in `results/`.

```bash
python masking/wb_pull.py                 # Z500, 2010-2021 -> results/wb_z500.npz
python -c "import masking.wb_precip as w; w.get_precip()"   # Pacific target -> results/wb_precip_box.npz
python revision/wb_pull_region2.py        # Central Europe target
```

The simulations generate their own data from the seed.

## Reproducing the tables and figures

Fits are cached per job, so an interrupted run resumes. Most runners take `--workers` and
`--threads`.

| Paper item | Script(s), in order | Output |
|---|---|---|
| Table 1, Table 2, Figure 1 (simulations) | `revision/sim_run.py --seeds 15`, then `revision/sim_summary.py`, `revision/fig_sim_maps.py` | `revision/results/sim_all.csv`, `revision/results/sim_summary.csv`, `revision/figures/sim_maps_revised.png` |
| Figure S1 (simulation penalty sweep, Supporting Information S2; summarized in Section 4.4) | `masking/sim_lambda_grid.py`, then `masking/sim_lambda_grid_fig.py` | `results/sim_lambda_grid.csv` |
| Table 3 (predictive skill), Table 6 (regions and leads) | `revision/wb_extra.py` | `revision/results/extra_all.csv` (tables are means by region and lead) |
| Table 4 (agreement), Table 5 (deletion and insertion), Table S1 (binary reference), Table 7 (across periods), Figure 2 | `revision/jobs.py select`, `revision/jobs.py select_ext`, `revision/jobs.py baselines`, then `revision/rule_1se.py`, `revision/analyze_wb.py --rule 1se`, `revision/fig_maps.py --rule 1se` | `revision/results/wb_final_1se_*.csv` |
| Table 7 (across initializations) | After the primary analysis above, run `revision/jobs.py seeds`, then `revision/seed_stability.py --rule 1se` | `revision/results/wb_seed_stability_1se.csv` |
| Figure S2 (application penalty sweep, Supporting Information S3; summarized in Section 5.6) | `masking/wb_precip_lambda.py --seeds 3`, then `masking/wb_precip_lambda_fig.py` | `results/wb_precip_lambda.csv`. Uses the original chronological split, as stated in the paper |
| Section 5.7, second region | `revision/eu_jobs.py`, then `revision/eu_summary.py` | `revision/results/eu_report.txt` |
| Section 5.7, fixed penalties | `revision/reg_jobs.py`, `revision/conf_jobs.py`, then `revision/fixlam_diag.py` | `revision/results/fixlam_report.txt` |
| Section 5.7 and Supporting Information S5, averaging fits and other stabilizers | `revision/nuis_jobs.py`, `revision/ard_jobs.py`, then `revision/nuis_summary.py` | `revision/results/nuis_report.txt` |
| Section 5.7 and Supporting Information S5, architectures | `revision/arch_jobs.py arch`, then `revision/cross_arch.py` | `revision/results/cross_arch.txt` |
| Section 5.7, consistency reference values | `revision/consistency_floor.py` | `revision/results/consistency_floor_report.txt` |
| Timings (Section 5.4) | `masking/timing.py` | `results/timing_wb.csv`, `results/timing_tiling.csv` |

The `PRECOMMIT_*.md` files record the analysis plan for each study before it was run. Studies
marked exploratory in their docstrings are reported in the paper as exploratory.

`sim_summary.py` checks the saved maps before averaging copy shares. An all-zero map has an
undefined copy share, so it is excluded from that mean. Its signal IoU still follows the stated
percentile rule and remains in the signal-IoU mean. The summary CSV records the number of valid
copy shares, including the 14 valid Grad-CAM maps in the redundant scenario.

The primary initialization comparison uses seeds 0 and 1. The fixed-penalty and second-region
stability studies use seeds 0 through 5. The architecture comparison uses seed 0 for each
architecture. The shared-mask ensemble uses seeds 100 through 105, the weight-noise variant uses
200 through 205, and the relevance-prior study uses 0 through 5. The simulations regenerate
their data and split for each seed from 0 through 14.

