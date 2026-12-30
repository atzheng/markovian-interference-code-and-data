# Ride-hailing experiments for the Differences-in-Q (DQ) paper

Reproduces the ride-hailing section of the paper (the ride-hailing figure and its appendix): one
control policy (savings threshold 20%), three treatments (26%, 15%, 2.5%), and the Naive, TSRI-1,
TSRI-2, OPE-LSTD, OPE-GTD, OPE-TD and DQ estimators.

**Not included:** the rental-model experiments and the plug-in variance study.

## Setup

- [uv](https://docs.astral.sh/uv/): `uv sync` for CPU, `uv sync --group cuda` for an NVIDIA GPU
- R with `ggplot2`, `dplyr`, `tidyr`, `readr`, `purrr`, and the DejaVu Sans font
- Snakemake, run through uv below; no install needed

The trip data and travel-time matrix (about 220 MB) download automatically on first use.

## Rebuild the published figures from saved results

```bash
uvx --python 3.12 snakemake==9.27.2 saved_figures
```

Takes about 15 seconds, needs no GPU, and writes to `saved_figures/`. The job fails if the summary
or RMSE table differs from the published one.

## Rerun the experiments

```bash
uvx --python 3.12 snakemake==9.27.2 -n    # show the plan
uvx --python 3.12 snakemake==9.27.2       # run everything
```

Results go to `results/` and figures to `figures/`. The published runs used one NVIDIA A100 per job.
Simulations run one at a time by default (`profiles/default/config.yaml`).

| Rule | Runs | What it does |
|---|---|---|
| `truth` | 4 | Average reward under each threshold: 128 simulations of 500,000 requests |
| `market_balance` | 1 | Measures lambda/mu for the two-sided design |
| `estimate` | 12 | 4 estimator jobs x 3 treatments: 50 trajectories of 500,000 requests |
| `ate`, `figures` | 1 each | Combine the results and draw the figures |

Estimator settings are in `conf/`, run sizes in `config.yaml`.

## Checks

```bash
# whole pipeline at toy size on a CPU, a few minutes; the numbers are meaningless
JAX_PLATFORMS=cpu uvx --python 3.12 snakemake==9.27.2 --configfile smoke.yaml --resources gpu=4

# start of two trajectories against the saved results, a minute or two each
JAX_PLATFORMS=cpu uv run --no-sync python scripts/check_simulator.py dq 0.025
JAX_PLATFORMS=cpu uv run --no-sync python scripts/check_simulator.py ope_td 0.025 --checkpoint 2

JAX_PLATFORMS=cpu uv run --no-sync pytest
```

## Notes

- **Exact repeatability.** Seeds are fixed, but full reruns may not match the saved numbers digit
  for digit: small floating-point differences between devices can change a dispatch decision and
  then the rest of the trajectory. The saved OPE-TD run at treatment 26% already follows different
  trajectories from the other saved runs with the same seed.
- **Tuning.** The first 10 trajectories are for tuning and the other 40 are reported. Each
  estimator uses the setting with the lowest error on the largest-effect experiment. DQ is the
  exception: it is fixed at kappa = 0.8 and ridge 1e-4, as reported in the paper. `tuning.csv`
  lists the tuning error of every candidate in every experiment.
- **True effects.** `saved_results/ate.csv` holds the published values, not the raw truth runs. A
  full rerun recomputes them.
- **Names.** The figures label DQ(kappa) as `LSTD-DQ(λ)`.

## Layout

`or_gymnax/` is the simulator (copied unchanged from `atzheng/or-gymnax`, commit `5c5d050`).
`xp_gym/` holds the designs and estimators (from `atzheng/xp_gym`, commit `33d1ce4`, trimmed to what
these experiments use). `saved_results/` holds the published runs, trimmed to the columns used here.
