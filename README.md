# Experiments for the Differences-in-Q (DQ) paper

Two sets of experiments: the ride-hailing simulator, described first, and the
[rental model](#rental-model).

The ride-hailing part reproduces the ride-hailing section of the paper (the ride-hailing figure and its appendix): one
control policy (savings threshold 20%), three treatments (26%, 15%, 2.5%), and the Naive, TSRI-1,
TSRI-2, OPE-LSTD, OPE-GTD, OPE-TD and DQ estimators.

**Not included:** the plug-in variance study.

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
uvx --python 3.12 snakemake==9.27.2       # run everything, rental model included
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

## Rental model

The stylized rental market of Johari et al. (2022): the N = 5000 example (lambda = 1 in the main
text, lambda = 10 in the appendix) and the small-N comparison of Naive, OPE and DQ. Needs
[Julia](https://julialang.org) 1.10 or later (standard library only, nothing to install) and the R
packages above. No GPU.

```bash
uvx --python 3.12 snakemake==9.27.2 saved_rental_figures   # figures from saved results, seconds
uvx --python 3.12 snakemake==9.27.2 rental                 # rerun, a few minutes on 4 cores
julia --threads=4 rental/test.jl                           # checks
```

| Figure | Settings in `config.yaml` |
|---|---|
| `synthetic-distributions.pdf`, `synthetic.pdf` | `main` |
| `synthetic-high-lambda-boxplot.jpg`, `synthetic-high-lambda-curve.jpg` | `high_lambda` |
| `small-N.pdf` | `N3_v0.395`, `N4_v0.395`, `N5_v0.395`, `N10_v0.395` |
| `N-by-delta.pdf` | the four `N10_*` settings |

`rental_summary.csv` lists the final estimates, their errors, and the limit of each estimator.

- **New runs.** This is a faster rewrite of the original code, and the saved results are its
  output, so the figures are not digit-for-digit copies of earlier versions.
- **Time.** One step is one event of the uniformized chain, which has N (lambda + mu) events per unit
  of the continuous time used by Johari et al. `main` runs 10^8 steps = 10^4 time units;
  `high_lambda` runs 10^7 steps, about 180 time units. The N = 5000 figures show continuous time,
  the small-N figures show steps.
- **True effects** come from the exact stationary distribution on all states 0..N.
- **delta** on the panels is the increase in the probability that an arriving customer rents when
  all listings are available. The largest total variation distance between the treatment and control
  transitions (`delta_tv`) is lambda / (lambda + mu) times this: half of it when lambda = mu.
- **N** is the number of listings; the chain has N + 1 states, 0..N.
- **Limits** are exact except for TSRI, which uses the fluid approximation (error O(1/N)).
- **Undefined estimates.** Where a short trajectory makes the LSTD system singular, the estimate is
  counted as 0.
- **Shared seeds.** All settings use seeds 1 to 100, so errors are correlated across panels.

## Layout

`or_gymnax/` is the simulator (copied unchanged from `atzheng/or-gymnax`, commit `5c5d050`).
`xp_gym/` holds the designs and estimators (from `atzheng/xp_gym`, commit `33d1ce4`, trimmed to what
these experiments use). `saved_results/` holds the published runs, trimmed to the columns used here.
`rental/` holds the rental model, its estimators and tests.
