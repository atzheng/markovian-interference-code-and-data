# Experiments for the Differences-in-Q (DQ) paper

Code and saved results for "Markovian Interference in Experiments" by Vivek F. Farias, Andrew A. Li,
Tianyi Peng and Andrew Zheng, accepted at *Management Science* (MS-DSC-23-01137):

| Paper | Content | Files | Section |
|---|---|---|---|
| Figure 3 | Rental model, N = 5000, lambda = 1 | `synthetic-distributions.pdf`, `synthetic.pdf` | [Rental model](#rental-model) |
| Figure 4 | Ride-hailing simulator | `rideshare-distributions.pdf`, `ridesharing.pdf` | [Ride-hailing](#ride-hailing) |
| Figure 5 | Plug-in standard deviation of DQ | `distribution.pdf` | [Plug-in variance](#plug-in-variance) |
| Figure 6 | Rental model, N = 5000, lambda = 10 | `synthetic-high-lambda-boxplot.jpg`, `synthetic-high-lambda-curve.jpg` | [Rental model](#rental-model) |
| Figure 7 | Rental model, RMSE for N = 3 to 10 | `small-N.pdf` | [Rental model](#rental-model) |
| Figure 8 | Rental model, RMSE for varying delta | `N-by-delta.pdf` | [Rental model](#rental-model) |

Figures 1 and 2 are diagrams. Figures 5 to 8 are in the online appendix.

## Setup

The ride-hailing and rental experiments use:

- [uv](https://docs.astral.sh/uv/), which also runs Snakemake (no install needed)
- R with `ggplot2`, `dplyr`, `tidyr`, `readr` and `purrr`

Each section lists what else it needs. To rebuild Figures 3, 4, 6, 7 and 8 from the saved
results, in under a minute and without a GPU:

```bash
uvx --python 3.12 snakemake==9.27.2 saved_figures saved_rental_figures
```

Figures are written to `saved_figures/`. Each job fails if its summary tables differ
from the saved ones by more than rounding.

To rerun these experiments, leave out the target (add `-n` to see the plan first). Results go to `results/`
and figures to `figures/`:

```bash
uvx --python 3.12 snakemake==9.27.2
```

To check the whole pipeline at toy size on a CPU, after the setup in both sections (a few minutes;
the numbers are meaningless):

```bash
JAX_PLATFORMS=cpu uvx --python 3.12 snakemake==9.27.2 --configfile smoke.yaml --resources gpu=4
```

Run sizes are in `config.yaml`.

## Ride-hailing

**Figure 4**: a simulator of Manhattan ride-hailing with one control policy (savings threshold 20%),
three treatments (26%, 15%, 2.5%), and the Naive, TSRI-1, TSRI-2, OPE-LSTD, OPE-GTD, OPE-TD and DQ
estimators.

**Also needs:** `uv sync` for CPU or `uv sync --group cuda` for an NVIDIA GPU, and the DejaVu Sans
font. The trip data and travel-time matrix (about 220 MB) download automatically on first use
(see [Data](#data)).

```bash
uvx --python 3.12 snakemake==9.27.2 saved_figures    # from saved results, about 15 seconds
uvx --python 3.12 snakemake==9.27.2 figures          # rerun the simulations
```

The published runs used one NVIDIA A100 per job. Simulations run one at a time by default
(`profiles/default/config.yaml`). Estimator settings are in `conf/`.

| Rule | Runs | What it does |
|---|---|---|
| `truth` | 4 | Average reward under each threshold: 128 simulations of 500,000 requests |
| `market_balance` | 1 | Measures lambda/mu for the two-sided design (recorded in `conf/tsri.yaml`; run only with the full rerun) |
| `estimate` | 12 | 4 estimator jobs x 3 treatments: 50 trajectories of 500,000 requests |
| `ate`, `figures` | 1 each | Combine the results and draw the figure |

### Data

The simulator uses two files from the
[`initial-release`](https://github.com/atzheng/nyc-taxi-simulator-data/releases/tag/initial-release)
of `atzheng/nyc-taxi-simulator-data`. Their MD5 sums are checked on download.

| File | Content | MD5 |
|---|---|---|
| `manhattan-trips.parquet` | 2,981,130 yellow-taxi trips within Manhattan, September 2024: request time, pickup and drop-off node, trip distance, fare | `653f0d7d28348a3e998fdb38ef00ef47` |
| `manhattan-distances.npy` | Shortest-path travel times in seconds between the 4,333 nodes of the Manhattan road network, at 9 m/s | `95fda63cbed95bdb094f3b76baa7c7b4` |

They are built from public sources:

- [TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for yellow taxis,
  September 2024, and the taxi zone map from the same page
- [Manhattan street network](https://www.kaggle.com/datasets/crailtap/street-network-of-new-york-in-graphml)
  from OpenStreetMap (Open Database License)

The TLC records give only the taxi zone of each pickup and drop-off, so each is placed at a random node
in its zone. To rebuild the files, follow the README of
[that repository](https://github.com/atzheng/nyc-taxi-simulator-data); also install `pyarrow`, which its
`poetry.lock` omits. This takes about 20 minutes on a laptop.

### Checks

```bash
# start of two trajectories against the saved results, a minute or two each
JAX_PLATFORMS=cpu uv run --no-sync python scripts/check_simulator.py dq 0.025
JAX_PLATFORMS=cpu uv run --no-sync python scripts/check_simulator.py ope_td 0.025 --checkpoint 2

JAX_PLATFORMS=cpu uv run --no-sync pytest
```

### Notes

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
- **Names.** The figure labels DQ(kappa) as `LSTD-DQ(λ)`.

## Rental model

**Figures 3, 6, 7 and 8**: the stylized rental market of Johari et al. (2022), a birth-death chain on
the number of available listings. Figures 3 and 6 compare the Naive, TSRI-1, TSRI-2, OPE-LSTD, OPE-TD
and DQ estimators; Figures 7 and 8 compare Naive, OPE-LSTD and DQ.

**Also needs:** [Julia](https://julialang.org) 1.10 or later (standard library only, nothing to
install). No GPU and no `uv sync`.

```bash
uvx --python 3.12 snakemake==9.27.2 saved_rental_figures   # from saved results, seconds
uvx --python 3.12 snakemake==9.27.2 rental                 # rerun, a few minutes on 4 cores
```

| Figure | Settings in `config.yaml` | What varies |
|---|---|---|
| 3 | `main` | |
| 6 | `high_lambda` | |
| 7 | `N3_v0.395`, `N4_v0.395`, `N5_v0.395`, `N10_v0.395` | Number of listings N |
| 8 | `N10_v0.355`, `N10_v0.395`, `N10_v0.435`, `N10_v0.475` | Treatment utility, and so delta |

Each setting has 100 trajectories. `rental_summary.csv` lists the final estimates, their errors, and
the limit of each estimator.

### Checks

```bash
julia --threads=4 rental/test.jl    # under a minute
```

### Notes

- **Time.** One step is one event of the uniformized chain, which has N (lambda + mu) events per unit
  of the continuous time used by Johari et al. Figure 3 runs 10^8 steps = 10^4 time units; Figure 6
  runs 10^7 steps, about 180 time units. Figures 3 and 6 show continuous time, Figures 7 and 8 show
  steps.
- **N** is the number of listings; the chain has N + 1 states, 0..N.
- **delta** is the increase in the probability that an arriving customer rents when all listings are
  available. The largest total variation distance between the treatment and control transitions
  (`delta_tv`) is lambda / (lambda + mu) times this: half of it when lambda = mu.
- **True effects** come from the exact stationary distribution on all states 0..N.
- **Limits** are exact except for TSRI, which uses the fluid approximation (error O(1/N)).
- **Ridge.** Figures 3 and 6 use a ridge penalty of 0.1 for DQ and none for OPE-LSTD. Figures 7 and 8
  use 1e-7 for both, for numerical stability. OPE-LSTD is sensitive to this choice: a larger penalty
  lowers its error substantially. We leave OPE-LSTD unregularized in Figures 3 and 6 because a penalty
  would make it a biased estimator.
- **Undefined estimates.** Where a short trajectory makes the LSTD system singular, the estimate is
  counted as 0.
- **Shared seeds.** All settings use seeds 1 to 100, so errors are correlated across panels.

## Plug-in variance

**Figure 5**: a check of the plug-in standard deviation of the DQ estimator on the rental model with 10
states. It simulates 1,000 trajectories of 50,000 steps and compares the standardized estimates with
N(0, 1).

**Needs only** Python with numpy and matplotlib. It is not part of the Snakemake pipeline and takes a
few seconds:

```bash
cd inference_check
uv run --no-project --python 3.11 --with numpy==1.26.3 --with matplotlib==3.10.3 python plugin_variance.py
```

This writes `distribution.pdf` and prints the coverage of the confidence intervals. The output behind
the published figure is in `plugin_variance.log`.

## Layout

| Path | Used by | Content |
|---|---|---|
| `or_gymnax/` | Ride-hailing | Simulator, copied unchanged from `atzheng/or-gymnax`, commit `5c5d050` |
| `xp_gym/` | Ride-hailing | Designs and estimators, from `atzheng/xp_gym`, commit `33d1ce4`, trimmed to what these experiments use |
| `conf/`, `tests/` | Ride-hailing | Estimator settings, tests |
| `rental/` | Rental model | Simulator, estimators, exact limits and tests |
| `inference_check/` | Plug-in variance | Script and log for Figure 5 |
| `scripts/` | Both | `rental_plots.R` draws the rental-model figures; the rest is for ride-hailing |
| `saved_results/` | Both | Saved runs, trimmed to the columns used here; rental model in `saved_results/rental/` |
