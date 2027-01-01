configfile: "config.yaml"

RES, FIG, PY = config["results"], config["figures"], config["python"]
CONTROL, TREATMENTS = config["control"], config["treatments"]
JOBS = ["dq", "ope_lstd_gtd", "ope_td", "tsri"]
RENTAL = config["rental"]
RENTAL_FIGURES = ["synthetic-distributions.pdf", "synthetic.pdf", "synthetic-high-lambda-boxplot.jpg",
                  "synthetic-high-lambda-curve.jpg", "small-N.pdf", "N-by-delta.pdf",
                  "rental_summary.csv"]


def rental_args(w):
    return " ".join(f"{k}={v}" for k, v in RENTAL[w.setting].items())


wildcard_constraints:
    job="|".join(JOBS),
    B=r"[\d.]+",
    setting="|".join(RENTAL),


rule all:
    input:
        f"{FIG}/rideshare-distributions.pdf",
        f"{FIG}/ridesharing.pdf",
        f"{RES}/market_balance.csv",
        expand(f"{FIG}/{{f}}", f=RENTAL_FIGURES),


# Average reward when every request uses one threshold (ground truth).
rule truth:
    output:
        f"{RES}/truth_{{B}}.csv",
    params:
        **config["truth"],
    resources:
        gpu=1,
    shell:
        "{PY} scripts/truth.py --control {CONTROL} --threshold {wildcards.B}"
        " --n-envs {params.n_envs} --n-steps {params.n_steps} --chunk {params.chunk} --out {output}"


rule ate:
    input:
        control=f"{RES}/truth_{CONTROL}.csv",
        treatments=expand(f"{RES}/truth_{{B}}.csv", B=TREATMENTS),
    output:
        f"{RES}/ate.csv",
    shell:
        "{PY} scripts/ate.py {output} {input.control} {input.treatments}"


# lambda/mu, used to set the two-sided design (value recorded in conf/tsri.yaml).
rule market_balance:
    output:
        f"{RES}/market_balance.csv",
    params:
        **config["market_balance"],
    resources:
        gpu=1,
    shell:
        "{PY} scripts/market_balance.py --control {CONTROL} --n-steps {params.n_steps}"
        " --burn-in {params.burn_in} --out {output}"


# One estimator family on one experiment: 50 trajectories of 5e5 requests.
rule estimate:
    input:
        "conf/{job}.yaml",
    output:
        f"{RES}/{{job}}_B{{B}}.csv",
    params:
        overrides=lambda w: config["overrides"][w.job],
    resources:
        gpu=1,
    shell:
        "{PY} scripts/run.py --config-name={wildcards.job}"
        " env.savings_threshold_A={CONTROL} env.savings_threshold_B={wildcards.B}"
        " run.output_path={output} {params.overrides}"


rule figures:
    input:
        f"{RES}/ate.csv",
        expand(f"{RES}/{{job}}_B{{B}}.csv", job=JOBS, B=TREATMENTS),
    output:
        expand(f"{FIG}/{{f}}", f=["rideshare-distributions.pdf", "ridesharing.pdf", "summary.csv",
                                  "rmse_vs_t.csv", "tuning.csv"]),
    params:
        n_tune=config["n_tune"],
    shell:
        "Rscript scripts/plots.R {RES} {FIG} {params.n_tune}"


# Rebuild the published figures from the shipped results (no simulation, no GPU).
rule saved_figures:
    input:
        "saved_results/ate.csv",
        expand("saved_results/{job}_B{B}.csv.gz", job=JOBS, B=["0.26", "0.15", "0.025"]),
        summary="saved_results/expected_summary.csv",
        rmse="saved_results/expected_rmse_vs_t.csv",
    output:
        expand("saved_figures/{f}", f=["rideshare-distributions.pdf", "ridesharing.pdf",
                                       "summary.csv", "rmse_vs_t.csv", "tuning.csv"]),
    shell:
        "Rscript scripts/plots.R saved_results saved_figures 10"
        " && Rscript scripts/compare_tables.R saved_figures/summary.csv {input.summary}"
        " && Rscript scripts/compare_tables.R saved_figures/rmse_vs_t.csv {input.rmse}"


# ---------------------------------------------------------------- rental model (CPU, Julia)

# Only the rental-model figures.
rule rental:
    input:
        expand(f"{FIG}/{{f}}", f=RENTAL_FIGURES),


# Exact ATE and the limit of each estimator.
rule rental_truth:
    input:
        "rental/rental.jl",
    output:
        f"{RES}/rental/{{setting}}_truth.csv",
    params:
        args=rental_args,
    shell:
        "julia rental/truth.jl {output} {params.args}"


rule rental_estimate:
    input:
        "rental/rental.jl",
    output:
        f"{RES}/rental/{{setting}}.csv",
    params:
        args=rental_args,
        seeds=config["rental_seeds"],
    threads: 4
    shell:
        "julia --threads={threads} rental/run.jl {output} {params.args} seeds={params.seeds}"


rule rental_figures:
    input:
        expand(f"{RES}/rental/{{s}}{{x}}.csv", s=RENTAL, x=["", "_truth"]),
    output:
        expand(f"{FIG}/{{f}}", f=RENTAL_FIGURES),
    shell:
        "Rscript scripts/rental_plots.R {RES}/rental {FIG}"


# Rebuild the rental-model figures from the shipped results (no simulation).
rule saved_rental_figures:
    input:
        expand("saved_results/rental/{s}.csv.gz", s=RENTAL),
        expand("saved_results/rental/{s}_truth.csv", s=RENTAL),
        summary="saved_results/rental/expected_summary.csv",
    output:
        expand("saved_figures/{f}", f=RENTAL_FIGURES),
    shell:
        "Rscript scripts/rental_plots.R saved_results/rental saved_figures"
        " && Rscript scripts/compare_tables.R saved_figures/rental_summary.csv {input.summary}"
