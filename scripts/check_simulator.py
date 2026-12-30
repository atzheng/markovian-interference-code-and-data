"""Rerun a few trajectories to an early checkpoint (every 10,000 requests) and compare with
saved_results/.  Runs on a CPU in about a minute: python scripts/check_simulator.py dq 0.025
"""
import argparse

import jax
import numpy as np
import pandas as pd
from hydra import compose, initialize
from hydra.utils import instantiate

from xp_gym.simulator import init_carry, step_n_and_estimate

ap = argparse.ArgumentParser()
ap.add_argument("job", choices=["dq", "ope_lstd_gtd", "ope_td", "tsri"])
ap.add_argument("B")
ap.add_argument("--n-envs", type=int, default=2)
ap.add_argument("--checkpoint", type=int, default=1, help="use 2 for ope_td, which starts after the first")
a = ap.parse_args()

with initialize(version_base=None, config_path="../conf"):
    cfg = compose(a.job, overrides=[f"env.savings_threshold_B={a.B}", "run.output_path=unused"])
env, design = instantiate(cfg.env), instantiate(cfg.design)
estimators = {k: instantiate(v) for k, v in cfg.estimators.items()}
p0 = env.default_params
params = p0.replace(env_params=p0.env_params.replace(**cfg.env_params.env_params))

trial_key = jax.random.split(jax.random.PRNGKey(cfg.run.seed), cfg.run.num_trials)[0]
keys = jax.random.split(trial_key, cfg.run.n_envs)[:a.n_envs]
n = cfg.run.estimate_every_n_steps


def run_to_checkpoint(key):
    chunk_keys = jax.random.split(key, cfg.run.n_steps // n)
    carry = init_carry(estimators, design, env, params, key)
    for i in range(a.checkpoint):
        carry, est = step_n_and_estimate(estimators, design, env, params, carry, chunk_keys[i], n=n)
    return est


new = jax.jit(jax.vmap(run_to_checkpoint))(keys)
cols = {}
for k, est in estimators.items():
    if hasattr(est, "labels"):
        cols.update({f"{k}_{lab}": np.asarray(new[k])[:, j] for j, lab in enumerate(est.labels)})
    else:
        cols[k] = np.asarray(new[k])
saved = pd.read_csv(f"saved_results/{a.job}_B{a.B}.csv.gz")
saved = saved[(saved.trial == 0) & (saved.steps == (a.checkpoint - 1) * n)].sort_values("env_id").iloc[:a.n_envs]
rows = [dict(column=c, new=cols[c][e], saved=saved[c].iloc[e])
        for c in saved.columns if c in cols for e in range(a.n_envs)]
df = pd.DataFrame(rows)
df["rel_diff"] = (df.new - df.saved).abs() / df.saved.abs().clip(lower=1e-6)
print(df.to_string(index=False))
