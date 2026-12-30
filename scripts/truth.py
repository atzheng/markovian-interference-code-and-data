"""Average reward per request when every request uses one savings threshold.

Seeds are shared across thresholds (common random numbers), so differences between
the outputs for two thresholds are paired by environment.
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from xp_gym.environments.rideshare_pool import XPRidesharePoolDispatchEnv
from xp_gym.io import to_csv

ap = argparse.ArgumentParser()
ap.add_argument("--control", type=float, default=0.2)
ap.add_argument("--threshold", type=float, required=True)
ap.add_argument("--n-envs", type=int, default=128)
ap.add_argument("--n-steps", type=int, default=500_000)
ap.add_argument("--chunk", type=int, default=10_000)
ap.add_argument("--n-events", type=int, default=500_000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert a.n_steps % a.chunk == 0

env = XPRidesharePoolDispatchEnv(n_cars=300, n_events=a.n_events,
                                 savings_threshold_A=a.control, savings_threshold_B=a.threshold)
p0 = env.default_params
params = p0.replace(env_params=p0.env_params.replace(
    max_active_trips=2, max_groups=1, max_ghosts_per_group=1, ghost_max_lifespan=1))


def run_chunk(state, keys):
    def f(s, k):
        _, k2 = jax.random.split(k)
        _, s, r, _, _ = env.step(k2, s, jnp.int32(1), params)
        return s, r
    state, r = jax.lax.scan(f, state, keys)
    return state, r.sum()


vchunk = jax.jit(jax.vmap(run_chunk))
keys = jax.random.split(jax.random.PRNGKey(0), a.n_envs)
_, state = jax.vmap(env.reset, in_axes=(0, None))(keys, params)
step_keys = jax.vmap(lambda k: jax.random.split(k, a.n_steps))(keys)
total = np.zeros(a.n_envs)
for c in range(a.n_steps // a.chunk):
    state, r = vchunk(state, step_keys[:, c * a.chunk:(c + 1) * a.chunk])
    total += np.asarray(r, np.float64)
reward = total / a.n_steps
print(f"threshold {a.threshold}: average reward {reward.mean():.4f}")
to_csv(pd.DataFrame(dict(threshold=a.threshold, env=np.arange(a.n_envs), reward=reward)), a.out)
