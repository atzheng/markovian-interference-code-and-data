"""Market balance lambda/mu under the control policy: fleet utilization / fraction served.

conf/tsri.yaml uses the resulting value, 1.618.
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from or_gymnax.rideshare_pool import obs_to_state
from xp_gym.environments.rideshare_pool import XPRidesharePoolDispatchEnv
from xp_gym.io import to_csv

ap = argparse.ArgumentParser()
ap.add_argument("--control", type=float, default=0.2)
ap.add_argument("--n-steps", type=int, default=500_000)
ap.add_argument("--burn-in", type=int, default=1500)
ap.add_argument("--out", required=True)
a = ap.parse_args()

env = XPRidesharePoolDispatchEnv(n_cars=300, n_events=500_000,
                                 savings_threshold_A=a.control, savings_threshold_B=a.control)
p0 = env.default_params
params = p0.replace(env_params=p0.env_params.replace(
    max_active_trips=2, max_groups=1, max_ghosts_per_group=1, ghost_max_lifespan=1))
_, state = env.reset(jax.random.PRNGKey(0), params)


@jax.jit
def run(state, keys):
    def f(s, k):
        obs, s, _, _, info = env.step(k, s, jnp.array(0), params)
        event, _, times = obs_to_state(300, 4, obs)
        busy = (times.max(axis=1) > event.t).sum()
        return s, (busy, info["action_A"].reshape(-1)[0] >= 0)
    return jax.lax.scan(f, state, keys)[1]


busy, served = (np.asarray(x)[a.burn_in:] for x in
                run(state, jax.random.split(jax.random.PRNGKey(1), a.n_steps)))
util, frac = busy.mean() / 300, served.mean()
df = pd.DataFrame([dict(utilization=util, served=frac, market_balance=util / frac)])
print(df.to_string(index=False))
to_csv(df, a.out)
