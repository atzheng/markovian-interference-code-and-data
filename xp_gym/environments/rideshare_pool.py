"""A/B test between two pooling savings thresholds in the pooled dispatch environment."""
from or_gymnax.rideshare_pool import GreedyPolicy, ManhattanRidesharePoolDispatch

from xp_gym.environments.environment import XPEnvironment


class XPRidesharePoolDispatchEnv(XPEnvironment):
    def __init__(
        self,
        n_cars: int = 300,
        n_events: int = 500000,
        savings_threshold_A: float = 0.0,
        savings_threshold_B: float = 0.2,
        temperature: float = 0.1,
        **kwargs
    ):
        super().__init__(
            env=ManhattanRidesharePoolDispatch(
                n_cars=n_cars, n_events=n_events, **kwargs
            ),
            policy_A=GreedyPolicy(
                n_cars=n_cars,
                temperature=temperature,
                savings_threshold=savings_threshold_A,
            ),
            policy_B=GreedyPolicy(
                n_cars=n_cars,
                temperature=temperature,
                savings_threshold=savings_threshold_B,
            ),
        )
