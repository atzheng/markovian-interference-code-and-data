from typing import Tuple

from flax import struct
from chex import PRNGKey
from gymnax.environments.environment import EnvParams, EnvState
import jax

from xp_gym.observation import Observation


@struct.dataclass
class DesignInfo:
    """
    Information about the design at a given time step, which is ultimately
    wrapped into the Observation and passed to the Estimator.
    """

    p: float  # Probability of treatment assignment


@struct.dataclass
class DesignState:
    """
    Dynamic state of the experimental design. Stores nothing by default.
    """

    pass


@struct.dataclass
class Design:
    """
    Design class that holds the parameters of the experimental design.
    """

    def reset(self, rng: PRNGKey, env_params: EnvParams) -> DesignState:
        return DesignState()

    def update(self, state: DesignState, obs: Observation):
        return state

    def assign_treatment(
        self, design_state: DesignState, env_state: EnvState
    ) -> Tuple[bool, DesignInfo]:
        raise NotImplementedError()


@struct.dataclass
class ClusterDesignState(DesignState):
    # A single seed that determines cluster assignments throughout.
    rng: PRNGKey


@struct.dataclass
class ClusterDesignInfo:
    p: float  # Probability of treatment assignment at time t
    cluster_id: int  # Cluster ID for the observation at time t


@struct.dataclass
class ClusterRandomizedDesign(Design):
    """
    Base class for designs that assign clusters based on a treatment.
    """

    p: float

    def reset(self, rng: PRNGKey, env_params: EnvParams) -> ClusterDesignState:
        return ClusterDesignState(rng=rng)

    def get_cluster_id(self, design_state, env_state) -> int:
        """
        Returns the cluster ID for the current state.
        This method should be implemented by subclasses to return the appropriate cluster ID.
        """
        raise NotImplementedError()

    def assign_treatment(
        self, design_state: ClusterDesignState, env_state: EnvState
    ):
        cluster_id = self.get_cluster_id(design_state, env_state)
        new_rng = jax.random.fold_in(design_state.rng, cluster_id)
        z = jax.random.bernoulli(new_rng, self.p)
        return (
            z,
            ClusterDesignInfo(p=self.p, cluster_id=cluster_id),
        )


@struct.dataclass
class UnitRandomizedDesignState(ClusterDesignState):
    t: int


@struct.dataclass
class UnitRandomizedDesign(ClusterRandomizedDesign):
    def reset(self, rng: PRNGKey, env_params: EnvParams) -> ClusterDesignState:
        return UnitRandomizedDesignState(t=0, rng=rng)

    def get_cluster_id(self, _, env_state) -> bool:
        # Unique cluster at every time step
        return env_state.time

    def update(
        self, state: UnitRandomizedDesignState, obs: Observation
    ) -> UnitRandomizedDesignState:
        return UnitRandomizedDesignState(t=state.t + 1, rng=state.rng)
