"""Datasets simulated in memory from a vector field."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import ArrayLike, Float
from ott.utils import batched_vmap

from neighborwatch.continuous import AbstractVectorField, solve_ode, SolverConfig

from .dataset import TimeSeriesDataset


def generate_ode_dataset(
    ode: AbstractVectorField,
    t_burnin: float,
    t_span: tuple[float, float],
    dt: float,
    n_data: int | None,
    u0: Float[ArrayLike, "n_data dim"] | None = None,
    *,
    seed: int,
    batch_size: int | None = None,
    solver_config: SolverConfig,
) -> TimeSeriesDataset:
    """Trajectories of `ode`, from initial states that are first run for `t_burnin`
    so that a chaotic system reaches its attractor.

    **Arguments:**

    - `ode`: the vector field.
    - `t_burnin`: the time each initial state is run before the recorded trajectory.
    - `t_span`: the start and the end of the recorded times.
    - `dt`: the step between recorded times.
    - `n_data`: the number of trajectories from standard normal initial states, or
        `None` when `u0` is given.
    - `u0`: the initial states, or `None` when `n_data` is given.
    - `seed`: the seed of the key that draws the standard normal initial states.
    - `batch_size`: the number of trajectories solved at once, or `None` for all.
    - `solver_config`: the solver settings.

    **Returns:**

    The dataset in the coordinates of the system, without period or Lyapunov spectrum.
    """
    if (n_data is None) == (u0 is None):
        raise ValueError("Expected exactly one of n_data and u0, the other None")
    if n_data is not None:
        u0 = jax.random.normal(jax.random.key(seed), shape=(n_data, ode.dim))
    if batch_size is None:
        solve_ode_batch = eqx.filter_jit(
            eqx.filter_vmap(
                lambda ts, u0_: solve_ode(ode, ts, u0_, solver_config),
                in_axes=(None, 0),
            )
        )
    else:
        solve_ode_batch = eqx.filter_jit(
            batched_vmap(
                lambda ts, u0_: solve_ode(ode, ts, u0_, solver_config),
                in_axes=(None, 0),
                batch_size=batch_size,
            )
        )
    u0_burnedin = solve_ode_batch(jnp.asarray([0, t_burnin]), u0)[:, -1]
    t_data = np.asarray(jnp.arange(*t_span, dt))
    u_data = np.asarray(solve_ode_batch(jnp.asarray(t_data), u0_burnedin))
    return TimeSeriesDataset(
        t=np.tile(t_data, (u_data.shape[0], 1)),
        u=u_data,
        period=None,
        lyapunovs=None,
        coordinates=None,
    )
