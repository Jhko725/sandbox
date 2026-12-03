"""The rollouts of a model that several metrics read, each solved once per
evaluation."""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ..models import AbstractDynamicsModel
from .reference import EvaluationReference


@dataclass(frozen=True, kw_only=True)
class Rollouts:
    """The solves of a model that the metrics of one evaluation share, as NumPy arrays.

    `evaluate_model` solves a rollout once when a metric needs it, and hands the same
    rollouts to every metric, as the terms of a loss read one shared prediction.

    **Fields:**

    - `forecast`: the model's prediction from the first clean state of each test
        trajectory at the later times of `EvaluationReference.t`, or `None` when no
        metric needs it.
    - `long_run`: `None`; a later unit of the branch `evaluation` adds the long run.
    """

    forecast: Float[np.ndarray, "trajectories forecast_time dim"] | None
    long_run: None = None


def forecast(
    model: AbstractDynamicsModel,
    reference: EvaluationReference,
    *,
    batch_size: int | None,
) -> Float[np.ndarray, "trajectories forecast_time dim"]:
    """The model's prediction from the first clean state of each test trajectory.

    Each prediction is `model.predict(t[:1], clean[i, :1], t[1:])`, with the context of
    one state, at every time of the reference after the first.

    **Arguments:**

    - `model`: the model.
    - `reference`: the reference, whose times and clean states are read.
    - `batch_size`: the number of trajectories predicted at once, by the convention of
        `jax.lax.map`: `None` one at a time, `0` all in one `vmap`, and a positive
        number in batches of that size.

    **Returns:**

    The predicted states of each trajectory at the times `t[1:]`.
    """
    predicted = _forecast(
        model,
        jnp.asarray(reference.t),
        jnp.asarray(reference.clean[:, :1]),
        batch_size=batch_size,
    )
    return np.asarray(predicted)


@eqx.filter_jit
def _forecast(
    model: AbstractDynamicsModel,
    t: Float[Array, " time"],
    initial_states: Float[Array, "trajectories 1 dim"],
    *,
    batch_size: int | None,
) -> Float[Array, "trajectories time-1 dim"]:
    """The predictions of `forecast`, from the arrays of the reference.

    **Arguments:**

    - `model`: the model.
    - `t`: the times of the reference.
    - `initial_states`: the first clean state of each trajectory, as a context of one
        row.
    - `batch_size`: as in `forecast`.

    **Returns:**

    The predicted states of each trajectory at the times `t[1:]`.
    """
    return jax.lax.map(
        lambda context: model.predict(t[:1], context, t[1:]),
        initial_states,
        batch_size=batch_size,
    )
