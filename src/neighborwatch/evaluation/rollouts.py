"""The rollouts of a model that several metrics read, each solved once per
evaluation."""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ..models import AbstractDynamicsModel
from .reference import EvaluationReference, LongRun


@dataclass(frozen=True, kw_only=True)
class Rollouts:
    """The solves of a model that the metrics of one evaluation share, as NumPy arrays.

    `evaluate_model` solves a rollout once when a metric needs it, and hands the same
    rollouts to every metric, as the terms of a loss read one shared prediction.

    **Fields:**

    - `forecast`: the model's prediction from the first clean state of each test
        trajectory at the later times of `EvaluationReference.t`, or `None` when no
        metric needs it.
    - `long_run`: the model's long run, from the first clean state of each test
        trajectory at the times of the reference's long run, or `None` when no metric
        needs it.
    """

    forecast: Float[np.ndarray, "trajectories forecast_time dim"] | None
    long_run: LongRun | None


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
    predicted = _predict_from_first_states(
        model,
        jnp.asarray(reference.t),
        jnp.asarray(reference.clean[:, :1]),
        batch_size=batch_size,
    )
    return np.asarray(predicted)


def long_run(
    model: AbstractDynamicsModel,
    reference: EvaluationReference,
    *,
    batch_size: int | None,
) -> LongRun:
    """The model's long run, alike to the true run of `reference.long_run`.

    The model predicts from the first clean state of each test trajectory, with the
    context of one state, at the later times of the true run. The sample is that of
    `LongRun.from_states` with the true run's settings, so it is drawn at the same
    trajectories and times as the true run's sample.

    **Arguments:**

    - `model`: the model.
    - `reference`: the reference, whose long run gives the times and the settings.
    - `batch_size`: as in `forecast`.

    **Returns:**

    The model's long run, its first state the clean state that it starts from.

    **Raises:**

    `ValueError` when the reference holds no long run.
    """
    if reference.long_run is None:
        raise ValueError(
            "The model's long run follows the reference's; build the reference with "
            "`EvaluationReference.with_long_run`."
        )
    t = reference.long_run.run.t
    first_states = reference.clean[:, :1]
    predicted = _predict_from_first_states(
        model, jnp.asarray(t), jnp.asarray(first_states), batch_size=batch_size
    )
    states = np.concatenate((first_states, np.asarray(predicted)), axis=1)
    return LongRun.from_states(t, states, reference.long_run.settings)


@eqx.filter_jit
def _predict_from_first_states(
    model: AbstractDynamicsModel,
    t: Float[Array, " time"],
    initial_states: Float[Array, "trajectories 1 dim"],
    *,
    batch_size: int | None,
) -> Float[Array, "trajectories time-1 dim"]:
    """The model's prediction from each initial state at `t[0]`, at the times `t[1:]`,
    which `forecast` and `long_run` solve.

    **Arguments:**

    - `model`: the model.
    - `t`: the times; the initial states are at the first.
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
