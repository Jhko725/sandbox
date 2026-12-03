"""The five metrics that need no long run: the valid prediction time and the cosine
similarity of the forecast, and the relative errors of the Jacobian, the vector field
and the flow-map Jacobian at clean test states."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from ..analysis.jacobian import jacobian, one_step_jacobian
from ..continuous import AbstractVectorField, SolverConfig
from ..metrics import cosine_similarity, valid_prediction_time
from ..metrics.pointwise import root_mean_square_error
from ..models import (
    AbstractDynamicsModel,
    AbstractJacobianModel,
    AbstractVectorFieldModel,
)
from .metric import AbstractMetric
from .reference import EvaluationReference
from .rollouts import Rollouts


class ValidPredictionTime(AbstractMetric):
    """The valid prediction time of the forecast, in Lyapunov times, averaged over the
    test trajectories.

    The valid prediction time of a trajectory is that of
    `metrics.valid_prediction_time`, measured from the first time of the reference,
    where the forecast starts from the clean state. It is multiplied by the largest
    exponent of the stored Lyapunov spectrum, which turns it into Lyapunov times.

    The dataset holds the scalar `valid_prediction_time`; the details
    `_per_trajectory`, each trajectory's time in Lyapunov times, and `_crossed`,
    whether its error exceeds `threshold` at some time, over the dimension
    `trajectory`; and `_error`, the error averaged over trajectories, over the
    dimension `forecast_time`.

    **Fields:**

    - `threshold`: the largest error that a valid prediction may have, in the
        standardized coordinates.
    """

    name: ClassVar[str] = "valid_prediction_time"
    needs_forecast: ClassVar[bool] = True
    threshold: float = 0.3

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The valid prediction time of the forecast of `rollouts`.

        **Raises:**

        `ValueError` when the reference stores no Lyapunov spectrum, or the rollouts
        hold no forecast.
        """
        if reference.lyapunovs is None:
            raise ValueError("The valid prediction time needs a Lyapunov spectrum.")
        predicted = _forecast_of(rollouts)
        times, crossed, error = _valid_prediction_times(
            jnp.asarray(reference.t),
            jnp.asarray(reference.clean),
            jnp.asarray(predicted),
            self.threshold,
        )
        lyapunov_times = np.asarray(times) * float(np.max(reference.lyapunovs))
        return xr.Dataset(
            {
                self.name: ((), float(np.mean(lyapunov_times))),
                f"{self.name}_per_trajectory": (["trajectory"], lyapunov_times),
                f"{self.name}_crossed": (["trajectory"], np.asarray(crossed)),
                f"{self.name}_error": (["forecast_time"], np.asarray(error)),
            },
            coords={"forecast_time": reference.t[1:]},
        )


class CosineSimilarity(AbstractMetric):
    """The cosine similarity of the forecast and the clean states, averaged over the
    forecast times.

    The cosine similarity at each forecast time is that of `metrics.cosine_similarity`,
    the detail `_per_time` over the dimension `forecast_time`; the scalar is its mean
    over those times (assumption C9 of the plan of `evaluation`).
    """

    name: ClassVar[str] = "cosine_similarity"
    needs_forecast: ClassVar[bool] = True

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The cosine similarity of the forecast of `rollouts`.

        **Raises:**

        `ValueError` when the rollouts hold no forecast.
        """
        per_time = np.asarray(
            _cosine_similarity(
                jnp.asarray(reference.clean[:, 1:]), jnp.asarray(_forecast_of(rollouts))
            )
        )
        return xr.Dataset(
            {
                self.name: ((), float(np.mean(per_time))),
                f"{self.name}_per_time": (["forecast_time"], per_time),
            },
            coords={"forecast_time": reference.t[1:]},
        )


class JacobianError(AbstractMetric):
    """The relative error of the model's Jacobian at every clean test state.

    At a state `u`, the relative error is the Frobenius norm of the difference between
    `model.jacobian(u)` and the Jacobian of the true system, over the Frobenius norm of
    the latter. The detail `_relative` holds it over the dimensions `trajectory` and
    `time`; the scalar is the mean of its base-10 logarithm.
    """

    name: ClassVar[str] = "jacobian_error"
    required_model_type: ClassVar[type[AbstractDynamicsModel]] = AbstractJacobianModel

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The relative Jacobian error of `model` at the clean states of `reference`.

        **Raises:**

        `TypeError` when `model` is not an `AbstractJacobianModel`.
        """
        if not isinstance(model, AbstractJacobianModel):
            raise TypeError(f"{self.name} needs an AbstractJacobianModel")
        relative = _relative_jacobian_errors(
            model, reference.system, jnp.asarray(reference.clean)
        )
        return _relative_error_dataset(self.name, np.asarray(relative), reference)


class VectorFieldError(AbstractMetric):
    """The relative error of the model's vector field at every clean test state.

    At a state `u`, the relative error is the Euclidean norm of the difference between
    the model's and the true system's vector fields, over the Euclidean norm of the
    latter. The detail `_relative` holds it over the dimensions `trajectory` and
    `time`; the scalar is the mean of its base-10 logarithm.
    """

    name: ClassVar[str] = "vector_field_error"
    required_model_type: ClassVar[type[AbstractDynamicsModel]] = (
        AbstractVectorFieldModel
    )

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The relative vector-field error of `model` at the clean states of
        `reference`.

        **Raises:**

        `TypeError` when `model` is not an `AbstractVectorFieldModel`.
        """
        if not isinstance(model, AbstractVectorFieldModel):
            raise TypeError(f"{self.name} needs an AbstractVectorFieldModel")
        relative = _relative_vector_field_errors(
            model, reference.system, jnp.asarray(reference.clean)
        )
        return _relative_error_dataset(self.name, np.asarray(relative), reference)


class FlowMapJacobianError(AbstractMetric):
    """The relative error of the Jacobian of the model's flow over one sampling
    interval, at clean test states drawn at random.

    `num_points` states are drawn without replacement from every clean state of the
    reference with `key` (assumption C10 of the plan of `evaluation`). At each, the
    Jacobian of the flow over the interval `t[1] - t[0]` is computed by
    `analysis.jacobian.one_step_jacobian`, for the model with its own solver and for the
    true system with `reference.solver`. The relative error is the Frobenius norm of
    their difference over the Frobenius norm of the true one. The detail `_relative`
    holds it over the dimension `point`; the scalar is the mean of its base-10
    logarithm.

    **Fields:**

    - `key`: the key of the draw of the states, set by the caller (rule R12).
    - `num_points`: the number of states.
    """

    name: ClassVar[str] = "flow_map_jacobian_error"
    required_model_type: ClassVar[type[AbstractDynamicsModel]] = (
        AbstractVectorFieldModel
    )
    key: PRNGKeyArray
    num_points: int = 1000

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The relative flow-map Jacobian error of `model` at `num_points` clean states
        of `reference`.

        **Raises:**

        `TypeError` when `model` is not an `AbstractVectorFieldModel`. `ValueError`
        when the reference holds fewer than `num_points` states.
        """
        if not isinstance(model, AbstractVectorFieldModel):
            raise TypeError(f"{self.name} needs an AbstractVectorFieldModel")
        num_trajectories, num_times, dim = reference.clean.shape
        if num_trajectories * num_times < self.num_points:
            raise ValueError(
                f"{self.name} draws {self.num_points} states from "
                f"{num_trajectories * num_times}"
            )
        relative = _relative_flow_map_jacobian_errors(
            model,
            reference.system,
            reference.solver,
            jnp.asarray(np.broadcast_to(reference.t, (num_trajectories, num_times))),
            jnp.asarray(reference.clean),
            float(reference.t[1] - reference.t[0]),
            self.key,
            self.num_points,
        )
        relative = np.asarray(relative)
        return xr.Dataset(
            {
                self.name: ((), float(np.mean(np.log10(relative)))),
                f"{self.name}_relative": (["point"], relative),
            }
        )


def _forecast_of(rollouts: Rollouts) -> Float[np.ndarray, "trajectories time dim"]:
    """The forecast of `rollouts`, which raises `ValueError` when it is `None`."""
    if rollouts.forecast is None:
        raise ValueError("The rollouts hold no forecast.")
    return rollouts.forecast


def _relative_error_dataset(
    name: str,
    relative: Float[np.ndarray, "trajectories time"],
    reference: EvaluationReference,
) -> xr.Dataset:
    """The dataset of a relative error at every clean state: the mean of its base-10
    logarithm as the scalar `name`, and the error as `<name>_relative`."""
    return xr.Dataset(
        {
            name: ((), float(np.mean(np.log10(relative)))),
            f"{name}_relative": (["trajectory", "time"], relative),
        },
        coords={"time": reference.t},
    )


@eqx.filter_jit
def _valid_prediction_times(
    t: Float[Array, " time"],
    clean: Float[Array, "trajectories time dim"],
    predicted: Float[Array, "trajectories time-1 dim"],
    threshold: float,
) -> tuple[
    Float[Array, " trajectories"], Bool[Array, " trajectories"], Float[Array, " time-1"]
]:
    """The valid prediction time of each trajectory, whether it crosses `threshold`,
    and the error averaged over trajectories at each forecast time.

    The forecast is preceded by the clean state that it starts from, so that the
    valid prediction time is measured from `t[0]`.
    """
    with_start = jnp.concatenate((clean[:, :1], predicted), axis=1)
    times, crossed = valid_prediction_time(t, clean, with_start, threshold)
    return times, crossed, root_mean_square_error(clean[:, 1:], predicted)


@eqx.filter_jit
def _cosine_similarity(
    clean: Float[Array, "trajectories time dim"],
    predicted: Float[Array, "trajectories time dim"],
) -> Float[Array, " time"]:
    """`metrics.cosine_similarity` of the forecast, under `eqx.filter_jit`."""
    return cosine_similarity(clean, predicted)


@eqx.filter_jit
def _relative_jacobian_errors(
    model: AbstractJacobianModel,
    system: AbstractVectorField,
    states: Float[Array, "trajectories time dim"],
) -> Float[Array, "trajectories time"]:
    """The relative Frobenius error of `model.jacobian` against the Jacobian of
    `system` at each state."""

    def relative(u: Float[Array, " dim"]) -> Float[Array, ""]:
        true = jacobian(system, u)
        return jnp.linalg.norm(model.jacobian(u) - true) / jnp.linalg.norm(true)

    return jax.vmap(jax.vmap(relative))(states)


@eqx.filter_jit
def _relative_vector_field_errors(
    model: AbstractVectorFieldModel,
    system: AbstractVectorField,
    states: Float[Array, "trajectories time dim"],
) -> Float[Array, "trajectories time"]:
    """The relative Euclidean error of the model's vector field against that of
    `system` at each state."""

    def relative(u: Float[Array, " dim"]) -> Float[Array, ""]:
        true = system.vector_field(u)
        return jnp.linalg.norm(model.vector_field(u) - true) / jnp.linalg.norm(true)

    return jax.vmap(jax.vmap(relative))(states)


@eqx.filter_jit
def _relative_flow_map_jacobian_errors(
    model: AbstractVectorFieldModel,
    system: AbstractVectorField,
    solver: SolverConfig,
    times: Float[Array, "trajectories time"],
    states: Float[Array, "trajectories time dim"],
    dt: float,
    key: PRNGKeyArray,
    num_points: int,
) -> Float[Array, " points"]:
    """The relative Frobenius error of the model's flow-map Jacobian over `dt` against
    that of `system` solved with `solver`, at `num_points` states drawn with `key`."""
    dim = states.shape[-1]
    flat_states = states.reshape(-1, dim)
    indices = jax.random.choice(key, flat_states.shape[0], (num_points,), replace=False)
    drawn_times = times.reshape(-1)[indices]
    drawn_states = flat_states[indices]
    true = one_step_jacobian(system, drawn_times, drawn_states, dt, solver)
    modeled = one_step_jacobian(model, drawn_times, drawn_states, dt, model.solver)
    difference = jnp.linalg.norm(modeled - true, axis=(-2, -1))
    return difference / jnp.linalg.norm(true, axis=(-2, -1))
