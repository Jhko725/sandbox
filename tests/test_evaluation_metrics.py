"""The metrics of an evaluation: the valid prediction time on hand-built arrays, the
five metrics of the true system and of linear fields, the standardized Jacobian of the
reference, and the contract of `evaluate_model`."""

import json
from copy import replace
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import xarray as xr
from helpers import (
    field_model,
    LinearField,
    lorenz63_dataset,
    SOLVER,
    TOL,
    training_view,
)
from jaxtyping import Array, Float
from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import Lorenz63
from neighborwatch.data.dataset import LyapunovSettings, TimeSeriesDataset
from neighborwatch.data.view import DatasetView
from neighborwatch.evaluation import (
    AbstractMetric,
    CosineSimilarity,
    evaluate_model,
    EvaluationReference,
    FlowMapJacobianError,
    JacobianError,
    ValidPredictionTime,
    VectorFieldError,
)
from neighborwatch.metrics import valid_prediction_time
from neighborwatch.models import AbstractDynamicsModel
from neighborwatch.transforms import Standardization
from oracles import lorenz63_jacobian


jax.config.update("jax_enable_x64", True)

# A Lorenz63 spectrum at the classical parameters, stored in the test data as a data
# file stores one; the tests read only its largest exponent, which converts the valid
# prediction time into Lyapunov times.
_LORENZ63_LYAPUNOVS = np.array([0.9056, 0.0, -14.5723])


def test_valid_prediction_time_on_hand_built_arrays():
    """Of two trajectories of dimension 2, the first exceeds the threshold 0.3 between
    the times 2.5 and 3.0, and the second never exceeds it.

    The error at a time is the Euclidean norm of the difference over the square root of
    the dimension, so a difference `(a, b)` has the error ``sqrt((a**2 + b**2) / 2)``.
    The second trajectory's difference `(0.4, 0.0)` has the norm 0.4 but the error 0.28,
    so a threshold on the plain norm would make it cross. The times start at 1.0, and
    the valid prediction time is measured from there.
    """
    t = jnp.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    differences = jnp.array(
        [
            # Errors 0, 0.1, 0.2, 0.224, 0.354, 0.707: the first above 0.3 is at 3.0.
            [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.1], [0.3, 0.4], [0.6, 0.8]],
            # Errors 0, 0.1, 0.283, 0.2, 0.1, 0: none above 0.3.
            [[0.0, 0.0], [0.1, 0.1], [0.4, 0.0], [0.2, 0.2], [0.1, 0.1], [0.0, 0.0]],
        ]
    )
    x_true = jnp.stack([jnp.stack([t, -2.0 * t], axis=-1)] * 2)
    x_pred = x_true + differences

    times, crossed = valid_prediction_time(t, x_true, x_pred, 0.3)

    # The first trajectory's last time before the crossing is 2.5, which is 1.5 after
    # the first time; the second keeps the last time, 3.5, which is 2.5 after it.
    np.testing.assert_array_equal(np.asarray(times), [1.5, 2.5])
    np.testing.assert_array_equal(np.asarray(crossed), [True, False])


@pytest.fixture(scope="module")
def lorenz63_view() -> DatasetView:
    """4 Lorenz63 trajectories of 200 points in the standardization of their own
    states, with `_LORENZ63_LYAPUNOVS` as the stored spectrum."""
    dataset = replace(
        lorenz63_dataset(4, 2.0, seed=0),
        lyapunovs=_LORENZ63_LYAPUNOVS,
        lyapunov_settings=LyapunovSettings(
            t_max=1000.0, dt=0.01, rtol=1e-8, atol=1e-10
        ),
    )
    return training_view(dataset)


@pytest.fixture(scope="module")
def lorenz63_reference(lorenz63_view: DatasetView) -> EvaluationReference:
    """The reference of `lorenz63_view`, whose true system is Lorenz63."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    system = cast(Lorenz63, Lorenz63())
    return EvaluationReference.build(lorenz63_view, system, SOLVER["bounded"])


def test_true_system_as_the_model(lorenz63_reference: EvaluationReference):
    """The true system, evaluated as a model, has relative Jacobian and vector-field
    errors at rounding level, a flow-map Jacobian error at the level of the solver
    tolerances, a valid prediction time of the whole span on every trajectory, and a
    cosine similarity of 1."""
    reference = lorenz63_reference
    model = field_model(reference.system, SOLVER["tight_bounded"])
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    metrics = cast(
        list[AbstractMetric],
        [
            ValidPredictionTime(),
            CosineSimilarity(),
            JacobianError(),
            VectorFieldError(),
            FlowMapJacobianError(key=jax.random.key(0), num_points=16),
        ],
    )

    result = evaluate_model(model, reference, metrics, batch_size=None)

    assert json.loads(result.attrs["skipped"]) == []
    assert np.all(result["jacobian_error_relative"] < TOL["true_system_metric"])
    assert np.all(result["vector_field_error_relative"] < TOL["true_system_metric"])
    assert np.all(
        result["flow_map_jacobian_error_relative"] < TOL["true_system_flow_map"]
    )
    span = (reference.t[-1] - reference.t[0]) * _LORENZ63_LYAPUNOVS.max()
    np.testing.assert_allclose(result["valid_prediction_time_per_trajectory"], span)
    assert not np.any(result["valid_prediction_time_crossed"])
    np.testing.assert_allclose(
        result["cosine_similarity_per_time"],
        1.0,
        rtol=0,
        atol=TOL["true_system_cosine"],
    )
    assert set(result["seconds"].metric.values) == {m.name for m in metrics}


def _linear_field(matrix: Float[Array, "dim dim"]) -> LinearField:
    """The linear field of `matrix`."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(LinearField, LinearField(matrix=matrix, dim=matrix.shape[0]))


def test_linear_field_against_linear_field():
    """For a linear model `A` against a linear system `B`, both in an identity
    standardization, the relative Jacobian error at every state is
    `norm(A - B) / norm(B)`, and the flow-map error is the same expression of the
    exponentials of `A dt` and `B dt`, in the Frobenius norm."""
    a = np.array([[-0.5, 1.0], [-1.0, -0.2]])
    b = np.array([[-0.4, 1.2], [-0.9, -0.3]])
    t = np.arange(5) * 0.1
    states = np.stack([np.stack([np.cos(t), np.sin(t)], -1), np.stack([t, 1 - t], -1)])
    dataset = TimeSeriesDataset(
        t=t, u=states, period=None, lyapunovs=None, lyapunov_settings=None
    )
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    identity = cast(
        Standardization,
        Standardization(mean=np.zeros(2), scale=np.ones(2), source="identity"),
    )
    view = DatasetView(
        dataset=dataset,
        standardization=identity,
        num_trajectories=None,
        noise_level=0.0,
        noise_seed=0,
    )
    reference = EvaluationReference.build(
        view, _linear_field(jnp.asarray(b)), SOLVER["tight_bounded"]
    )
    model = field_model(_linear_field(jnp.asarray(a)), SOLVER["tight_bounded"])
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    metrics = cast(
        list[AbstractMetric],
        [
            JacobianError(),
            FlowMapJacobianError(key=jax.random.key(1), num_points=10),
        ],
    )

    result = evaluate_model(model, reference, metrics, batch_size=None)

    expected = np.linalg.norm(a - b) / np.linalg.norm(b)
    np.testing.assert_allclose(
        result["jacobian_error_relative"], expected, rtol=0, atol=TOL["linear_metric"]
    )
    flow_a, flow_b = scipy.linalg.expm(a * 0.1), scipy.linalg.expm(b * 0.1)
    expected_flow = np.linalg.norm(flow_a - flow_b) / np.linalg.norm(flow_b)
    np.testing.assert_allclose(
        result["flow_map_jacobian_error_relative"],
        expected_flow,
        rtol=0,
        atol=TOL["linear_metric"],
    )


def test_reference_jacobian_is_in_the_training_coordinates(
    lorenz63_view: DatasetView, lorenz63_reference: EvaluationReference
):
    """The Jacobian of the reference's system at a standardized state `u` is
    `diag(1/s) J(v) diag(s)`, with `J` the Lorenz63 Jacobian of `tests/oracles.py` at
    the unstandardized state `v = s u + m` and `s` and `m` the scale and the mean of
    the view's standardization."""
    scale = lorenz63_view.standardization.scale
    mean = lorenz63_view.standardization.mean
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    lorenz = cast(Lorenz63, Lorenz63())
    states = lorenz63_reference.clean[:, ::20].reshape(-1, 3)

    computed = jax.vmap(lambda u: jacobian(lorenz63_reference.system, u))(
        jnp.asarray(states)
    )
    oracle = jax.vmap(lambda v: lorenz63_jacobian(lorenz, v))(
        jnp.asarray(states * scale + mean)
    )
    expected = (1 / scale)[:, None] * np.asarray(oracle) * scale[None, :]

    np.testing.assert_allclose(
        computed, expected, rtol=TOL["true_system_metric"], atol=0
    )


class _CallCount:
    """The number of times that a counting model's `predict` ran, one per trajectory
    of a forecast."""

    def __init__(self) -> None:
        """Start at zero."""
        self.count = 0

    def increment(self) -> None:
        """Add one call."""
        self.count += 1


class _PersistenceModel(AbstractDynamicsModel, strict=True):
    """A model that is only an `AbstractDynamicsModel`: it predicts the last context
    state at every time, and counts each run of `predict`."""

    calls: _CallCount = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    context_length: int = eqx.field(static=True)

    def predict(
        self,
        ts_context: Float[Array, " context"],
        context: Float[Array, "context dim"],
        ts_target: Float[Array, " target"],
    ) -> Float[Array, "target dim"]:
        """The last context state at every time of `ts_target`."""
        jax.debug.callback(self.calls.increment)
        return jnp.broadcast_to(context[-1], (ts_target.shape[0], self.dim))


def test_evaluate_model_skips_and_solves_once(
    lorenz63_reference: EvaluationReference,
):
    """A model that is only an `AbstractDynamicsModel` skips the three metrics that
    need more and names them in `skipped`, and its forecast runs once for the two
    metrics that read it: one `predict` per trajectory."""
    calls = _CallCount()
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    model = cast(
        _PersistenceModel, _PersistenceModel(calls=calls, dim=3, context_length=1)
    )
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    metrics = cast(
        list[AbstractMetric],
        [
            ValidPredictionTime(),
            CosineSimilarity(),
            JacobianError(),
            VectorFieldError(),
            FlowMapJacobianError(key=jax.random.key(0), num_points=16),
        ],
    )

    result = evaluate_model(model, lorenz63_reference, metrics, batch_size=None)
    jax.effects_barrier()

    skipped = [entry["metric"] for entry in json.loads(result.attrs["skipped"])]
    assert skipped == [
        "jacobian_error",
        "vector_field_error",
        "flow_map_jacobian_error",
    ]
    assert calls.count == lorenz63_reference.clean.shape[0]
    assert list(result["seconds"].metric.values) == [
        "valid_prediction_time",
        "cosine_similarity",
    ]
    assert isinstance(result, xr.Dataset)


def test_evaluate_model_rejects_two_metrics_of_one_name(
    lorenz63_reference: EvaluationReference,
):
    """Two metrics of one name raise before anything is solved."""
    model = field_model(lorenz63_reference.system, SOLVER["tight_bounded"])
    with pytest.raises(ValueError, match="cosine_similarity"):
        evaluate_model(
            model,
            lorenz63_reference,
            # The cast is type-level only: ty reads equinox's metaclass as returning
            # `Module`.
            cast(list[AbstractMetric], [CosineSimilarity(), CosineSimilarity()]),
            batch_size=None,
        )
