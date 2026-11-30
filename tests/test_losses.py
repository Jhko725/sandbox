"""Laws of the loss: the discrepancies, the weighted sum, the trajectory term, the three
propagations, the shared exact neighbor solve, the check before training, the two
regularizations of DySLIM and the Jacobian matching term."""

from collections.abc import Mapping
from typing import cast

import equinox as eqx
import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import linear_ode, SOLVER, TOL
from hypothesis import given
from hypothesis.extra.numpy import arrays
from jaxtyping import Array, Float
from neighborwatch.continuous import Lorenz63, SolverConfig
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.loaders import Batch, FullBatching, SegmentLoader
from neighborwatch.losses import (
    AbstractNeighborhoodDiscrepancy,
    AbstractTerm,
    ConditionalRegularization,
    exact,
    first_order,
    get_propagation,
    JacobianMatchingTerm,
    Loss,
    MMDDiscrepancy,
    NeighborhoodTerm,
    PairedDisplacementDiscrepancy,
    rollout,
    second_order,
    TrajectoryTerm,
    true_system_targets,
    UnconditionalRegularization,
)
from neighborwatch.models import AbstractDynamicsModel, NeuralODE


_DIM = 3
_NUM_NEIGHBORS = 4
_SEGMENT_LENGTH = 5
_BANDWIDTH = (0.2, 0.5, 0.9, 1.3)


def neighborhoods(num_neighbors: int, dim: int) -> st.SearchStrategy[np.ndarray]:
    """Neighbor positions, `num_neighbors` by `dim`, each component in `[-2, 2]`."""
    return arrays(
        np.float64, (num_neighbors, dim), elements=st.floats(-2.0, 2.0, width=64)
    )


def states(dim: int) -> st.SearchStrategy[np.ndarray]:
    """States of `dim` components, each in `[-2, 2]`."""
    return arrays(np.float64, (dim,), elements=st.floats(-2.0, 2.0, width=64))


def make_batch(
    ts: Float[Array, "batch time"],
    centers: Float[Array, "batch time dim"],
    neighbors: Float[Array, "batch neighbor_time neighbors dim"] | None,
) -> Batch:
    """A batch whose centers are all valid."""
    valid = jnp.ones(ts.shape[0], dtype=bool)
    # The casts of this file are type-level only: ty reads equinox's metaclass as
    # returning `Module`.
    return cast(Batch, Batch(ts=ts, centers=centers, neighbors=neighbors, valid=valid))


def make_loss(
    terms: Mapping[str, eqx.Module],
    default_weights: Mapping[str, float],
    propagation: str | None,
    neighbor_rollout_length: int | None,
) -> Loss:
    """The `Loss` of these arguments, with `terms` typed as the terms they are."""
    return cast(
        Loss,
        Loss(
            cast(Mapping[str, AbstractTerm], terms),
            default_weights,
            propagation,
            neighbor_rollout_length,
        ),
    )


class _TanhField(eqx.Module):
    """The smooth, non-polynomial map `u -> tanh(weight @ u)`."""

    weight: Float[Array, "dim dim"]

    def __call__(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The componentwise `tanh` of `weight @ u`."""
        return jnp.tanh(self.weight @ u)


def tanh_ode(solver: SolverConfig) -> NeuralODE:
    """A neural ODE whose network is `_TanhField` with a fixed weight."""
    weight = jnp.asarray([[0.5, -1.2, 0.3], [1.1, 0.2, -0.7], [-0.4, 0.9, 0.6]])
    return cast(NeuralODE, NeuralODE(network=_TanhField(weight), solver=solver, dim=3))


def lorenz_ode(solver: SolverConfig) -> NeuralODE:
    """A neural ODE whose network is the Lorenz63 field, which is quadratic."""
    return cast(
        NeuralODE,
        NeuralODE(
            network=cast(Lorenz63, Lorenz63()).vector_field, solver=solver, dim=3
        ),
    )


@pytest.fixture(scope="module")
def random_batch() -> Batch:
    """Two centers with segments of `_SEGMENT_LENGTH` points and `_NUM_NEIGHBORS`
    neighbors each, from a fixed generator."""
    rng = np.random.default_rng(0)
    ts = jnp.tile(jnp.linspace(0.0, 0.4, _SEGMENT_LENGTH), (2, 1))
    centers = jnp.asarray(rng.normal(size=(2, _SEGMENT_LENGTH, _DIM)))
    neighbors = centers[:, :, None] + 0.1 * jnp.asarray(
        rng.normal(size=(2, _SEGMENT_LENGTH, _NUM_NEIGHBORS, _DIM))
    )
    return make_batch(ts, centers, neighbors)


@given(
    neighbors=neighborhoods(_NUM_NEIGHBORS, _DIM),
    center=states(_DIM),
)
def test_each_discrepancy_is_zero_on_equal_arguments(
    neighbors: np.ndarray, center: np.ndarray
):
    """The MMD discrepancy and the paired displacement discrepancy vanish when the
    prediction equals the observation."""
    neighbors_, center_ = jnp.asarray(neighbors), jnp.asarray(center)
    discrepancies = cast(
        list[AbstractNeighborhoodDiscrepancy],
        [MMDDiscrepancy(_BANDWIDTH), PairedDisplacementDiscrepancy()],
    )
    for discrepancy in discrepancies:
        assert float(discrepancy(neighbors_, neighbors_, center_, center_)) == 0.0


@given(weights=arrays(np.float64, (3,), elements=st.floats(0.0, 100.0, width=64)))
def test_total_is_weighted_sum_of_terms(random_batch: Batch, weights: np.ndarray):
    """The total is the sum over terms of weight times value, and the values are those
    that `compute_terms` gives."""
    model = linear_ode(-jnp.eye(_DIM), SOLVER["tight"])
    loss = make_loss(
        {
            "trajectory": TrajectoryTerm(),
            "neighborhood": NeighborhoodTerm(MMDDiscrepancy(_BANDWIDTH)),
            "paired": NeighborhoodTerm(PairedDisplacementDiscrepancy()),
        },
        {"trajectory": 1.0, "neighborhood": 1.0, "paired": 1.0},
        "second_order",
        _SEGMENT_LENGTH,
    )
    named = dict(zip(loss.terms, jnp.asarray(weights), strict=True))
    total, logged = eqx.filter_jit(loss)(model, random_batch, named)
    values, _ = eqx.filter_jit(loss.compute_terms)(model, random_batch)
    expected = sum(float(named[name]) * float(values[name]) for name in values)
    np.testing.assert_allclose(
        float(total), expected, rtol=TOL["weighted_sum"], atol=TOL["weighted_sum"]
    )
    for name in values:
        np.testing.assert_allclose(
            float(logged[name]), float(values[name]), rtol=TOL["weighted_sum"]
        )


@given(offset=arrays(np.float64, (2,), elements=st.floats(0.1, 1.0, width=64)))
def test_trajectory_term_of_offset_rotation(offset: np.ndarray):
    """On data offset from the exact solution by a constant `c`, the trajectory term is
    `mean(c**2) * (T - 1) / T`.

    The model is the rotation `du/dt = A u` with `A = [[0, -1], [1, 0]]`, whose flow
    is the rotation `R(t)` by the angle `t`. The data are `x(t) + c` with
    `x(t) = R(t) x0`. The model starts from the observed first point `x0 + c`, so it
    predicts `R(t) (x0 + c)`, and its error is `R(t) c - c`. At `t = 0` the error is
    zero. The later times are `2 pi k + pi / 3`, at which `R(t)` turns by 60 degrees,
    so that `|R(t) c - c| = 2 sin(pi / 6) |c| = |c|`, and the mean of the squared
    error over the two components is `mean(c**2)`. The mean over the `T` times,
    including the first, is then `mean(c**2) * (T - 1) / T` (decision 10.14).
    """
    num_times = 6
    rotation = jnp.asarray([[0.0, -1.0], [1.0, 0.0]])
    model = linear_ode(rotation, SOLVER["tight"])
    times = jnp.concatenate(
        (jnp.zeros(1), 2 * jnp.pi * jnp.arange(num_times - 1) + jnp.pi / 3)
    )
    x0s = jnp.asarray([[1.0, 0.0], [0.3, -0.5]])
    cos, sin = jnp.cos(times), jnp.sin(times)
    exact_solution = jnp.stack(
        (
            cos[None] * x0s[:, :1] - sin[None] * x0s[:, 1:],
            sin[None] * x0s[:, :1] + cos[None] * x0s[:, 1:],
        ),
        axis=-1,
    )
    c = jnp.asarray(offset)
    batch = make_batch(jnp.tile(times, (2, 1)), exact_solution + c, None)
    loss = make_loss({"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None)
    values, _ = eqx.filter_jit(loss.compute_terms)(model, batch)
    expected = float(jnp.mean(c**2)) * (num_times - 1) / num_times
    np.testing.assert_allclose(
        float(values["trajectory"]), expected, rtol=TOL["trajectory_term"]
    )


@given(displacements=neighborhoods(_NUM_NEIGHBORS, _DIM))
def test_second_order_is_exact_for_quadratic_field(displacements: np.ndarray):
    """For the quadratic Lorenz63 field the second-order Taylor expansion of the field
    is the field itself, so `second_order` and `exact` agree up to the error of the
    two adaptive solves at `SOLVER["tight"]`."""
    model = lorenz_ode(SOLVER["tight"])
    ts = jnp.linspace(0.0, 0.2, 5)
    center0 = jnp.asarray([1.0, 2.0, 20.0])
    neighbors0 = center0 + 0.5 * jnp.asarray(displacements)
    centers, neighbors = eqx.filter_jit(second_order)(model, ts, center0, neighbors0)
    centers_exact, neighbors_exact = eqx.filter_jit(exact)(
        model, ts, center0, neighbors0
    )
    np.testing.assert_allclose(centers, centers_exact, atol=TOL["propagation"])
    np.testing.assert_allclose(neighbors, neighbors_exact, atol=TOL["propagation"])


def test_propagation_errors_fall_with_their_order():
    """Halving the displacements divides the error of `first_order` against `exact` by
    about 4 and that of `second_order` by about 8, for the smooth field `_TanhField`.

    An expansion to order `n` leaves an error of order `n + 1` in the displacement.
    The bounds of 5% around 4 and 8 cover the next order at the displacements of 0.02
    and 0.01 used here.
    """
    model = tanh_ode(SOLVER["tight"])
    ts = jnp.linspace(0.0, 1.0, 6)
    center0 = jnp.asarray([0.3, -0.2, 0.5])
    directions = jnp.asarray(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.6, 0.0, 0.8], [-0.5, 0.5, 0.7]]
    )

    def error(propagation, scale: float) -> float:
        neighbors0 = center0 + scale * directions
        _, neighbors = eqx.filter_jit(propagation)(model, ts, center0, neighbors0)
        _, neighbors_exact = eqx.filter_jit(exact)(model, ts, center0, neighbors0)
        return float(jnp.max(jnp.abs(neighbors - neighbors_exact)))

    first_ratio = error(first_order, 0.02) / error(first_order, 0.01)
    second_ratio = error(second_order, 0.02) / error(second_order, 0.01)
    assert 4 * 0.95 < first_ratio < 4 * 1.05, first_ratio
    assert 8 * 0.95 < second_ratio < 8 * 1.05, second_ratio


def test_exact_neighbors_are_solved_once(random_batch: Batch):
    """With the propagation `exact`, the neighbors of the exact neighbor solve are the
    propagated neighbors themselves; with `second_order` they are a separate solve,
    and they are absent when no term reads them."""
    model = tanh_ode(SOLVER["tight"])
    with_neighbors = {"trajectory": TrajectoryTerm(include_neighbors=True)}
    exact_loss = make_loss(
        with_neighbors, {"trajectory": 1.0}, "exact", _SEGMENT_LENGTH
    )
    prediction = rollout(
        model,
        random_batch,
        "exact",
        _SEGMENT_LENGTH,
        exact_neighbors=exact_loss.needs_exact_neighbors,
        jacobians=False,
    )
    assert prediction.neighbors_exact is prediction.neighbors

    prediction = rollout(
        model,
        random_batch,
        "second_order",
        _SEGMENT_LENGTH,
        exact_neighbors=True,
        jacobians=False,
    )
    assert prediction.neighbors is not None
    assert prediction.neighbors_exact is not None
    assert not np.array_equal(prediction.neighbors, prediction.neighbors_exact)

    neighborhood_loss = make_loss(
        {"neighborhood": NeighborhoodTerm(MMDDiscrepancy(_BANDWIDTH))},
        {"neighborhood": 1.0},
        "second_order",
        _SEGMENT_LENGTH,
    )
    prediction = rollout(
        model,
        random_batch,
        "second_order",
        _SEGMENT_LENGTH,
        exact_neighbors=neighborhood_loss.needs_exact_neighbors,
        jacobians=False,
    )
    assert prediction.neighbors_exact is None


class _Hold(AbstractDynamicsModel, strict=True):
    """A model that is not a vector field: it predicts its last context row at every
    target time."""

    dim: int = eqx.field(static=True)
    context_length: int = eqx.field(default=1, static=True, kw_only=True)

    def predict(
        self,
        ts_context: Float[Array, " context"],
        context: Float[Array, "context dim"],
        ts_target: Float[Array, " target"],
    ) -> Float[Array, "target dim"]:
        """The last context row, repeated at each target time."""
        return jnp.tile(context[-1], (ts_target.shape[0], 1))


def _segment_loader() -> SegmentLoader:
    """A loader without a neighbor table, over two trajectories of zeros."""
    t = np.tile(np.linspace(0.0, 0.9, 10), (2, 1))
    dataset = TimeSeriesDataset(
        t=t, u=np.zeros((2, 10, _DIM)), period=None, lyapunovs=None, coordinates=None
    )
    return cast(SegmentLoader, SegmentLoader(dataset, _SEGMENT_LENGTH, FullBatching()))


def test_check_names_the_term_whose_needs_are_unmet():
    """`Loss.check` raises for a neighborhood term with a loader without a neighbor
    table, and for a propagation by the variational equations with a model that is not
    an `AbstractVectorFieldModel`."""
    loader = _segment_loader()
    loss = make_loss(
        {
            "trajectory": TrajectoryTerm(),
            "neighborhood": NeighborhoodTerm(MMDDiscrepancy(_BANDWIDTH)),
        },
        {"trajectory": 1.0, "neighborhood": 100.0},
        "second_order",
        _SEGMENT_LENGTH,
    )
    with pytest.raises(ValueError, match="term 'neighborhood' needs neighbors"):
        loss.check(linear_ode(jnp.eye(_DIM), SOLVER["tight"]), loader)
    with pytest.raises(
        ValueError, match="'second_order', which needs a model of class Abstract"
    ):
        loss.check(cast(_Hold, _Hold(dim=_DIM)), loader)
    trajectory_only = make_loss(
        {"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None
    )
    trajectory_only.check(cast(_Hold, _Hold(dim=_DIM)), loader)


def test_construction_raises_on_inconsistent_arguments():
    """A loss raises on different names of terms and weights, on an unknown
    propagation, and on a neighbor term without a propagation."""
    neighborhood = NeighborhoodTerm(PairedDisplacementDiscrepancy())
    with pytest.raises(ValueError, match="different names"):
        make_loss({"neighborhood": neighborhood}, {"other": 1.0}, "exact", 2)
    with pytest.raises(ValueError, match="Unknown propagation"):
        make_loss(
            {"neighborhood": neighborhood}, {"neighborhood": 1.0}, "third_order", 2
        )
    with pytest.raises(ValueError, match="needs neighbors"):
        make_loss({"neighborhood": neighborhood}, {"neighborhood": 1.0}, None, None)
    with pytest.raises(ValueError, match="Unknown propagation"):
        get_propagation("taylor")


@given(states=arrays(np.float64, (4, _DIM), elements=st.floats(-2.0, 2.0, width=64)))
def test_regularizations_vanish_on_a_constant_batch(states: np.ndarray):
    """Both regularizations of DySLIM are zero when every segment stays at its first
    state and the model predicts exactly that: the predicted and the observed centers
    are then one sample at every time, and so are the observed initial states."""
    num_times = 3
    ts = jnp.tile(jnp.linspace(0.0, 0.2, num_times), (states.shape[0], 1))
    centers = jnp.repeat(jnp.asarray(states)[:, None], num_times, axis=1)
    loss = make_loss(
        {
            "unconditional": UnconditionalRegularization(_BANDWIDTH),
            "conditional": ConditionalRegularization(_BANDWIDTH),
        },
        {"unconditional": 1.0, "conditional": 100.0},
        None,
        None,
    )
    values, _ = eqx.filter_jit(loss.compute_terms)(
        cast(_Hold, _Hold(dim=_DIM)), make_batch(ts, centers, None)
    )
    assert float(values["unconditional"]) == 0.0
    assert float(values["conditional"]) == 0.0


def test_jacobian_matching_vanishes_for_the_true_system(random_batch: Batch):
    """The Lorenz63 field wrapped as a model, matched against its own Jacobians as
    targets, gives a Jacobian matching term of zero."""
    loss = make_loss(
        {
            "jacobian_matching": JacobianMatchingTerm(
                true_system_targets(cast(Lorenz63, Lorenz63()))
            )
        },
        {"jacobian_matching": 1.0},
        None,
        None,
    )
    model = lorenz_ode(SOLVER["tight"])
    loss.check(model, _segment_loader())
    values, _ = eqx.filter_jit(loss.compute_terms)(model, random_batch)
    assert float(values["jacobian_matching"]) == 0.0


@given(
    fields=arrays(np.float64, (2, _DIM, _DIM), elements=st.floats(-2.0, 2.0, width=64))
)
def test_jacobian_matching_of_two_linear_fields(
    random_batch: Batch, fields: np.ndarray
):
    """For the model `du/dt = A u` and the targets of the system `du/dt = B u`, the
    Jacobians are `A` and `B` at every state, so the term is `mean((A - B)**2)`."""
    a, b = fields
    loss = make_loss(
        {
            "jacobian_matching": JacobianMatchingTerm(
                true_system_targets(linear_ode(jnp.asarray(b), SOLVER["tight"]))
            )
        },
        {"jacobian_matching": 1.0},
        None,
        None,
    )
    values = eqx.filter_jit(loss.compute_terms)(
        linear_ode(jnp.asarray(a), SOLVER["bounded"]), random_batch
    )[0]
    expected = float(np.mean((a - b) ** 2))
    np.testing.assert_allclose(
        float(values["jacobian_matching"]),
        expected,
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
    )
