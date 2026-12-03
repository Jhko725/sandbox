"""Laws of the loss: the discrepancies, the trajectory term, the three methods of
neighborhood evolution, the shared exact neighbor solve, the check before training, the
two regularizations of DySLIM and the Jacobian matching term."""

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
from neighborwatch.data.loaders import Batch, SegmentData
from neighborwatch.losses import (
    AbstractNeighborhoodDiscrepancy,
    AbstractTerm,
    ConditionalRegularization,
    evolve_neighborhood,
    JacobianMatchingTerm,
    Loss,
    MMDDiscrepancy,
    NeighborhoodTerm,
    PairedDisplacementDiscrepancy,
    Prediction,
    rollout,
    TrajectoryTerm,
    UnconditionalRegularization,
)
from neighborwatch.models import AbstractDynamicsModel, NeuralODE
from neighborwatch.neighborhood.table import NeighborTable


_DIM = 3
_NUM_NEIGHBORS = 4
_ROLLOUT_STEPS = 4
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
    evolution: str | None,
    neighbor_rollout_steps: int | None,
) -> Loss:
    """The `Loss` of these arguments, with `terms` typed as the terms they are."""
    return cast(
        Loss,
        Loss(
            cast(Mapping[str, AbstractTerm], terms),
            default_weights,
            evolution,
            neighbor_rollout_steps,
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
    """Two centers with segments of `_ROLLOUT_STEPS` steps and `_NUM_NEIGHBORS`
    neighbors each, from a fixed generator."""
    rng = np.random.default_rng(0)
    num_points = _ROLLOUT_STEPS + 1
    ts = jnp.tile(jnp.linspace(0.0, 0.4, num_points), (2, 1))
    centers = jnp.asarray(rng.normal(size=(2, num_points, _DIM)))
    neighbors = centers[:, :, None] + 0.1 * jnp.asarray(
        rng.normal(size=(2, num_points, _NUM_NEIGHBORS, _DIM))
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


@given(offset=arrays(np.float64, (2,), elements=st.floats(0.1, 1.0, width=64)))
def test_trajectory_term_of_a_held_state(offset: np.ndarray):
    """On data that jump by a constant `c` after the first time, a model that holds its
    first state gives a trajectory term of `mean(c**2)`.

    The model is the zero vector field, whose prediction stays at the observed first
    state `x0`. The data are `x0` at the first time and `x0 + c` at the later times, so
    the error is `c` at every time after the first. The mean of the squared error over
    the two components and the times after the first is then `mean(c**2)` (decision
    10.17 of the plan of `runner`).
    """
    num_times = 6
    model = linear_ode(jnp.zeros((2, 2)), SOLVER["tight"])
    times = jnp.linspace(0.0, 1.0, num_times)
    x0s = jnp.asarray([[1.0, 0.0], [0.3, -0.5]])
    c = jnp.asarray(offset)
    jumped = jnp.concatenate(
        (jnp.zeros((1, 2)), jnp.tile(c, (num_times - 1, 1))), axis=0
    )
    batch = make_batch(jnp.tile(times, (2, 1)), x0s[:, None] + jumped[None], None)
    loss = make_loss({"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None)
    values, _ = eqx.filter_jit(loss.compute_terms)(model, batch)
    expected = float(np.mean(offset**2))
    np.testing.assert_allclose(
        float(values["trajectory"]), expected, rtol=TOL["trajectory_term"]
    )


def test_neighbors_of_an_invalid_center_do_not_count(random_batch: Batch):
    """With the second of two centers not valid, the trajectory term with neighbors is
    the mean over both centers and the four neighbors of the first, written out for a
    model that holds its first state; it does not change when the neighbors of the
    second center change; and each term's `num_averaged` is the size of its mean."""
    batch = eqx.tree_at(
        lambda batch_: batch_.valid, random_batch, jnp.asarray([True, False])
    )
    assert batch.neighbors is not None
    model = linear_ode(jnp.zeros((_DIM, _DIM)), SOLVER["tight"])
    term = TrajectoryTerm(include_neighbors=True)
    loss = make_loss({"trajectory": term}, {"trajectory": 1.0}, "exact", _ROLLOUT_STEPS)
    centers, neighbors = np.asarray(batch.centers), np.asarray(batch.neighbors)
    center_errors = np.mean((centers[:, 1:] - centers[:, :1]) ** 2, axis=(1, 2))
    neighbor_errors = np.mean((neighbors[0, 1:] - neighbors[0, :1]) ** 2, axis=(0, 2))
    expected = (center_errors.sum() + neighbor_errors.sum()) / (2 + _NUM_NEIGHBORS)
    values, _ = loss.compute_terms(model, batch)
    np.testing.assert_allclose(
        float(values["trajectory"]), expected, rtol=TOL["trajectory_term"]
    )
    refilled = eqx.tree_at(
        lambda batch_: batch_.neighbors, batch, batch.neighbors.at[1].add(3.0)
    )
    changed, _ = loss.compute_terms(model, refilled)
    np.testing.assert_allclose(
        float(changed["trajectory"]),
        float(values["trajectory"]),
        rtol=TOL["unread_values"],
    )
    terms_and_counts = (
        (term, 2 + _NUM_NEIGHBORS),
        (TrajectoryTerm(), 2),
        (NeighborhoodTerm(MMDDiscrepancy(_BANDWIDTH)), 1),
    )
    for counted_term, count in terms_and_counts:
        assert int(cast(AbstractTerm, counted_term).num_averaged(batch)) == count


@given(
    initial=arrays(
        np.float64,
        (2, 2, 1 + _NUM_NEIGHBORS, _DIM),
        elements=st.floats(-2.0, 2.0, width=64),
    )
)
def test_time_means_leave_out_the_initial_step(
    random_batch: Batch, initial: np.ndarray
):
    """Each of the four time-averaged terms is unchanged when the predicted and the
    observed values at the initial step alone are set to other values.

    `initial[0]` replaces the predicted centers and neighbors at the initial step, and
    `initial[1]` the observed ones; index 0 of the third axis is the center. The
    unconditional regularization compares the predicted centers at each time with the
    observed initial states, which it reads at every time, so for that term only the
    predicted initial step is replaced.
    """
    rng = np.random.default_rng(1)
    shifted_centers = random_batch.centers + 0.1 * rng.normal(
        size=random_batch.centers.shape
    )
    assert random_batch.neighbors is not None
    shifted_neighbors = random_batch.neighbors + 0.1 * rng.normal(
        size=random_batch.neighbors.shape
    )

    def prediction_and_batch(
        predicted_initial: Float[np.ndarray, "batch states dim"] | None,
        observed_initial: Float[np.ndarray, "batch states dim"] | None,
    ) -> tuple[Prediction, Batch]:
        """The prediction and the batch, with the given initial steps in place."""
        assert random_batch.neighbors is not None
        predicted_centers, predicted_neighbors = shifted_centers, shifted_neighbors
        observed_centers, observed_neighbors = (
            random_batch.centers,
            random_batch.neighbors,
        )
        if predicted_initial is not None:
            predicted_centers = predicted_centers.at[:, 0].set(predicted_initial[:, 0])
            predicted_neighbors = predicted_neighbors.at[:, 0].set(
                predicted_initial[:, 1:]
            )
        if observed_initial is not None:
            observed_centers = observed_centers.at[:, 0].set(observed_initial[:, 0])
            observed_neighbors = observed_neighbors.at[:, 0].set(
                observed_initial[:, 1:]
            )
        prediction = cast(
            Prediction,
            Prediction(
                centers=predicted_centers,
                neighbors=predicted_neighbors,
                neighbors_exact=predicted_neighbors,
                jacobians=None,
            ),
        )
        return prediction, make_batch(
            random_batch.ts, observed_centers, observed_neighbors
        )

    original = prediction_and_batch(None, None)
    both_replaced = prediction_and_batch(initial[0], initial[1])
    predicted_replaced = prediction_and_batch(initial[0], None)
    terms = cast(
        dict[str, AbstractTerm],
        {
            "trajectory": TrajectoryTerm(),
            "trajectory with neighbors": TrajectoryTerm(include_neighbors=True),
            "neighborhood": NeighborhoodTerm(PairedDisplacementDiscrepancy()),
            "conditional": ConditionalRegularization(_BANDWIDTH),
            "unconditional": UnconditionalRegularization(_BANDWIDTH),
        },
    )
    for name, term in terms.items():
        replaced = predicted_replaced if name == "unconditional" else both_replaced
        np.testing.assert_allclose(
            float(term(*replaced)),
            float(term(*original)),
            rtol=TOL["unread_values"],
            err_msg=name,
        )


def test_neighborhood_term_of_one_step_is_the_discrepancy_at_the_second_time(
    random_batch: Batch,
):
    """With the evolution method `"exact"` and a neighbor rollout of one step, the
    neighborhood term is the discrepancy at the second time, averaged over the centers.

    The model is the zero vector field, so the predicted center and neighbors at the
    second time are the observed ones at the first. The paired displacement
    discrepancy of center `b` is then the mean over neighbors and components of
    `((n0 - c0) - (n1 - c1))**2`, with `c` and `n` the observed center and neighbors at
    the first and the second time.
    """
    model = linear_ode(jnp.zeros((_DIM, _DIM)), SOLVER["tight"])
    loss = make_loss(
        {"neighborhood": NeighborhoodTerm(PairedDisplacementDiscrepancy())},
        {"neighborhood": 1.0},
        "exact",
        1,
    )
    values, _ = eqx.filter_jit(loss.compute_terms)(model, random_batch)
    assert random_batch.neighbors is not None
    c = np.asarray(random_batch.centers)
    n = np.asarray(random_batch.neighbors)
    predicted = n[:, 0] - c[:, 0, None]
    observed = n[:, 1] - c[:, 1, None]
    expected = float(np.mean(np.mean((predicted - observed) ** 2, axis=(1, 2))))
    np.testing.assert_allclose(
        float(values["neighborhood"]), expected, rtol=TOL["neighborhood_term"]
    )


def test_rollout_counts_below_one_or_beyond_the_rollout_raise():
    """`Loss` raises for a neighbor rollout of 0 steps, and `SegmentData.build` for a
    rollout of 0 steps and for a neighbor rollout longer than the rollout."""
    neighborhood = NeighborhoodTerm(PairedDisplacementDiscrepancy())
    with pytest.raises(ValueError, match="neighbor_rollout_steps must be at least 1"):
        make_loss({"neighborhood": neighborhood}, {"neighborhood": 1.0}, "exact", 0)
    t = np.linspace(0.0, 0.9, 10)
    u = np.zeros((2, 10, _DIM))
    with pytest.raises(ValueError, match="rollout_steps must be at least 1"):
        SegmentData.build(t, u, 0)
    num_centers = u.shape[0] * u.shape[1]
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    table = cast(
        NeighborTable,
        NeighborTable(
            indices=jnp.zeros((num_centers, 2), dtype=jnp.int32),
            counts=jnp.zeros(num_centers, dtype=jnp.int32),
            inner_radius=jnp.asarray(0.0),
            outer_radius=jnp.asarray(1.0),
        ),
    )
    with pytest.raises(
        ValueError, match=r"neighbor_rollout_steps must lie in \[1, 3\]"
    ):
        SegmentData.build(
            t,
            u,
            3,
            neighbor_table=table,
            num_neighbors=1,
            neighbor_rollout_steps=4,
        )


@given(displacements=neighborhoods(_NUM_NEIGHBORS, _DIM))
def test_second_order_is_exact_for_quadratic_field(displacements: np.ndarray):
    """For the quadratic Lorenz63 field the second-order Taylor expansion of the field
    is the field itself, so the methods `"second_order"` and `"exact"` agree up to the
    error of the two adaptive solves at `SOLVER["tight"]`."""
    model = lorenz_ode(SOLVER["tight"])
    ts = jnp.linspace(0.0, 0.2, 5)
    center0 = jnp.asarray([1.0, 2.0, 20.0])
    neighbors0 = center0 + 0.5 * jnp.asarray(displacements)
    evolve = eqx.filter_jit(evolve_neighborhood)
    centers, neighbors = evolve(model, ts, center0, neighbors0, method="second_order")
    centers_exact, neighbors_exact = evolve(
        model, ts, center0, neighbors0, method="exact"
    )
    tolerance = TOL["neighborhood_evolution"]
    np.testing.assert_allclose(centers, centers_exact, atol=tolerance)
    np.testing.assert_allclose(neighbors, neighbors_exact, atol=tolerance)


def test_evolution_errors_fall_with_their_order():
    """Halving the displacements divides the error of the method `"first_order"` against
    `"exact"` by about 4 and that of `"second_order"` by about 8, for the smooth field
    `_TanhField`.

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

    evolve = eqx.filter_jit(evolve_neighborhood)

    def error(method: str, scale: float) -> float:
        neighbors0 = center0 + scale * directions
        _, neighbors = evolve(model, ts, center0, neighbors0, method=method)
        _, neighbors_exact = evolve(model, ts, center0, neighbors0, method="exact")
        return float(jnp.max(jnp.abs(neighbors - neighbors_exact)))

    first_ratio = error("first_order", 0.02) / error("first_order", 0.01)
    second_ratio = error("second_order", 0.02) / error("second_order", 0.01)
    assert 4 * 0.95 < first_ratio < 4 * 1.05, first_ratio
    assert 8 * 0.95 < second_ratio < 8 * 1.05, second_ratio


def test_exact_neighbors_are_solved_once(random_batch: Batch):
    """With the evolution method `"exact"`, the neighbors of the exact neighbor solve
    are the evolved neighbors themselves; with `"second_order"` they are a separate
    solve, and they are absent when no term reads them."""
    model = tanh_ode(SOLVER["tight"])
    with_neighbors = {"trajectory": TrajectoryTerm(include_neighbors=True)}
    exact_loss = make_loss(with_neighbors, {"trajectory": 1.0}, "exact", _ROLLOUT_STEPS)
    prediction = rollout(
        model,
        random_batch,
        "exact",
        _ROLLOUT_STEPS,
        exact_neighbors=exact_loss.needs_exact_neighbors,
        jacobians=False,
    )
    assert prediction.neighbors_exact is prediction.neighbors

    prediction = rollout(
        model,
        random_batch,
        "second_order",
        _ROLLOUT_STEPS,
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
        _ROLLOUT_STEPS,
    )
    prediction = rollout(
        model,
        random_batch,
        "second_order",
        _ROLLOUT_STEPS,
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


def _segment_data() -> SegmentData:
    """Data without a neighbor table, over two trajectories of zeros."""
    t = np.linspace(0.0, 0.9, 10)
    u = np.zeros((2, 10, _DIM))
    return SegmentData.build(t, u, _ROLLOUT_STEPS)


def test_check_names_the_term_whose_needs_are_unmet():
    """`Loss.check` raises for a neighborhood term with data without a neighbor
    table, and for neighborhood evolution by the variational equations with a model
    that is not an `AbstractVectorFieldModel`, which it reports once for a loss with
    two terms that need neighbors."""
    data = _segment_data()
    loss = make_loss(
        {
            "trajectory": TrajectoryTerm(include_neighbors=True),
            "neighborhood": NeighborhoodTerm(MMDDiscrepancy(_BANDWIDTH)),
        },
        {"trajectory": 1.0, "neighborhood": 100.0},
        "second_order",
        _ROLLOUT_STEPS,
    )
    with pytest.raises(ValueError, match="term 'neighborhood' needs neighbors"):
        loss.check(linear_ode(jnp.eye(_DIM), SOLVER["tight"]), data)
    with pytest.raises(
        ValueError,
        match="the evolution method 'second_order' needs a model of class Abstract",
    ) as raised:
        loss.check(cast(_Hold, _Hold(dim=_DIM)), data)
    assert str(raised.value).count("second_order") == 1
    trajectory_only = make_loss(
        {"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None
    )
    trajectory_only.check(cast(_Hold, _Hold(dim=_DIM)), data)


def test_construction_raises_on_inconsistent_arguments():
    """A loss raises on different names of terms and weights, on an unknown evolution
    method, and on a neighbor term without an evolution method."""
    neighborhood = NeighborhoodTerm(PairedDisplacementDiscrepancy())
    with pytest.raises(ValueError, match="different names"):
        make_loss({"neighborhood": neighborhood}, {"other": 1.0}, "exact", 2)
    with pytest.raises(ValueError, match="Unknown evolution method"):
        make_loss(
            {"neighborhood": neighborhood}, {"neighborhood": 1.0}, "third_order", 2
        )
    with pytest.raises(ValueError, match="needs neighbors"):
        make_loss({"neighborhood": neighborhood}, {"neighborhood": 1.0}, None, None)


def test_evolve_neighborhood_raises_on_an_unknown_method():
    """`evolve_neighborhood` raises on a method name that is not one of its three."""
    model = tanh_ode(SOLVER["tight"])
    center0 = jnp.zeros(_DIM)
    with pytest.raises(ValueError, match="Unknown evolution method 'taylor'"):
        evolve_neighborhood(
            model,
            jnp.linspace(0.0, 0.1, 3),
            center0,
            center0[None] + jnp.eye(_DIM),
            method="taylor",
        )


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
    """The Lorenz63 field wrapped as a model, matched against Lorenz63 as the true
    system, gives a Jacobian matching term of zero."""
    loss = make_loss(
        {"jacobian_matching": JacobianMatchingTerm(cast(Lorenz63, Lorenz63()))},
        {"jacobian_matching": 1.0},
        None,
        None,
    )
    model = lorenz_ode(SOLVER["tight"])
    loss.check(model, _segment_data())
    values, _ = eqx.filter_jit(loss.compute_terms)(model, random_batch)
    assert float(values["jacobian_matching"]) == 0.0


@given(
    fields=arrays(np.float64, (2, _DIM, _DIM), elements=st.floats(-2.0, 2.0, width=64))
)
def test_jacobian_matching_of_two_linear_fields(
    random_batch: Batch, fields: np.ndarray
):
    """For the model `du/dt = A u` and the true system `du/dt = B u`, the Jacobians
    are `A` and `B` at every state, so the term is `mean((A - B)**2)`."""
    a, b = fields
    loss = make_loss(
        {
            "jacobian_matching": JacobianMatchingTerm(
                linear_ode(jnp.asarray(b), SOLVER["tight"])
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
