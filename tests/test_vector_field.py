"""Laws of the vector fields: the Jacobian, a transformed field, a standardization and
its inverse, the solve routes."""

from collections.abc import Callable
from typing import cast

import equinox as eqx
import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from helpers import LinearField, SOLVER, TOL
from hypothesis import given
from hypothesis.extra.numpy import arrays
from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import (
    AbstractVectorField,
    Chen99,
    HyperChen05,
    Lorenz63,
    Lorenz96,
    Rossler76,
    Rossler79,
    solve_ode,
    solve_ode_batch,
    SolverConfig,
    VariationalEquations,
)
from neighborwatch.transforms import Standardization, TransformedODE
from oracles import (
    chen99_jacobian,
    hyperchen05_jacobian,
    lorenz63_jacobian,
    lorenz96_jacobian,
    rossler76_jacobian,
    rossler79_jacobian,
)


def states(dim: int, bound: float) -> st.SearchStrategy[np.ndarray]:
    """States of `dim` components, each in `[-bound, bound]`.

    The six systems are polynomial, so no state is singular; the bound only keeps the
    entries of the Jacobian at the scale of the attractors.
    """
    return arrays(
        np.float64, (dim,), elements=st.floats(-bound, bound, allow_nan=False)
    )


_SYSTEMS = [
    (Lorenz63(), lorenz63_jacobian),
    (Lorenz96(), lorenz96_jacobian),
    (Chen99(), chen99_jacobian),
    (HyperChen05(), hyperchen05_jacobian),
    (Rossler76(), rossler76_jacobian),
    (Rossler79(), rossler79_jacobian),
]


@pytest.mark.parametrize(
    ("system", "oracle"), _SYSTEMS, ids=[type(s).__name__ for s, _ in _SYSTEMS]
)
@given(data=st.data())
def test_jacobian_matches_hand_written(
    system: AbstractVectorField, oracle: Callable, data: st.DataObject
):
    """`jacobian` equals the hand-written Jacobian of each true system."""
    u = jnp.asarray(data.draw(states(system.dim, 30.0)))
    np.testing.assert_allclose(
        jacobian(system, u),
        oracle(system, u),
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
    )


@given(
    u=states(3, 5.0),
    mean=states(3, 10.0),
    std=arrays(np.float64, (3,), elements=st.floats(0.5, 10.0)),
)
def test_standardized_field(u: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """The standardized Lorenz63 field is `f(std * u + mean) / std`."""
    # The casts are type-level only: ty reads equinox's metaclass as returning `Module`.
    system = cast(Lorenz63, Lorenz63())
    standardized = cast(
        TransformedODE,
        TransformedODE(
            system,
            # No set of states underlies statistics drawn by Hypothesis.
            Standardization(mean, std, source="drawn by Hypothesis"),
        ),
    )
    expected = system.vector_field(jnp.asarray(std * u + mean)) / std
    np.testing.assert_allclose(
        standardized.vector_field(jnp.asarray(u)),
        expected,
        rtol=TOL["transformed_field"],
        atol=TOL["transformed_field"],
    )


@given(
    u=states(3, 30.0),
    mean=states(3, 10.0),
    std=arrays(np.float64, (3,), elements=st.floats(0.5, 10.0)),
)
def test_standardization_inverse_returns_the_state(
    u: np.ndarray, mean: np.ndarray, std: np.ndarray
):
    """`inverse` undoes a standardization: `inverse(standardization(u))` is `u`."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    standardization = cast(
        Standardization, Standardization(mean, std, source="drawn by Hypothesis")
    )
    np.testing.assert_allclose(
        standardization.inverse(standardization(jnp.asarray(u))),
        u,
        rtol=TOL["standardization_round_trip"],
        atol=TOL["standardization_round_trip"],
    )


@given(
    matrix=arrays(np.float64, (3, 3), elements=st.floats(-1.0, 1.0)),
    u0=states(3, 1.0),
)
def test_solve_ode_linear(matrix: np.ndarray, u0: np.ndarray):
    """`solve_ode` on `x' = A x` equals `expm(A t) x0`, by SciPy."""
    ts = jnp.linspace(0.0, 1.0, 5)
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    field = cast(LinearField, LinearField(jnp.asarray(matrix), dim=3))
    solution = solve_ode(field, ts, jnp.asarray(u0), SOLVER["tight"])
    expected = np.stack([scipy.linalg.expm(matrix * t) @ u0 for t in np.asarray(ts)])
    np.testing.assert_allclose(
        solution, expected, rtol=TOL["linear_solve"], atol=TOL["linear_solve"]
    )


@given(
    center=states(3, 30.0),
    displacements=arrays(np.float64, (4, 3), elements=st.floats(-1.0, 1.0)),
)
def test_variational_first_order_is_jacobian(
    center: np.ndarray, displacements: np.ndarray
):
    """At order 1 the center moves by the field and each displacement `d` by
    `J(c) d`, with the hand-written Jacobian of Lorenz63 as the oracle."""
    # The casts are type-level only: ty reads equinox's metaclass as returning `Module`.
    system = cast(Lorenz63, Lorenz63())
    equations = cast(
        VariationalEquations,
        VariationalEquations(system, order=1),
    )
    c, d = jnp.asarray(center), jnp.asarray(displacements)
    center_rate, displacement_rates = equations.vector_field((c, d))
    np.testing.assert_allclose(
        center_rate,
        system.vector_field(c),
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
    )
    np.testing.assert_allclose(
        displacement_rates,
        d @ lorenz63_jacobian(system, c).T,
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
    )


def test_variational_solve_of_linear_field():
    """For `x' = A x` at order 1, a solve returns the centers `expm(A t) c` and the
    displacements `expm(A t) d`, each with a leading time axis."""
    matrix = np.array([[-0.5, 1.0, 0.0], [-1.0, -0.5, 0.2], [0.0, 0.1, 0.3]])
    center = np.array([1.0, -2.0, 0.5])
    displacements = np.random.default_rng(0).uniform(-1.0, 1.0, (4, 3))
    ts = np.linspace(0.0, 2.0, 5)
    # The casts are type-level only: ty reads equinox's metaclass as returning `Module`.
    field = cast(LinearField, LinearField(jnp.asarray(matrix), dim=3))
    equations = cast(VariationalEquations, VariationalEquations(field, order=1))
    centers, displaced = solve_ode(
        equations,
        jnp.asarray(ts),
        (jnp.asarray(center), jnp.asarray(displacements)),
        SOLVER["tight"],
    )
    flows = np.stack([scipy.linalg.expm(matrix * t) for t in ts])
    np.testing.assert_allclose(
        centers,
        flows @ center,
        rtol=TOL["linear_solve"],
        atol=TOL["linear_solve"],
    )
    np.testing.assert_allclose(
        displaced,
        np.einsum("tij,kj->tki", flows, displacements),
        rtol=TOL["linear_solve"],
        atol=TOL["linear_solve"],
    )


def test_variational_rejects_unknown_order():
    """An order other than 1 or 2 raises."""
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        VariationalEquations(Lorenz63(), order=3)


# One program for each batch size, whatever the states and the matrix, since both
# enter as array leaves.
_solve_ode_batch = eqx.filter_jit(solve_ode_batch)


@pytest.mark.parametrize("batch_size", [None, 0, 3])
@given(
    matrix=arrays(np.float64, (3, 3), elements=st.floats(-1.0, 1.0)),
    u0s=arrays(np.float64, (7, 3), elements=st.floats(-1.0, 1.0)),
)
def test_solve_ode_batch_matches_solve_ode(
    batch_size: int | None, matrix: np.ndarray, u0s: np.ndarray
):
    """`solve_ode_batch` equals `solve_ode` on each initial state, one at a time, in
    one `vmap`, and in batches of 3, which do not divide the 7 states.

    A vmapped solve and a single solve round differently, so the comparison has a
    tolerance.
    """
    ts = jnp.linspace(0.0, 1.0, 5)
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    field = cast(LinearField, LinearField(jnp.asarray(matrix), dim=3))
    batched = _solve_ode_batch(
        field, ts, jnp.asarray(u0s), SOLVER["tight"], batch_size=batch_size
    )
    single = np.stack(
        [solve_ode(field, ts, jnp.asarray(u0), SOLVER["tight"]) for u0 in u0s]
    )
    assert batched.shape == single.shape
    np.testing.assert_allclose(
        batched, single, rtol=TOL["linear_solve"], atol=TOL["linear_solve"]
    )


@pytest.mark.parametrize(
    ("dt0", "rtol", "atol"),
    [(None, 1e-4, None), (None, None, 1e-4), (0.1, None, 1e-4), (0.1, 1e-4, None)],
)
def test_solver_config_rejects(
    dt0: float | None, rtol: float | None, atol: float | None
):
    """`SolverConfig` raises when only one of `rtol` and `atol` is a float."""
    with pytest.raises(ValueError, match="Unexpected combination"):
        SolverConfig(dt0=dt0, rtol=rtol, atol=atol)


def test_solver_config_no_controller_without_times():
    """Steps to the requested times need those times."""
    with pytest.raises(ValueError, match="ts must be supplied"):
        SolverConfig(rtol=None, atol=None).stepsize_controller(None)
