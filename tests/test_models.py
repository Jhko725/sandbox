"""Laws of the model contract, on the neural ODE."""

from typing import Any, cast

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from helpers import linear_ode, SOLVER, TOL
from hypothesis import given
from hypothesis.extra.numpy import arrays
from jaxtyping import Array, Float
from neighborwatch.models import build_neural_ode, NeuralODE


_DIM = 3


def matrices(dim: int) -> st.SearchStrategy[np.ndarray]:
    """Square matrices with entries in `[-1, 1]`.

    The bound keeps `expm(A t)` within a few orders of magnitude over the unit times of
    `target_times`, so that `TOL["linear_solve"]` bounds an error of the same scale.
    """
    return arrays(np.float64, (dim, dim), elements=st.floats(-1.0, 1.0))


def states(dim: int) -> st.SearchStrategy[np.ndarray]:
    """States of `dim` components, each in `[-2, 2]`."""
    return arrays(np.float64, (dim,), elements=st.floats(-2.0, 2.0))


def target_times() -> st.SearchStrategy[np.ndarray]:
    """Four distinct offsets in `[0.01, 1]` from the last context time, sorted.

    Distinct sorted offsets make the target times increase, as `predict` requires.
    """
    return arrays(np.float64, (4,), elements=st.floats(0.01, 1.0), unique=True).map(
        np.sort
    )


class _Square(eqx.Module):
    """The map `u -> u**2`, whose ODE from `u0 = 1` blows up at `t = 1`."""

    def __call__(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The componentwise square of `u`."""
        return u**2


@given(weight=matrices(_DIM), u0=states(_DIM), offsets=target_times())
def test_linear_prediction_is_matrix_exponential(
    weight: np.ndarray, u0: np.ndarray, offsets: np.ndarray
):
    """A linear network with weight `A` predicts `expm(A t) u0` from the context end.

    The first target time is after the last context time, and the earlier context row
    is arbitrary.
    """
    model = linear_ode(jnp.asarray(weight), SOLVER["tight"])
    ts_context = jnp.asarray([-0.5, 0.0])
    context = jnp.stack([jnp.full(_DIM, 7.0), jnp.asarray(u0)])
    prediction = model.predict(ts_context, context, jnp.asarray(offsets))
    expected = np.stack([scipy.linalg.expm(weight * t) @ u0 for t in offsets])
    np.testing.assert_allclose(
        prediction, expected, rtol=TOL["linear_solve"], atol=TOL["linear_solve"]
    )


@given(weight=matrices(_DIM), u=states(_DIM))
def test_linear_jacobian_is_weight(weight: np.ndarray, u: np.ndarray):
    """The Jacobian of a linear network with weight `A` is `A` at every state."""
    model = linear_ode(jnp.asarray(weight), SOLVER["tight"])
    np.testing.assert_allclose(
        model.jacobian(jnp.asarray(u)),
        weight,
        rtol=TOL["jacobian"],
        atol=TOL["jacobian"],
    )


@given(
    u0=states(_DIM),
    earlier=arrays(np.float64, (2, _DIM), elements=st.floats(-2.0, 2.0)),
    offsets=target_times(),
)
def test_prediction_reads_only_the_last_context_row(
    u0: np.ndarray, earlier: np.ndarray, offsets: np.ndarray
):
    """A prediction has a row per target time and reads only the last context row.

    The first target time is after the last context time.
    """
    model = build_neural_ode(
        _DIM, 8, 2, jax.nn.gelu, SOLVER["bounded"], key=jax.random.key(0)
    )
    ts_context = jnp.asarray([-1.0, -0.5, 0.0])
    ts_target = jnp.asarray(offsets)
    context = jnp.concatenate([jnp.zeros((2, _DIM)), jnp.asarray(u0)[None]])
    changed = context.at[:2].set(jnp.asarray(earlier))
    prediction = model.predict(ts_context, context, ts_target)
    assert prediction.shape == (len(ts_target), _DIM)
    np.testing.assert_array_equal(
        prediction, model.predict(ts_context, changed, ts_target)
    )


def test_blow_up_returns_non_finite_without_throw_and_raises_with_it():
    """Through a finite-time blow-up, `throw=False` returns non-finite states and
    `throw=True` raises."""
    ts_context = jnp.asarray([0.0])
    context = jnp.ones((1, 1))
    ts_target = jnp.asarray([0.5, 2.0])
    returning = cast(
        NeuralODE,
        NeuralODE(network=_Square(), solver=SOLVER["bounded_no_throw"], dim=1),
    )
    prediction = returning.predict(ts_context, context, ts_target)
    assert not bool(jnp.all(jnp.isfinite(prediction)))
    raising = cast(
        NeuralODE, NeuralODE(network=_Square(), solver=SOLVER["bounded"], dim=1)
    )
    with pytest.raises(eqx.EquinoxRuntimeError):
        raising.predict(ts_context, context, ts_target)


def test_context_length_is_fixed_at_one():
    """A vector-field model reads one context row, and its constructor does not take
    a context length."""
    model = cast(
        NeuralODE, NeuralODE(network=_Square(), solver=SOLVER["bounded"], dim=1)
    )
    assert model.context_length == 1
    # Passed through a dict, since a type checker rejects the keyword outright.
    arguments: dict[str, Any] = {
        "network": _Square(),
        "solver": SOLVER["bounded"],
        "dim": 1,
        "context_length": 2,
    }
    with pytest.raises(TypeError):
        NeuralODE(**arguments)
