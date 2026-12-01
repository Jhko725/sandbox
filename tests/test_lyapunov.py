"""Laws of the Lyapunov exponents, against the eigenvalues of a linear field."""

from typing import cast

import equinox as eqx
import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
from helpers import LinearField, SOLVER, TOL
from hypothesis import assume, given
from hypothesis.extra.numpy import arrays
from neighborwatch.analysis.lyapunov import lyapunov_gr


# The time span of the test. The bound on the exponents falls as one over it.
_SPAN = 200.0
# The smallest gap between two eigenvalues, and the smallest leading minor of the
# eigenvectors. Together they keep the derived bound below half a gap, so that exponents
# in the wrong order fail the test.
_GAP = 0.2
_MINOR = 0.1

# One program, whatever the matrix, since it enters as an array leaf.
_lyapunov_gr = eqx.filter_jit(lyapunov_gr)


@given(
    lowest=st.floats(-1.0, 0.0),
    gaps=arrays(np.float64, (2,), elements=st.floats(_GAP, 0.5)),
    entries=arrays(np.float64, (3, 3), elements=st.floats(-1.0, 1.0)),
)
def test_lyapunov_gr_of_linear_field(
    lowest: float, gaps: np.ndarray, entries: np.ndarray
):
    """The exponents of `lyapunov_gr` on `x' = A x`, with `A = Q diag(lambda) Q^T`
    symmetric, equal the eigenvalues `lambda` in decreasing order.

    The bound comes from the time span `T`. The first `k` exponents sum to
    `log vol_k(exp(A T) E_k) / T`, where `E_k` holds the first `k` columns of the
    identity, the initial frame. By the Cauchy-Binet formula this sum lies between
    `lambda_1 + ... + lambda_k + log|d_k| / T` and `lambda_1 + ... + lambda_k`, where
    `d_k` is the leading `k`-by-`k` minor of `Q`. Each exponent is the difference of two
    such sums, so it is within `(|log|d_k|| + |log|d_(k-1)||) / T` of its eigenvalue,
    with `d_0 = 1`. The solves add `TOL["lyapunov_solve"]`.

    The tangent dynamics of a linear field do not depend on the state, so the state
    starts at the origin, which it never leaves. From another state it would grow as
    `exp(lambda_1 t)`, and its rounding would then exceed the absolute tolerance of the
    solver in the components that stay small, which stalls the adaptive steps.
    """
    q, r = np.linalg.qr(entries)
    assume(bool(np.all(np.abs(np.diag(r)) > _MINOR)))
    minors = np.asarray([1.0] + [np.linalg.det(q[:k, :k]) for k in (1, 2, 3)])
    assume(bool(np.all(np.abs(minors) > _MINOR)))
    eigenvalues = lowest + np.concatenate(([0.0], np.cumsum(gaps)))[::-1]
    matrix = q @ np.diag(eigenvalues) @ q.T

    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    field = cast(LinearField, LinearField(jnp.asarray(matrix), dim=3))
    ts = jnp.linspace(0.0, _SPAN, 201)
    exponents, _ = _lyapunov_gr(field, jnp.zeros(3), ts, SOLVER["tight"])

    log_minors = np.abs(np.log(np.abs(minors)))
    bound = (log_minors[1:] + log_minors[:-1]) / _SPAN + TOL["lyapunov_solve"]
    assert np.all(bound < _GAP / 2)
    assert np.all(np.abs(np.asarray(exponents[-1]) - eigenvalues) <= bound), (
        exponents[-1],
        eigenvalues,
        bound,
    )
