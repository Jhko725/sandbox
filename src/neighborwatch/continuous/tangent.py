"""The tangent dynamics of a vector field, for the Lyapunov exponents."""

from functools import partial

import equinox as eqx
import jax
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class TangentODE(eqx.Module):
    """The flow of a field together with tangent vectors carried by its Jacobian.

    The state is the pair `(x, Tx)` of a point and a matrix whose columns are tangent
    vectors, so this class is not an `AbstractVectorField`: it is handed to diffrax
    directly (`analysis/lyapunov.py`), through `ode_term`.
    """

    ode: AbstractVectorField

    @property
    def dim(self) -> int:
        """The number of components of the pair `(x, Tx)`."""
        return self.ode.dim * (self.ode.dim + 1)

    def vector_field(
        self, u: tuple[Float[Array, " dim"], Float[Array, "dim num_tangents"]]
    ) -> tuple[Float[Array, " dim"], Float[Array, "dim num_tangents"]]:
        """The time derivative `(f(x), Df(x) Tx)` at the pair `u = (x, Tx)`."""
        x, Tx = u

        @partial(jax.vmap, in_axes=(None, -1), out_axes=(None, -1))
        def field_and_tangent(
            x_: Float[Array, " dim"], Tx_i: Float[Array, " dim"]
        ) -> tuple[Float[Array, " dim"], Float[Array, " dim"]]:
            return jax.jvp(self.ode.vector_field, (x_,), (Tx_i,))

        dx, dTx = field_and_tangent(x, Tx)

        return dx, dTx
