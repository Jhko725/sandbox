"""A vector field read in the coordinates of a bijection."""

import equinox as eqx
from jaxtyping import Array, Float

from ..continuous import AbstractVectorField
from .bijections import AbstractBijection


class TransformedODE(AbstractVectorField):
    """The field of a base ODE `dv/dt = f(v)` in the coordinates `u = g(v)` of a
    bijection `g`: `du/dt = Dg(v) f(v)` with `v = g^{-1}(u)`.

    **Fields:**

    - `ode`: the base field `f`.
    - `bijection`: the bijection `g`.
    - `dim`: the `dim` of `ode`, set by the constructor.
    """

    ode: AbstractVectorField
    bijection: AbstractBijection
    dim: int = eqx.field(static=True)

    def __init__(self, ode: AbstractVectorField, bijection: AbstractBijection) -> None:
        """Set the fields, and `dim` to that of `ode`.

        **Arguments:**

        - `ode`: the base field `f`.
        - `bijection`: the bijection `g`.
        """
        self.ode = ode
        self.bijection = bijection
        self.dim = ode.dim

    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative `Dg(v) f(v)` at `v = g^{-1}(u)`, as a Jacobian-vector
        product.

        **Arguments:**

        - `u`: the state in the coordinates of the bijection.

        **Returns:**

        The time derivative of `u`.
        """
        v = self.bijection.inverse(u)
        _, dv = eqx.filter_jvp(self.bijection, (v,), (self.ode.vector_field(v),))
        return dv
