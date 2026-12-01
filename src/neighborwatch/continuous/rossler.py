"""The Rossler76 system and the hyperchaotic Rossler79 system."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class Rossler76(AbstractVectorField):
    """The three-dimensional Rossler system, at the parameters `a`, `b`, `c`.

    The system is that of Rössler 1976.
    """

    a: float = 0.2
    b: float = 0.2
    c: float = 5.7
    dim: int = eqx.field(default=3, static=True)

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        x, y, z = u
        dx = -y - z
        dy = x + self.a * y
        dz = self.b + z * (x - self.c)
        return jnp.stack([dx, dy, dz], axis=0)


class Rossler79(AbstractVectorField):
    """The four-dimensional hyperchaotic Rossler system, at parameters `a` to `d`.

    The system is that of Rössler 1979.
    """

    a: float = 0.25
    b: float = 3.0
    c: float = 0.5
    d: float = 0.05
    dim: int = eqx.field(default=4, static=True)

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        x, y, z, w = u
        dx = -y - z
        dy = x + self.a * y + w
        dz = self.b + x * z
        dw = -self.c * z + self.d * w
        return jnp.stack([dx, dy, dz, dw], axis=0)
