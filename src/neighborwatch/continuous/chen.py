"""The Chen99 system and the hyperchaotic HyperChen05 system."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class Chen99(AbstractVectorField):
    """The three-dimensional Chen system, at the parameters `a`, `b`, `c`.

    The system is that of Chen & Ueta 1999.
    """

    a: float = 35
    b: float = 3
    c: float = 28
    dim: int = eqx.field(default=3, static=True)

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        x, y, z = u
        dx = self.a * (y - x)
        dy = (self.c - self.a) * x - x * z + self.c * y
        dz = x * y - self.b * z
        return jnp.stack([dx, dy, dz], axis=0)


class HyperChen05(AbstractVectorField):
    """A four-dimensional hyperchaotic Chen system, at the parameters `a` to `r`.

    The system is that of Li et al. 2005.
    """

    a: float = 35
    b: float = 3
    c: float = 12
    d: float = 7
    r: float = 0.58
    dim: int = eqx.field(default=4, static=True)

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        x, y, z, w = u
        dx = self.a * (y - x) + w
        dy = (self.d - z) * x + self.c * y
        dz = x * y - self.b * z
        dw = y * z + self.r * w
        return jnp.stack([dx, dy, dz, dw], axis=0)
