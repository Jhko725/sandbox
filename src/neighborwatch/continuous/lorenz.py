"""The Lorenz63 system and the Lorenz96 system."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class Lorenz63(AbstractVectorField):
    """The three-dimensional Lorenz system, at the parameters `sigma`, `beta`, `rho`.

    The system is that of Lorenz 1963.
    """

    sigma: float = 10
    beta: float = 8 / 3
    rho: float = 28
    dim: int = eqx.field(default=3, static=True)

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        x, y, z = u
        dx = self.sigma * (y - x)
        dy = x * (self.rho - z) - y
        dz = x * y - self.beta * z
        return jnp.stack([dx, dy, dz], axis=0)


class Lorenz96(AbstractVectorField):
    """The Lorenz96 system of `dim` coupled components with the forcing `F`.

    The system is that of Lorenz 1996.
    """

    dim: int = 6
    F: float = 10.0

    @eqx.filter_jit
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative at the state `u`."""
        return (jnp.roll(u, 1) - jnp.roll(u, -2)) * jnp.roll(u, -1) - u + self.F
