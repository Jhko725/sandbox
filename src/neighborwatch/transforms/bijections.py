"""Bijections of the state space, and the standardization of a dataset."""

import abc

import equinox as eqx
import numpy as np
from jaxtyping import Array, ArrayLike, Float

from ..utils.hashing import hash_arrays


class AbstractBijection(eqx.Module):
    """A bijection `y = g(x)` of the state space, with its inverse.

    `TransformedODE` reads a field in the coordinates `y` through it.
    """

    @abc.abstractmethod
    def __call__(self, x: Float[Array, "*batch dim"]) -> Float[Array, "*batch dim"]:
        """The image `g(x)` of the states `x`.

        **Arguments:**

        - `x`: the states, along the last axis.

        **Returns:**

        The images, of the shape of `x`.
        """

    @abc.abstractmethod
    def inverse(self, y: Float[Array, "*batch dim"]) -> Float[Array, "*batch dim"]:
        """The preimage `g^{-1}(y)` of the states `y`.

        **Arguments:**

        - `y`: the states, along the last axis.

        **Returns:**

        The preimages, of the shape of `y`.
        """


class Standardization(AbstractBijection):
    """The affine coordinates of a standardized dataset: a state `x` of the system is
    `(x - mean) / scale` in them.

    The leaves are NumPy arrays, so that a frozen dataclass that holds a
    `Standardization` holds no JAX array. Inside a JAX transform they act as
    constants.

    **Fields:**

    - `mean`: the mean of each coordinate of the set the statistics come from.
    - `scale`: the standard deviation of each coordinate of that set.
    - `source`: `hash_arrays` of that set.
    """

    mean: Float[np.ndarray, " dim"]
    scale: Float[np.ndarray, " dim"]
    source: str = eqx.field(static=True)

    def __init__(
        self,
        mean: Float[ArrayLike, " dim"],
        scale: Float[ArrayLike, " dim"],
        source: str,
    ):
        """**Arguments:**

        - `mean`: the mean of each coordinate, converted to a float64 NumPy array.
        - `scale`: the standard deviation of each coordinate, converted to a float64
            NumPy array.
        - `source`: `hash_arrays` of the set the statistics come from.
        """
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.source = source

    @classmethod
    def compute(cls, u: Float[ArrayLike, "trajectories time dim"]) -> "Standardization":
        """The standardization in which `u` has zero mean and unit standard deviation
        per coordinate, over every trajectory and time.

        **Arguments:**

        - `u`: the states of each trajectory, in the coordinates of the system.

        **Returns:**

        The standardization, with `source` equal to `hash_arrays(u)`.
        """
        u = np.asarray(u)
        return cls(
            mean=np.mean(u, axis=(0, 1)),
            scale=np.std(u, axis=(0, 1)),
            source=hash_arrays(u),
        )

    def __call__(self, x: Float[Array, "*batch dim"]) -> Float[Array, "*batch dim"]:
        """The standardized states `(x - mean) / scale`."""
        return (x - self.mean) / self.scale

    def inverse(self, y: Float[Array, "*batch dim"]) -> Float[Array, "*batch dim"]:
        """The states `y * scale + mean` in the coordinates of the system."""
        return y * self.scale + self.mean
