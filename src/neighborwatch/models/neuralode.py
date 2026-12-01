"""The neural ODE: a network as an autonomous vector field."""

from collections.abc import Callable

import equinox as eqx
from jaxtyping import Array, Float

from neighborwatch.continuous import SolverConfig

from .abstract import AbstractVectorFieldModel


class NeuralODE(AbstractVectorFieldModel, strict=True):
    """The vector field `du/dt = network(u)`, solved with `solver`.

    `build_neural_ode` builds one with a multilayer perceptron as the network.

    **Fields:**

    - `network`: a map from a state to its time derivative, of the same shape.
    - `solver`: the settings of every solve of the field.
    - `dim`: the number of components of a state.
    """

    network: Callable[[Float[Array, " dim"]], Float[Array, " dim"]]
    solver: SolverConfig = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative `network(u)` at the state `u`."""
        return self.network(u)
