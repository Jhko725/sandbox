"""Builders of the networks and models, the targets of the Hydra model configs."""

from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
from jaxtyping import Array, PRNGKeyArray

from neighborwatch.continuous import SolverConfig

from .neuralode import NeuralODE


def build_mlp(
    dim: int,
    width: int,
    depth: int,
    activation: Callable[[Array], Array],
    *,
    key: PRNGKeyArray,
) -> eqx.nn.MLP:
    """A multilayer perceptron from states of `dim` components to the same space.

    **Arguments:**

    - `dim`: the number of components of the input and of the output.
    - `width`: the width of each hidden layer.
    - `depth`: the number of hidden layers.
    - `activation`: the activation after each hidden layer.
    - `key`: the key of the initialization, equinox's default for each layer.

    **Returns:**

    The perceptron.
    """
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(
        eqx.nn.MLP,
        eqx.nn.MLP(
            in_size=dim,
            out_size=dim,
            width_size=width,
            depth=depth,
            activation=activation,
            key=key,
        ),
    )


def build_neural_ode(
    dim: int,
    width: int,
    depth: int,
    activation: Callable[[Array], Array],
    solver: SolverConfig,
    *,
    key: int,
) -> NeuralODE:
    """A neural ODE whose network is the perceptron of `build_mlp`.

    **Arguments:**

    - `dim`, `width`, `depth`, `activation`: the perceptron's, as in `build_mlp`.
    - `solver`: the settings of every solve of the model.
    - `key`: the integer seed of `jax.random.PRNGKey` for the initialization, as the
      Hydra configurations and the run names carry it.

    **Returns:**

    The model.
    """
    network = build_mlp(dim, width, depth, activation, key=jax.random.PRNGKey(key))
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(NeuralODE, NeuralODE(network=network, solver=solver, dim=dim))
