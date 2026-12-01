"""The model contract: three rungs, each adding one capability to the one below."""

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import AbstractVectorField, solve_ode, SolverConfig


class AbstractDynamicsModel(eqx.Module, strict=True):
    """A model of a dynamical system that predicts a trajectory from a context.

    A context is the stretch of observed states that a prediction starts from: its
    times `ts_context` and its states `context`. A model reads at most its last
    `context_length` rows.

    **Fields:**

    - `dim`: the number of components of a state.
    - `context_length`: the number of context rows that a prediction reads.
    """

    dim: eqx.AbstractVar[int]
    context_length: eqx.AbstractVar[int]

    @abc.abstractmethod
    def predict(
        self,
        ts_context: Float[Array, " context"],
        context: Float[Array, "context dim"],
        ts_target: Float[Array, " target"],
    ) -> Float[Array, "target dim"]:
        """The predicted states at the times `ts_target`, from the context.

        **Arguments:**

        - `ts_context`: the times of the context, increasing.
        - `context`: the observed state at each time of `ts_context`.
        - `ts_target`: the times to predict at, increasing, none before
          `ts_context[-1]`.

        **Returns:**

        The predicted state at each time of `ts_target`.
        """
        ...


class AbstractJacobianModel(AbstractDynamicsModel, strict=True):
    """A model that also gives the Jacobian of its dynamics at a state."""

    @abc.abstractmethod
    def jacobian(self, u: Float[Array, " dim"]) -> Float[Array, "dim dim"]:
        """The Jacobian of the model's dynamics at the state `u`.

        **Arguments:**

        - `u`: the state.

        **Returns:**

        The matrix of partial derivatives, row `i` for component `i` of the dynamics.
        """
        ...


class AbstractVectorFieldModel(AbstractJacobianModel, AbstractVectorField, strict=True):
    """A model whose dynamics are an autonomous vector field, solved with `solver`.

    The state at the last context time determines the future, so `predict` solves the
    field from the last context row, and `jacobian` differentiates `vector_field`.

    **Fields:**

    - `solver`: the settings of every solve of the field.
    - `context_length`: 1, since the state at one time determines the future. It is
      fixed here and is not an argument of a constructor.
    """

    solver: eqx.AbstractVar[SolverConfig]
    context_length: int = eqx.field(default=1, init=False, static=True)

    def jacobian(self, u: Float[Array, " dim"]) -> Float[Array, "dim dim"]:
        """The Jacobian of `vector_field` at the state `u`, by differentiation.

        **Arguments:**

        - `u`: the state.

        **Returns:**

        The matrix of partial derivatives of the vector field.
        """
        return jacobian(self, u)

    def predict(
        self,
        ts_context: Float[Array, " context"],
        context: Float[Array, "context dim"],
        ts_target: Float[Array, " target"],
    ) -> Float[Array, "target dim"]:
        """The field solved from the last context row, at the times `ts_target`.

        One `solve_ode` runs from `ts_context[-1]` through every time of `ts_target`;
        the rows of the context before the last are not read.

        **Arguments:**

        - `ts_context`: the times of the context, increasing.
        - `context`: the observed state at each time of `ts_context`.
        - `ts_target`: the times to predict at, increasing, none before
          `ts_context[-1]`.

        **Returns:**

        The state of the solution at each time of `ts_target`.
        """
        ts = jnp.concatenate((ts_context[-1:], ts_target))
        return solve_ode(self, ts, context[-1], self.solver)[1:]
