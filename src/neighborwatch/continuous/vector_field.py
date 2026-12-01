"""The base class of every vector field and its diffrax term."""

import abc
from collections.abc import Callable
from typing import Any, cast

import diffrax as dfx
import equinox as eqx
from jaxtyping import Array, Float, PyTree


class AbstractVectorField(eqx.Module):
    """An autonomous vector field `du/dt = f(u)` on a state of `dim` components.

    The state of a true system or a model is one array of shape `[dim]`. A field may
    instead take a pytree of arrays as its state, as `VariationalEquations` does, and
    then documents what its `dim` counts.

    True systems and models both subclass it. The Jacobian of the field is obtained by
    differentiating `vector_field` (`neighborwatch.analysis.jacobian.jacobian`); no
    subclass carries a hand-written one. `solve_ode` integrates a field.
    """

    dim: eqx.AbstractVar[int]

    @abc.abstractmethod
    def vector_field(
        self, u: PyTree[Float[Array, "..."]]
    ) -> PyTree[Float[Array, "..."]]:
        """The time derivative `f(u)` at the state `u`.

        **Arguments:**

        - `u`: the state.

        **Returns:**

        The time derivative of the state, of the same shape.
        """
        ...

    def __repr__(self) -> str:
        """The class name with every field and its value."""
        cls = self.__class__.__name__
        args = ", ".join([f"{k}={v}" for k, v in vars(self).items()])
        return f"{cls}({args})"


def ode_term(vector_field: Callable[[PyTree[Array]], PyTree[Array]]) -> dfx.ODETerm:
    """The diffrax term of an autonomous vector field.

    Pass the bound method (`field.vector_field`), which equinox makes a pytree, so the
    parameters of the field stay leaves of the term.

    **Arguments:**

    - `vector_field`: a function of the state alone.

    **Returns:**

    An `ODETerm` whose vector field ignores the time and the `args` of diffrax.
    """

    def _vector_field(
        t: Float[Array, ""], u: PyTree[Array], args: Any
    ) -> PyTree[Array]:
        """Wrapper to satisfy diffeqsolve's interface."""
        del t, args
        return vector_field(u)

    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(dfx.ODETerm, dfx.ODETerm(_vector_field))
