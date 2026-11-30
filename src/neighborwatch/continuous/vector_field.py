"""The base class of every vector field, its diffrax term, and the one solve route."""

import abc
import dataclasses
from collections.abc import Callable
from typing import cast

import diffrax as dfx
import equinox as eqx
from jaxtyping import Array, Float, PyTree


class AbstractVectorField(eqx.Module):
    """An autonomous vector field `du/dt = f(u)` on a state of `dim` components.

    True systems and models both subclass it. The Jacobian of the field is obtained by
    differentiating `vector_field` (`neighborwatch.analysis.jacobian.jacobian`); no
    subclass carries a hand-written one. `solve_ode` integrates a field.
    """

    dim: eqx.AbstractVar[int]

    @abc.abstractmethod
    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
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


class _Autonomous(eqx.Module):
    """A vector field `f(u)` in the signature `f(t, u, args)` that diffrax calls."""

    vector_field: Callable[[PyTree[Array]], PyTree[Array]]

    def __call__(
        self, t: Float[Array, ""], u: PyTree[Array], args: object
    ) -> PyTree[Array]:
        """The time derivative at `u`; `t` and `args` are ignored."""
        del t, args
        return self.vector_field(u)


def ode_term(vector_field: Callable[[PyTree[Array]], PyTree[Array]]) -> dfx.ODETerm:
    """The diffrax term of an autonomous vector field.

    Pass the bound method (`field.vector_field`), which equinox makes a pytree, so the
    parameters of the field stay leaves of the term.

    **Arguments:**

    - `vector_field`: a function of the state alone.

    **Returns:**

    An `ODETerm` whose vector field ignores the time and the `args` of diffrax.
    """
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(dfx.ODETerm, dfx.ODETerm(_Autonomous(vector_field)))


@dataclasses.dataclass(frozen=True)
class SolverConfig:
    """The settings of one ODE solve, kept out of tracing.

    The step-size controller follows from `dt0`, `rtol` and `atol`
    (`stepsize_controller`). Construction raises on any other combination than: `rtol`
    and `atol` both floats (an adaptive `PIDController`, whatever `dt0`); `dt0` a float
    with `rtol` and `atol` both `None` (a constant step); all three `None` (steps to
    the requested times). The defaults are those of the former `solve_ode` and of
    `diffrax.diffeqsolve`.

    **Fields:**

    - `solver`: the diffrax solver.
    - `dt0`: the initial step size, or `None` for the controller to choose it.
    - `rtol`, `atol`: the tolerances of the adaptive controller, or both `None`.
    - `max_steps`: the bound on the number of steps, or `None` for no bound.
    - `throw`: whether a failed solve raises (diffrax's `throw`).
    """

    solver: dfx.AbstractSolver = dataclasses.field(default_factory=dfx.Tsit5)
    dt0: float | None = None
    rtol: float | None = 1e-4
    atol: float | None = 1e-4
    max_steps: int | None = 4096
    throw: bool = True

    def __post_init__(self) -> None:
        """Raise on a combination of `dt0`, `rtol` and `atol` that has no controller."""
        match self.dt0, self.rtol, self.atol:
            case _, float(), float():
                pass
            case float(), None, None:
                pass
            case None, None, None:
                pass
            case _:
                raise ValueError("""Unexpected combination of arguments: either
                             (rtol, atol) = (float, float) or
                             dt0 = float and (rtol, atol) = (None, None)""")

    def stepsize_controller(
        self, ts: Float[Array, " time"] | None
    ) -> dfx.AbstractStepSizeController:
        """The step-size controller that `dt0`, `rtol` and `atol` select.

        **Arguments:**

        - `ts`: the times to step to when `dt0`, `rtol` and `atol` are all `None`, or
          `None`, which then raises.

        **Returns:**

        A `PIDController`, a `ConstantStepSize` or a `StepTo`.
        """
        match self.dt0, self.rtol, self.atol:
            case _, float(), float():
                controller = dfx.PIDController(self.rtol, self.atol)
            case float(), None, None:
                controller = dfx.ConstantStepSize()
            case _:
                if ts is None:
                    raise ValueError(
                        "To use automatic fixed stepsize, ts must be supplied."
                    )
                controller = dfx.StepTo(ts)
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(dfx.AbstractStepSizeController, controller)


@eqx.filter_jit
def solve_ode(
    field: AbstractVectorField,
    ts: Float[Array, " time"],
    u0: Float[Array, " dim"],
    config: SolverConfig,
) -> Float[Array, "time dim"]:
    """Integrate a vector field from `u0` and save the state at the times `ts`.

    **Arguments:**

    - `field`: the vector field.
    - `ts`: the times, increasing; the solve runs from `ts[0]` to `ts[-1]`.
    - `u0`: the state at `ts[0]`.
    - `config`: the solver settings.

    **Returns:**

    The state at each time of `ts`.
    """
    sol = dfx.diffeqsolve(
        ode_term(field.vector_field),
        config.solver,
        ts[0],
        ts[-1],
        config.dt0,
        u0,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=config.stepsize_controller(None),
        max_steps=config.max_steps,
        throw=config.throw,
    )
    return sol.ys
