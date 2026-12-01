"""The solver settings, and the one route that solves a vector field."""

import dataclasses
from typing import cast

import diffrax as dfx
import equinox as eqx
import jax
from jaxtyping import Array, Float, PyTree

from .vector_field import AbstractVectorField, ode_term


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
    u0: PyTree[Float[Array, "..."]],
    config: SolverConfig,
) -> PyTree[Float[Array, "time ..."]]:
    """Integrate a vector field from `u0` and save the state at the times `ts`.

    **Arguments:**

    - `field`: the vector field.
    - `ts`: the times, increasing; the solve runs from `ts[0]` to `ts[-1]`.
    - `u0`: the state at `ts[0]`: an array, or the pytree of arrays that `field` takes.
    - `config`: the solver settings.

    **Returns:**

    The state at each time of `ts`, with the structure of `u0` and a leading time axis
    on each array.
    """
    sol = dfx.diffeqsolve(
        ode_term(field.vector_field),
        config.solver,
        ts[0],
        ts[-1],
        config.dt0,
        u0,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=config.stepsize_controller(ts),
        max_steps=config.max_steps,
        throw=config.throw,
    )
    return sol.ys


def solve_ode_batch(
    field: AbstractVectorField,
    ts: Float[Array, " time"],
    u0s: Float[Array, "batch dim"],
    config: SolverConfig,
    *,
    batch_size: int | None,
) -> Float[Array, "batch time dim"]:
    """Solve a vector field from each initial state of `u0s`, at the same times `ts`.

    Every batched solve of the package goes through this function, which maps
    `solve_ode` over the initial states with `jax.lax.map`. The batch size changes the
    result in the last bits only, since a vmapped solve and a single solve round
    differently.

    **Arguments:**

    - `field`: the vector field.
    - `ts`: the times, increasing, shared by every solve.
    - `u0s`: the initial states, one per row, each at `ts[0]`.
    - `config`: the solver settings.
    - `batch_size`: the number of solves run at once, by the convention of
      `jax.lax.map`: `None` solves one initial state at a time, `0` solves all of them
      in one `vmap`, and a positive number solves them in batches of that size.

    **Returns:**

    The state of each solve at each time of `ts`.
    """
    return jax.lax.map(
        lambda u0: solve_ode(field, ts, u0, config), u0s, batch_size=batch_size
    )
