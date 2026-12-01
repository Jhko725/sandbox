"""Neighborhood evolution: how a center and its neighbors are advanced over the neighbor
rollout.

`evolve_neighborhood` takes a model, the times of a neighbor rollout, a center and its
neighbors at the first time, and returns the evolved center and neighbors at every time.
Its method is one of three. `"second_order"` and `"first_order"` solve the second-order
variational equations and the variational equations at first order, one solve per
center. `"exact"` is the exact neighbor solve, one solve per center and per neighbor.
"""

from typing import cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.continuous import solve_ode, VariationalEquations
from neighborwatch.models import AbstractDynamicsModel, AbstractVectorFieldModel


def evolve_neighborhood(
    model: AbstractDynamicsModel,
    ts: Float[Array, " time"],
    center0: Float[Array, " dim"],
    neighbors0: Float[Array, "neighbors dim"],
    *,
    method: str,
) -> tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]]:
    """Evolve a neighborhood by the method `method`.

    **Arguments:**

    - `model`: the model. The variational equations expand its vector field, so the
        methods `"second_order"` and `"first_order"` need an
        `AbstractVectorFieldModel`.
    - `ts`: the times of the neighbor rollout, increasing.
    - `center0`: the center at `ts[0]`.
    - `neighbors0`: the neighbors at `ts[0]`.
    - `method`: `"second_order"` for the second-order variational equations,
        `"first_order"` for the variational equations at first order, or `"exact"` for
        the exact neighbor solve, in which the center and every neighbor are predicted
        on their own in one batched solve.

    **Returns:**

    The center and the neighbors at each time of `ts`.

    **Raises:**

    `ValueError` when `method` is not one of the three names, or when it is a method
    of the variational equations and `model` is not an `AbstractVectorFieldModel`.
    """
    match method:
        case "second_order" | "first_order":
            if not isinstance(model, AbstractVectorFieldModel):
                raise ValueError(
                    f"The evolution method {method!r} needs a model of class "
                    f"AbstractVectorFieldModel, got {type(model).__name__}."
                )
            order = 2 if method == "second_order" else 1
            return _solve_variational(model, ts, center0, neighbors0, order)
        case "exact":
            states = exact_neighbor_solve(
                model, ts, jnp.concatenate((center0[None], neighbors0), axis=0)
            )
            return states[:, 0], states[:, 1:]
        case _:
            raise _unknown_method(method)


def _model_requirement(method: str) -> type[AbstractDynamicsModel]:
    """The model class that the evolution method `method` accepts.

    **Raises:**

    `ValueError` when `method` is not one of the three names of `evolve_neighborhood`.
    """
    match method:
        case "second_order" | "first_order":
            return AbstractVectorFieldModel
        case "exact":
            return AbstractDynamicsModel
        case _:
            raise _unknown_method(method)


def _unknown_method(method: str) -> ValueError:
    """The error for an evolution method that `evolve_neighborhood` does not know."""
    return ValueError(
        f"Unknown evolution method {method!r}; expected 'second_order', "
        "'first_order' or 'exact'."
    )


def _solve_variational(
    model: AbstractVectorFieldModel,
    ts: Float[Array, " time"],
    center0: Float[Array, " dim"],
    neighbors0: Float[Array, "neighbors dim"],
    order: int,
) -> tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]]:
    """Solve the variational equations of `order` with the settings of `model.solver`,
    and return the center and the neighbors at the times `ts`."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    equations = cast(
        VariationalEquations,
        VariationalEquations(model, order),
    )
    centers, displacements = solve_ode(
        equations, ts, (center0, neighbors0 - center0), model.solver
    )
    return centers, centers[:, None] + displacements


def exact_neighbor_solve(
    model: AbstractDynamicsModel,
    ts: Float[Array, " time"],
    states0: Float[Array, "states dim"],
) -> Float[Array, "time states dim"]:
    """Predict each state of `states0` on its own over the times `ts`.

    Each prediction is `model.predict(ts[:1], state[None], ts)`, a context of one row.

    **Arguments:**

    - `model`: the model.
    - `ts`: the times, increasing.
    - `states0`: the states at `ts[0]`.

    **Returns:**

    The predicted state of each one at each time of `ts`.
    """
    return eqx.filter_vmap(
        lambda state: model.predict(ts[:1], state[None], ts), out_axes=1
    )(states0)
