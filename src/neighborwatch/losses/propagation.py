"""The three propagations of a neighborhood: how a center and its neighbors evolve.

A propagation takes a model, the times of a neighbor rollout, a center and its
neighbors at the first time, and returns the evolved center and neighbors at every time.
`second_order` and `first_order` solve the second-order variational equations and the
variational equations at first order, one solve per center; `exact` is the exact
neighbor solve, one solve per center and per neighbor. `get_propagation` looks one up by
name, with the model rung it needs.
"""

import dataclasses
from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.continuous import solve_ode, VariationalEquations
from neighborwatch.models import AbstractDynamicsModel, AbstractVectorFieldModel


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
        VariationalEquations(model, order, num_displacements=neighbors0.shape[0]),
    )
    states = solve_ode(
        equations, ts, equations.pack(center0, neighbors0 - center0), model.solver
    )
    centers, displacements = equations.unpack(states)
    return centers, centers[:, None] + displacements


def second_order(
    model: AbstractVectorFieldModel,
    ts: Float[Array, " time"],
    center0: Float[Array, " dim"],
    neighbors0: Float[Array, "neighbors dim"],
) -> tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]]:
    """Evolve a neighborhood by the second-order variational equations.

    **Arguments:**

    - `model`: the model, whose vector field is expanded.
    - `ts`: the times of the neighbor rollout, increasing.
    - `center0`: the center at `ts[0]`.
    - `neighbors0`: the neighbors at `ts[0]`.

    **Returns:**

    The center and the neighbors at each time of `ts`.
    """
    return _solve_variational(model, ts, center0, neighbors0, order=2)


def first_order(
    model: AbstractVectorFieldModel,
    ts: Float[Array, " time"],
    center0: Float[Array, " dim"],
    neighbors0: Float[Array, "neighbors dim"],
) -> tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]]:
    """Evolve a neighborhood by the variational equations at first order.

    The arguments and the return are those of `second_order`.
    """
    return _solve_variational(model, ts, center0, neighbors0, order=1)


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


def exact(
    model: AbstractDynamicsModel,
    ts: Float[Array, " time"],
    center0: Float[Array, " dim"],
    neighbors0: Float[Array, "neighbors dim"],
) -> tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]]:
    """Evolve a neighborhood by the exact neighbor solve: the center and every neighbor
    predicted on its own, in one batched solve.

    The arguments and the return are those of `second_order`.
    """
    states = exact_neighbor_solve(
        model, ts, jnp.concatenate((center0[None], neighbors0), axis=0)
    )
    return states[:, 0], states[:, 1:]


@dataclasses.dataclass(frozen=True)
class Propagation:
    """A propagation of a neighborhood and the model rung that it needs.

    **Fields:**

    - `solve`: the function, of the signature of `second_order`.
    - `model_requirement`: the model class that `solve` accepts.
    """

    solve: Callable[
        ...,
        tuple[Float[Array, "time dim"], Float[Array, "time neighbors dim"]],
    ]
    model_requirement: type[AbstractDynamicsModel]


PROPAGATIONS: dict[str, Propagation] = {
    "second_order": Propagation(second_order, AbstractVectorFieldModel),
    "first_order": Propagation(first_order, AbstractVectorFieldModel),
    "exact": Propagation(exact, AbstractDynamicsModel),
}
"""The propagations by name."""


def get_propagation(name: str) -> Propagation:
    """The propagation of `name`.

    **Raises:**

    `ValueError` when `name` is not a key of `PROPAGATIONS`.
    """
    if name not in PROPAGATIONS:
        raise ValueError(
            f"Unknown propagation {name!r}; expected one of {sorted(PROPAGATIONS)}."
        )
    return PROPAGATIONS[name]
