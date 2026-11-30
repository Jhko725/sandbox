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

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.continuous import ode_term
from neighborwatch.models import AbstractDynamicsModel, AbstractVectorFieldModel


class _VariationalEquations(eqx.Module):
    """The model's vector field for a center, with its Taylor expansion to `order` for
    the displacement of each neighbor.

    The state is the pair `(center, displacements)`. The expansion is evaluated at the
    neighbor position `center + displacement` by forward-mode derivatives of the model's
    vector field along `neighbor - center`, so that the arithmetic is that of
    `NeuralNeighborhoodFlow.vector_field` in `neighborhood/neighborhood.py`.
    """

    model: AbstractVectorFieldModel
    order: int = eqx.field(static=True)

    def vector_field(
        self,
        u: tuple[Float[Array, " dim"], Float[Array, "neighbors dim"]],
    ) -> tuple[Float[Array, " dim"], Float[Array, "neighbors dim"]]:
        """The time derivatives of the center and of each displacement."""
        center, displacements = u
        neighbors = center + displacements

        def first(center_, neighbor_):
            return eqx.filter_jvp(
                self.model.vector_field, (center_,), (neighbor_ - center_,)
            )

        def second(center_, neighbor_):
            # The derivative of `J(y) w` along `w` is `H(y)[w, w] - J(y) w`, since `w`
            # depends on `y`; `1.5 J w + 0.5 (H[w, w] - J w)` is `J w + H[w, w] / 2`.
            (center_rate, linear), (_, curvature) = eqx.filter_jvp(
                lambda center__: first(center__, neighbor_),
                (center_,),
                (neighbor_ - center_,),
            )
            return center_rate, 1.5 * linear + 0.5 * curvature

        expansion = first if self.order == 1 else second
        return eqx.filter_vmap(expansion, in_axes=(None, 0), out_axes=(None, 0))(
            center, neighbors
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
    solver = model.solver
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    equations = cast(_VariationalEquations, _VariationalEquations(model, order))
    solution = dfx.diffeqsolve(
        ode_term(equations.vector_field),
        solver.solver,
        ts[0],
        ts[-1],
        solver.dt0,
        (center0, neighbors0 - center0),
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=solver.stepsize_controller(ts),
        max_steps=solver.max_steps,
        throw=solver.throw,
    )
    # The cast is type-level only: diffrax types `ys` as a pytree, and the tuple state
    # comes back as a tuple of arrays.
    centers, displacements = cast(tuple[Array, Array], solution.ys)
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
