"""The shared prediction of one batch, from which every term of a loss is computed."""

from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.data.loaders import Batch
from neighborwatch.models import AbstractDynamicsModel, AbstractJacobianModel

from .evolution import evolve_neighborhood, exact_neighbor_solve


class Prediction(eqx.Module):
    """The model's prediction of one batch, computed once per batch.

    **Fields:**

    - `centers`: the predicted segment of each center.
    - `neighbors`: the neighbors of each center evolved by the loss's method of
        neighborhood evolution over the neighbor rollout length, or `None` for a loss
        without neighbor terms.
    - `neighbors_exact`: the neighbors evolved by the exact neighbor solve, or `None`
        when no term asks for them. With the evolution method `"exact"` it is the array
        of `neighbors` itself.
    - `jacobians`: the model's Jacobian at the first observed state of each segment,
        or `None` when no term asks for it.
    """

    centers: Float[Array, "batch time dim"]
    neighbors: Float[Array, "batch neighbor_time neighbors dim"] | None
    neighbors_exact: Float[Array, "batch neighbor_time neighbors dim"] | None
    jacobians: Float[Array, "batch dim dim"] | None


def rollout(
    model: AbstractDynamicsModel,
    batch: Batch,
    evolution: str | None,
    neighbor_rollout_steps: int | None,
    *,
    exact_neighbors: bool,
    jacobians: bool,
) -> Prediction:
    """The prediction of `batch` by `model`.

    Without an evolution method, each center's segment is predicted from its first
    state. With one, `evolve_neighborhood` evolves each center and its neighbors over
    the first `neighbor_rollout_steps + 1` times of the segment, and the center's
    prediction then continues from its last evolved state to the end of the segment.
    The centers of the first steps therefore come out of the evolution's own solve, as
    in the submitted method.

    **Arguments:**

    - `model`: the model.
    - `batch`: the batch; it holds neighbors when `evolution` is given.
    - `evolution`: the method of `evolve_neighborhood`, or `None`.
    - `neighbor_rollout_steps`: the number of time steps over which neighbors are
        evolved, given with `evolution`.
    - `exact_neighbors`: whether to fill `neighbors_exact`, which needs `evolution`.
        Each neighbor is then predicted on its own over its center's times; with the
        evolution method `"exact"` the neighbors are solved once and the array is
        shared (decision 10.23).
    - `jacobians`: whether to fill `jacobians`, which needs an `AbstractJacobianModel`.

    **Returns:**

    The prediction.

    **Raises:**

    `ValueError` when only one of `evolution` and `neighbor_rollout_steps` is given,
    when `exact_neighbors` is set without an evolution method, when `batch` holds no
    neighbors and an evolution method is given, or when `jacobians` is set and `model`
    is not an `AbstractJacobianModel`.
    """
    jacobians_ = _first_jacobians(model, batch) if jacobians else None
    if (evolution is None) != (neighbor_rollout_steps is None):
        raise ValueError(
            "evolution and neighbor_rollout_steps are given together or not at all."
        )
    if evolution is None or neighbor_rollout_steps is None:
        if exact_neighbors:
            raise ValueError("exact_neighbors needs an evolution method.")
        centers = eqx.filter_vmap(lambda ts, u: model.predict(ts[:1], u[:1], ts))(
            batch.ts, batch.centers
        )
        # The casts of this function are type-level only: ty reads equinox's
        # metaclass as returning `Module`.
        return cast(
            Prediction,
            Prediction(
                centers=centers,
                neighbors=None,
                neighbors_exact=None,
                jacobians=jacobians_,
            ),
        )
    if batch.neighbors is None:
        raise ValueError(
            f"The evolution method {evolution!r} needs a batch of neighbors."
        )

    # The neighbors are evolved at the neighbor_rollout_steps + 1 times that start
    # the segment.
    length = neighbor_rollout_steps + 1
    ts_neighbors = batch.ts[:, :length]
    neighbors0 = batch.neighbors[:, 0]
    centers, neighbors = eqx.filter_vmap(
        lambda ts, center0, neighbors0_: evolve_neighborhood(
            model, ts, center0, neighbors0_, method=evolution
        )
    )(ts_neighbors, batch.centers[:, 0], neighbors0)
    if batch.ts.shape[1] > length:
        rest = eqx.filter_vmap(lambda ts, u0: model.predict(ts[:1], u0[None], ts))(
            batch.ts[:, length - 1 :], centers[:, -1]
        )
        centers = jnp.concatenate((centers, rest[:, 1:]), axis=1)

    if not exact_neighbors:
        neighbors_exact = None
    elif evolution == "exact":
        neighbors_exact = neighbors
    else:
        neighbors_exact = eqx.filter_vmap(
            lambda ts, states0: exact_neighbor_solve(model, ts, states0)
        )(ts_neighbors, neighbors0)
    return cast(
        Prediction,
        Prediction(
            centers=centers,
            neighbors=neighbors,
            neighbors_exact=neighbors_exact,
            jacobians=jacobians_,
        ),
    )


def _first_jacobians(
    model: AbstractDynamicsModel, batch: Batch
) -> Float[Array, "batch dim dim"]:
    """The model's Jacobian at the first observed state of each segment of `batch`.

    **Raises:**

    `ValueError` when `model` is not an `AbstractJacobianModel`.
    """
    if not isinstance(model, AbstractJacobianModel):
        raise ValueError(
            f"Jacobians need a model of class AbstractJacobianModel, got "
            f"{type(model).__name__}."
        )
    return jax.vmap(model.jacobian)(batch.centers[:, 0])
