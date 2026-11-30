"""The shared prediction of one batch, from which every term of a loss is computed."""

from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.data.loaders import Batch
from neighborwatch.models import AbstractDynamicsModel, AbstractJacobianModel

from .propagation import exact_neighbor_solve, get_propagation


class Prediction(eqx.Module):
    """The model's prediction of one batch, computed once per batch.

    **Fields:**

    - `centers`: the predicted segment of each center.
    - `neighbors`: the neighbors of each center evolved by the loss's propagation over
        the neighbor rollout length, or `None` for a loss without neighbor terms.
    - `neighbors_exact`: the neighbors evolved by the exact neighbor solve, or `None`
        when no term asks for them. With the propagation `exact` it is the array of
        `neighbors` itself.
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
    propagation: str | None,
    neighbor_rollout_length: int | None,
    *,
    exact_neighbors: bool,
    jacobians: bool,
) -> Prediction:
    """The prediction of `batch` by `model`.

    Without a propagation, each center's segment is predicted from its first state.
    With one, the propagation evolves each center and its neighbors over the first
    `neighbor_rollout_length` times of the segment, and the center's prediction then
    continues from its last propagated state to the end of the segment. The centers of
    the first steps therefore come out of the propagation's own solve, as in the
    submitted method.

    **Arguments:**

    - `model`: the model.
    - `batch`: the batch; it holds neighbors when `propagation` is given.
    - `propagation`: the name of a propagation in `PROPAGATIONS`, or `None`.
    - `neighbor_rollout_length`: the number of times over which neighbors are evolved,
        given with `propagation`.
    - `exact_neighbors`: whether to fill `neighbors_exact`, which needs `propagation`.
        Each neighbor is then predicted on its own over its center's times; with the
        propagation `exact` the neighbors are solved once and the array is shared
        (decision 10.23).
    - `jacobians`: whether to fill `jacobians`, which needs an `AbstractJacobianModel`.

    **Returns:**

    The prediction.

    **Raises:**

    `ValueError` when only one of `propagation` and `neighbor_rollout_length` is given,
    when `exact_neighbors` is set without a propagation, when `batch` holds no
    neighbors and a propagation is given, or when `jacobians` is set and `model` is not
    an `AbstractJacobianModel`.
    """
    jacobians_ = _first_jacobians(model, batch) if jacobians else None
    if (propagation is None) != (neighbor_rollout_length is None):
        raise ValueError(
            "propagation and neighbor_rollout_length are given together or not at all."
        )
    if propagation is None or neighbor_rollout_length is None:
        if exact_neighbors:
            raise ValueError("exact_neighbors needs a propagation.")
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
        raise ValueError(f"The propagation {propagation!r} needs a batch of neighbors.")

    length = neighbor_rollout_length
    ts_neighbors = batch.ts[:, :length]
    neighbors0 = batch.neighbors[:, 0]
    solve = get_propagation(propagation).solve
    centers, neighbors = eqx.filter_vmap(
        lambda ts, center0, neighbors0_: solve(model, ts, center0, neighbors0_)
    )(ts_neighbors, batch.centers[:, 0], neighbors0)
    if batch.ts.shape[1] > length:
        rest = eqx.filter_vmap(lambda ts, u0: model.predict(ts[:1], u0[None], ts))(
            batch.ts[:, length - 1 :], centers[:, -1]
        )
        centers = jnp.concatenate((centers, rest[:, 1:]), axis=1)

    if not exact_neighbors:
        neighbors_exact = None
    elif propagation == "exact":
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
