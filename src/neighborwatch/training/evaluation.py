"""The validation metrics of a model on fixed batches.

`Evaluator` is the ``evaluate`` callable that `Trainer.train` takes. It computes every
term of the method's `Loss` on the fixed validation batches of `validation_batches`,
the loss at its default weights, and the trajectory loss of the centers. The last is
computed by a plain `TrajectoryTerm` for every method, so it is the one number that
compares methods and selects the checkpoint (decisions 10.6 and 10.8 of the plan of
`runner`).
"""

from collections.abc import Sequence
from functools import cached_property
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from neighborwatch.data.loaders import Batch
from neighborwatch.losses import Loss, TrajectoryTerm
from neighborwatch.models import AbstractDynamicsModel


# The metric names that the evaluator gives to values other than a term of the loss.
_TRAJECTORY_LOSS = "trajectory_loss"
_LOSS = "loss"


class Evaluator:
    """The validation metrics of a model: each term of a loss, the loss at its default
    weights, and the trajectory loss of the centers, averaged over fixed batches.

    The value of a term, and of the loss, is the mean of its values on the batches,
    each weighted by the number of valid centers of the batch (`Batch.valid`; decision
    C8 of the plan of `runner`). A term that averages over the valid centers of a
    batch, such as `NeighborhoodTerm`, then averages over the valid centers of all
    batches. A batch with no valid center has weight zero and does not count; when no
    batch has a valid center, a call raises.

    ``val/trajectory_loss`` is the mean squared error of the predicted centers over all
    validation segments (item 5.2 of the plan of `runner`). It is computed by a plain
    `TrajectoryTerm()` whatever the loss's own trajectory term is, since the term of
    the efficient method also counts the neighbors. Its batches are weighted by their
    numbers of centers, valid or not, because the plain term averages over every center
    of a batch: the value then does not depend on a neighbor table, and a method with a
    table reports the number that a method without one reports on the same data. The
    centers are predicted twice per batch, once for the loss and once for this term.

    The values of each batch are computed by one jitted function, compiled once per
    batch shape, and a call reads them from the device once.

    Nothing is computed at construction (R3).

    **Arguments:**

    - `loss`: the loss of the method.
    - `batches`: the validation batches, as `validation_batches` returns them.

    **Raises:**

    `ValueError` when a term of `loss` is named ``trajectory_loss`` or ``loss``, the
    metric names that the evaluator gives to other values.
    """

    def __init__(self, loss: Loss, batches: Sequence[Batch]) -> None:
        reserved = sorted({_TRAJECTORY_LOSS, _LOSS} & set(loss.terms))
        if reserved:
            raise ValueError(
                f"The terms {reserved} have names that the evaluator gives to other "
                "metrics."
            )
        self.loss = loss
        self.batches = list(batches)

    @cached_property
    def _trajectory_loss(self) -> Loss:
        """The loss of one plain `TrajectoryTerm` at weight 1, which gives
        ``val/trajectory_loss``."""
        # ty reads an equinox constructor as returning `Module`; type-level only.
        return cast(
            Loss,
            Loss(
                {_TRAJECTORY_LOSS: TrajectoryTerm()},
                {_TRAJECTORY_LOSS: 1.0},
                None,
                None,
            ),
        )

    def __call__(self, model: AbstractDynamicsModel) -> dict[str, float]:
        """The validation metrics of `model`.

        **Arguments:**

        - `model`: the model.

        **Returns:**

        ``val/trajectory_loss``, ``val/<name>`` for every term of the loss, and
        ``val/loss`` at the loss's default weights. ``val/trajectory_loss`` is the
        mean over the batches weighted by their numbers of centers, and every other
        value the mean weighted by their numbers of valid centers.

        **Raises:**

        `ValueError` when no batch has a valid center, since every weight is then zero.
        """
        outputs = jax.device_get(
            [
                _jitted_batch_metrics(self.loss, self._trajectory_loss, model, batch)
                for batch in self.batches
            ]
        )
        valid_counts = np.asarray([count for _, count in outputs], dtype=np.float64)
        if valid_counts.sum() == 0:
            raise ValueError(
                f"None of the {len(self.batches)} validation batches has a valid "
                "center, so no term has a weighted mean."
            )
        center_counts = np.asarray(
            [batch.centers.shape[0] for batch in self.batches], dtype=np.float64
        )
        return {
            f"val/{name}": _weighted_mean(
                [metrics[name] for metrics, _ in outputs],
                center_counts if name == _TRAJECTORY_LOSS else valid_counts,
            )
            for name in outputs[0][0]
        }


def _weighted_mean(
    values: list[Float[np.ndarray, ""]], weights: Float[np.ndarray, " batches"]
) -> float:
    """The mean of the batch values `values` weighted by `weights`."""
    return float(np.dot(weights, values) / weights.sum())


def _batch_metrics(
    loss: Loss, trajectory_loss: Loss, model: AbstractDynamicsModel, batch: Batch
) -> tuple[dict[str, Float[Array, ""]], Int[Array, ""]]:
    """The metrics of one batch by name, without the prefix ``val/``, and its number
    of valid centers.

    **Arguments:**

    - `loss`: the loss of the method, at its default weights.
    - `trajectory_loss`: the loss of one plain `TrajectoryTerm`.
    - `model`: the model.
    - `batch`: the batch.

    **Returns:**

    The trajectory loss, each term of `loss` by its name and `loss` at its default
    weights; and the number of valid centers of `batch`.
    """
    total, values = loss(model, batch)
    trajectory, _ = trajectory_loss(model, batch)
    metrics = {name: values[name] for name in loss.terms}
    metrics[_TRAJECTORY_LOSS] = trajectory
    metrics[_LOSS] = total
    return metrics, jnp.sum(batch.valid)


# One compiled program per shape of the batch and of the model; the loss's structure is
# static.
_jitted_batch_metrics = eqx.filter_jit(_batch_metrics)
