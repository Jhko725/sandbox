"""The validation metrics of a model on fixed batches.

`Evaluator` is the ``evaluate`` callable that `Trainer.train` takes. It computes every
term of the method's `Loss` on the fixed validation batches of
`SegmentData.validation_batches`, the loss at its default weights, and the trajectory
loss of the centers. The last is computed by a plain `TrajectoryTerm` for every method,
so it is the one number that compares methods and selects the checkpoint (decisions
10.6 and 10.8 of the plan of `runner`).
"""

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import cast, ClassVar

import equinox as eqx
import jax
import numpy as np
from jaxtyping import Array, Float, Int

from neighborwatch.data.loaders import Batch
from neighborwatch.losses import Loss, TrajectoryTerm
from neighborwatch.models import AbstractDynamicsModel


BatchValues = tuple[dict[str, Float[Array, ""]], dict[str, Int[Array, ""]]]
"""The value of each metric on one batch, and the number of items that its mean ran
over, both by metric name."""


class Evaluator:
    """The validation metrics of a model: each term of a loss, the loss at its default
    weights, and the trajectory loss of the centers, averaged over fixed batches.

    The value of a term is the mean of its values on the batches, each weighted by the
    number of items that the term averaged over in that batch
    (`AbstractTerm.num_averaged`). It is then the term's mean over all validation
    batches: `NeighborhoodTerm` averages over the valid centers of all batches, and a
    term on the centers averages over every center, whatever its validity. The loss is
    the sum of these values at the loss's default weights.

    ``val/trajectory_loss`` is the mean squared error of the predicted centers over all
    validation segments (item 5.2 of the plan of `runner`). It is computed by a plain
    `TrajectoryTerm()` whatever the loss's own trajectory term is, since the term of
    the efficient method also counts the neighbors. A method with a neighbor table
    then reports the number that a method without one reports on the same data. The
    centers are predicted twice per batch, once for the loss and once for this term.

    The values of each batch are computed by one jitted function, compiled once per
    batch shape, and a call reads them from the device once. Nothing is computed at
    construction (R3).

    **Arguments:**

    - `loss`: the loss of the method.
    - `batches`: the validation batches, as `SegmentData.validation_batches` returns
        them.

    **Raises:**

    `ValueError` when a term of `loss` is named ``trajectory_loss`` or ``loss``, the
    metric names that the evaluator gives to other values.
    """

    TRAJECTORY_LOSS: ClassVar[str] = "trajectory_loss"
    LOSS: ClassVar[str] = "loss"

    loss: Loss
    batches: list[Batch]

    def __init__(self, loss: Loss, batches: Sequence[Batch]) -> None:
        reserved = sorted({self.TRAJECTORY_LOSS, self.LOSS} & set(loss.terms))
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
                {self.TRAJECTORY_LOSS: TrajectoryTerm()},
                {self.TRAJECTORY_LOSS: 1.0},
                None,
                None,
            ),
        )

    @cached_property
    def batch_values(self) -> Callable[[AbstractDynamicsModel, Batch], BatchValues]:
        """The jitted ``(model, batch) -> (values, counts)``, compiled once per shape
        of the batch and of the model."""
        return eqx.filter_jit(self._batch_values)

    def _batch_values(self, model: AbstractDynamicsModel, batch: Batch) -> BatchValues:
        """The value of every term of the loss and of the trajectory loss on `batch`,
        and the number of items that each one's mean ran over."""
        losses = (self.loss, self._trajectory_loss)
        values = {
            name: value
            for loss in losses
            for name, value in loss.compute_terms(model, batch)[0].items()
        }
        counts = {
            name: term.num_averaged(batch)
            for loss in losses
            for name, term in loss.terms.items()
        }
        return values, counts

    def __call__(self, model: AbstractDynamicsModel) -> dict[str, float]:
        """The validation metrics of `model`.

        **Arguments:**

        - `model`: the model.

        **Returns:**

        ``val/trajectory_loss``, ``val/<name>`` for every term of the loss, and
        ``val/loss``, the sum of the terms' values at the loss's default weights.

        **Raises:**

        `ValueError` naming the term when its mean ran over nothing in every batch,
        such as a neighborhood term when no batch has a valid center.
        """
        outputs = jax.device_get(
            [self.batch_values(model, batch) for batch in self.batches]
        )
        metrics: dict[str, float] = {}
        for name in (*self.loss.terms, self.TRAJECTORY_LOSS):
            counts = [counts[name] for _, counts in outputs]
            if sum(counts) == 0:
                raise ValueError(
                    f"The term {name!r} averaged over nothing in the "
                    f"{len(self.batches)} validation batches."
                )
            values = [values[name] for values, _ in outputs]
            metrics[name] = float(np.average(values, weights=counts))
        metrics[self.LOSS] = sum(
            weight * metrics[name] for name, weight in self.loss.default_weights.items()
        )
        return {f"val/{name}": value for name, value in metrics.items()}
