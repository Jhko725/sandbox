"""The terms of a loss: pure functions of the shared prediction and the batch.

Each term declares what it needs, so that `Loss.check` can fail with the term's name
before training: whether it reads neighbors, whether it reads the neighbors of the
exact neighbor solve, whether it reads the model's Jacobians, and the model rung it
accepts. `AbstractTerm` gives the needs of a term on the predicted centers, and a term
overrides only those that differ.
"""

import abc

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import AbstractVectorField
from neighborwatch.data.loaders import Batch
from neighborwatch.metrics.measure_distances import maximum_mean_discrepancy
from neighborwatch.models import AbstractDynamicsModel, AbstractJacobianModel

from .discrepancies import AbstractNeighborhoodDiscrepancy
from .prediction import Prediction


class AbstractTerm(eqx.Module):
    """One term of a loss, a scalar computed from the prediction and the batch.

    The four needs default to those of a term on the predicted centers: no neighbors,
    no neighbors of the exact neighbor solve, no Jacobians, and any model. A term
    overrides the properties whose value differs.
    """

    @property
    def needs_neighbors(self) -> bool:
        """Whether the term reads neighbors, which the batch and the prediction must
        then hold; false by default."""
        return False

    @property
    def needs_exact_neighbors(self) -> bool:
        """Whether the term reads `Prediction.neighbors_exact`; false by default."""
        return False

    @property
    def needs_jacobians(self) -> bool:
        """Whether the term reads `Prediction.jacobians`; false by default."""
        return False

    @property
    def required_model_type(self) -> type[AbstractDynamicsModel]:
        """The model class that the term accepts; any model by default."""
        return AbstractDynamicsModel

    def num_averaged(self, batch: Batch) -> Int[Array, ""]:
        """The number of items of `batch` that the term's mean runs over, which is the
        weight of the batch when the term's values on several batches are averaged; the
        number of centers by default.

        A term whose mean leaves out some centers, or counts more than the centers,
        overrides it."""
        return jnp.asarray(batch.centers.shape[0])

    @abc.abstractmethod
    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The value of the term.

        **Arguments:**

        - `prediction`: the prediction of `batch`.
        - `batch`: the batch.

        **Returns:**

        A scalar.
        """
        ...


class TrajectoryTerm(AbstractTerm):
    """The trajectory loss: the mean squared error between the predicted and the
    observed segments of the centers.

    The mean runs over the times of a segment after the first, since the prediction
    starts from the observation (decision 10.17 of the plan of `runner`). With
    `include_neighbors` the segments of the neighbors, predicted by the exact neighbor
    solve, count as further centers: the term is then the mean over centers and
    neighbors of each one's own mean squared error, as the efficient method of the
    submission computed (decision 10.17 of the plan of `contracts`). The neighbors of a
    center that is not valid do not count: they are copies of the center, which a batch
    holds to keep its shape (`Batch.valid`). The submission counted them.

    **Fields:**

    - `include_neighbors`: whether the neighbors count as further centers.
    """

    include_neighbors: bool = eqx.field(default=False, static=True)

    @property
    def needs_neighbors(self) -> bool:
        """`include_neighbors`."""
        return self.include_neighbors

    @property
    def needs_exact_neighbors(self) -> bool:
        """`include_neighbors`."""
        return self.include_neighbors

    def num_averaged(self, batch: Batch) -> Int[Array, ""]:
        """The number of centers, and with `include_neighbors` also the number of
        neighbors of the valid centers."""
        num_centers = jnp.asarray(batch.centers.shape[0])
        if not self.include_neighbors:
            return num_centers
        if batch.neighbors is None:
            raise ValueError("TrajectoryTerm with include_neighbors needs neighbors.")
        return num_centers + batch.neighbors.shape[2] * jnp.sum(batch.valid)

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean squared error of the centers, and with `include_neighbors` of the
        centers and the neighbors of the valid centers."""
        if not self.include_neighbors:
            return jnp.mean((prediction.centers[:, 1:] - batch.centers[:, 1:]) ** 2)
        if prediction.neighbors_exact is None or batch.neighbors is None:
            raise ValueError("TrajectoryTerm with include_neighbors needs neighbors.")
        length = prediction.neighbors_exact.shape[1]
        centers = jnp.mean(
            (prediction.centers[:, 1:] - batch.centers[:, 1:]) ** 2, axis=(1, 2)
        )
        neighbors = jnp.mean(
            (prediction.neighbors_exact[:, 1:] - batch.neighbors[:, 1:length]) ** 2,
            axis=(1, 3),
        )
        counted = jnp.broadcast_to(batch.valid[:, None], neighbors.shape)
        total = jnp.sum(centers) + jnp.sum(jnp.where(counted, neighbors, 0.0))
        return total / self.num_averaged(batch)


class NeighborhoodTerm(AbstractTerm):
    """The neighborhood loss: the neighborhood discrepancy, averaged over the times of
    the neighbor rollout and then over the valid centers of the batch.

    The mean over times leaves out the first time (decision 10.17 of the plan of
    `runner`). The mean over centers divides by the number of valid centers, or by 1
    when there is none.

    **Fields:**

    - `discrepancy`: the kind of neighborhood discrepancy.
    """

    discrepancy: AbstractNeighborhoodDiscrepancy

    @property
    def needs_neighbors(self) -> bool:
        """Always."""
        return True

    def num_averaged(self, batch: Batch) -> Int[Array, ""]:
        """The number of valid centers."""
        return jnp.sum(batch.valid)

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The masked mean over centers of the mean over times of the discrepancy."""
        if prediction.neighbors is None or batch.neighbors is None:
            raise ValueError("NeighborhoodTerm needs neighbors.")
        length = prediction.neighbors.shape[1]
        per_time = jax.vmap(jax.vmap(self.discrepancy))(
            prediction.neighbors,
            batch.neighbors[:, :length],
            prediction.centers[:, :length],
            batch.centers[:, :length],
        )
        per_center = jnp.mean(per_time[:, 1:], axis=1)
        return jnp.sum(per_center * batch.valid) / jnp.clip(jnp.sum(batch.valid), min=1)


class UnconditionalRegularization(AbstractTerm):
    """The unconditional regularization of DySLIM: at each time, the MMD between the
    predicted centers of the batch and the observed initial states, averaged over the
    times of the segment.

    The predicted centers at each time are one sample, and the observed first states of
    the segments are the other. The MMD is `maximum_mean_discrepancy`, the V-statistic
    of the authors' code (Schiff et al. 2024, DySLIM, ICML; decision 10.18), and the
    mean over times leaves out the first time (decision 10.17 of the plan of
    `runner`).

    **Fields:**

    - `bandwidth`: the bandwidths of the multiscale kernel.
    """

    bandwidth: tuple[float, ...] = eqx.field(static=True)

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean over times of the MMD between the predicted centers at that time
        and the observed initial states."""
        observed0 = batch.centers[:, 0]
        per_time = jax.vmap(
            lambda predicted: maximum_mean_discrepancy(
                predicted, observed0, self.bandwidth
            ),
            in_axes=1,
        )(prediction.centers)
        return jnp.mean(per_time[1:])


class ConditionalRegularization(AbstractTerm):
    """The conditional regularization of DySLIM: at each time, the MMD between the
    predicted and the observed centers of the batch at that time, averaged over the
    times of the segment.

    The MMD and the mean over times are those of `UnconditionalRegularization`.

    **Fields:**

    - `bandwidth`: the bandwidths of the multiscale kernel.
    """

    bandwidth: tuple[float, ...] = eqx.field(static=True)

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean over times of the MMD between the predicted and the observed
        centers at that time."""
        per_time = jax.vmap(
            lambda predicted, observed: maximum_mean_discrepancy(
                predicted, observed, self.bandwidth
            ),
            in_axes=(1, 1),
        )(prediction.centers, batch.centers)
        return jnp.mean(per_time[1:])


class JacobianMatchingTerm(AbstractTerm):
    """The Jacobian matching term: the mean squared difference between the model's
    Jacobian and the Jacobian of the true system at the first observed state of each
    segment.

    The square is averaged over the entries of each matrix and then over the segments.
    The model's Jacobians come from the prediction (`Prediction.jacobians`); the targets
    are the Jacobians of `system`, by `analysis.jacobian.jacobian`.

    **Fields:**

    - `system`: the true system, in the coordinates of the data.
    """

    system: AbstractVectorField

    @property
    def needs_jacobians(self) -> bool:
        """Always."""
        return True

    @property
    def required_model_type(self) -> type[AbstractDynamicsModel]:
        """A model that gives its Jacobian."""
        return AbstractJacobianModel

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean over segments of the mean squared difference of the Jacobians at
        the first observed state."""
        if prediction.jacobians is None:
            raise ValueError("JacobianMatchingTerm needs the model's Jacobians.")
        targets = eqx.filter_vmap(jacobian, in_axes=(None, 0))(
            self.system, batch.centers[:, 0]
        )
        per_segment = jnp.mean((prediction.jacobians - targets) ** 2, axis=(1, 2))
        return jnp.mean(per_segment)
