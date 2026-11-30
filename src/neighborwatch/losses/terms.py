"""The terms of a loss: pure functions of the shared prediction and the batch.

Each term declares what it needs, so that `Loss.check` can fail with the term's name
before training: whether it reads neighbors, whether it reads the neighbors of the
exact neighbor solve, whether it reads the model's Jacobians, and the model rung it
accepts.
"""

import abc
from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import AbstractVectorField
from neighborwatch.data.loaders import Batch
from neighborwatch.metrics.measure_distances import maximum_mean_discrepancy
from neighborwatch.models import AbstractDynamicsModel, AbstractJacobianModel

from .discrepancies import AbstractNeighborhoodDiscrepancy
from .prediction import Prediction


class AbstractTerm(eqx.Module):
    """One term of a loss, a scalar computed from the prediction and the batch."""

    @property
    @abc.abstractmethod
    def needs_neighbors(self) -> bool:
        """Whether the term reads neighbors, which the batch and the prediction must
        then hold."""

    @property
    @abc.abstractmethod
    def needs_exact_neighbors(self) -> bool:
        """Whether the term reads `Prediction.neighbors_exact`."""

    @property
    @abc.abstractmethod
    def needs_jacobians(self) -> bool:
        """Whether the term reads `Prediction.jacobians`."""

    @property
    @abc.abstractmethod
    def model_requirement(self) -> type[AbstractDynamicsModel]:
        """The model class that the term accepts."""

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

    The mean runs over every time of a segment, the first included, where the
    prediction starts from the observation (decision 10.14). With `include_neighbors`
    the segments of the neighbors, predicted by the exact neighbor solve, count as
    further centers: the term is then the mean over centers and neighbors of each
    one's own mean squared error, as the efficient method of the submission computed
    (decision 10.17). The neighbors of a center that is not valid count too, as they
    did there.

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

    @property
    def needs_jacobians(self) -> bool:
        """Never."""
        return False

    @property
    def model_requirement(self) -> type[AbstractDynamicsModel]:
        """Any model."""
        return AbstractDynamicsModel

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean squared error of the centers, and of the neighbors with
        `include_neighbors`."""
        if not self.include_neighbors:
            return jnp.mean((prediction.centers - batch.centers) ** 2)
        if prediction.neighbors_exact is None or batch.neighbors is None:
            raise ValueError("TrajectoryTerm with include_neighbors needs neighbors.")
        length = prediction.neighbors_exact.shape[1]
        centers = jnp.mean((prediction.centers - batch.centers) ** 2, axis=(1, 2))
        neighbors = jnp.mean(
            (prediction.neighbors_exact - batch.neighbors[:, :length]) ** 2,
            axis=(1, 3),
        )
        # Center-major order, as the old class flattened the neighbors.
        return jnp.mean(jnp.concatenate((centers, neighbors.reshape(-1))))


class NeighborhoodTerm(AbstractTerm):
    """The neighborhood loss: the neighborhood discrepancy, averaged over the times of
    the neighbor rollout and then over the valid centers of the batch.

    The mean over times includes the first time (decision 10.14). The mean over centers
    divides by the number of valid centers, or by 1 when there is none.

    **Fields:**

    - `discrepancy`: the kind of neighborhood discrepancy.
    """

    discrepancy: AbstractNeighborhoodDiscrepancy

    @property
    def needs_neighbors(self) -> bool:
        """Always."""
        return True

    @property
    def needs_exact_neighbors(self) -> bool:
        """Never: the term reads the neighbors of the loss's propagation."""
        return False

    @property
    def needs_jacobians(self) -> bool:
        """Never."""
        return False

    @property
    def model_requirement(self) -> type[AbstractDynamicsModel]:
        """Any model; the propagation states its own requirement."""
        return AbstractDynamicsModel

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
        per_center = jnp.mean(per_time, axis=1)
        return jnp.sum(per_center * batch.valid) / jnp.clip(jnp.sum(batch.valid), min=1)


class _CenterTerm(AbstractTerm):
    """A term that reads the predicted centers and any model, and no neighbors or
    Jacobians."""

    @property
    def needs_neighbors(self) -> bool:
        """Never."""
        return False

    @property
    def needs_exact_neighbors(self) -> bool:
        """Never."""
        return False

    @property
    def needs_jacobians(self) -> bool:
        """Never."""
        return False

    @property
    def model_requirement(self) -> type[AbstractDynamicsModel]:
        """Any model."""
        return AbstractDynamicsModel


class UnconditionalRegularization(_CenterTerm):
    """The unconditional regularization of DySLIM: at each time, the MMD between the
    predicted centers of the batch and the observed initial states, averaged over the
    times of the segment.

    The predicted centers at each time are one sample, and the observed first states of
    the segments are the other. The MMD is `maximum_mean_discrepancy`, the V-statistic
    of the authors' code (Schiff et al. 2024, DySLIM, ICML; decision 10.18), and the
    mean over times includes the first time (decision 10.14).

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
        return jnp.mean(per_time)


class ConditionalRegularization(_CenterTerm):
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
        return jnp.mean(per_time)


JacobianTargets = Callable[[Float[Array, " dim"]], Float[Array, "dim dim"]]
"""A map from a state to the target Jacobian of the dynamics at that state."""


def true_system_targets(system: AbstractVectorField) -> JacobianTargets:
    """The Jacobians of a true system as targets, by differentiating its vector field.

    **Arguments:**

    - `system`: the true system, in the coordinates of the data.

    **Returns:**

    The map from a state to the Jacobian of `system` there, a pytree that holds
    `system`.
    """
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(JacobianTargets, eqx.Partial(jacobian, system))


class JacobianMatchingTerm(AbstractTerm):
    """The Jacobian matching term: the mean squared difference between the model's
    Jacobian and a target Jacobian at the first observed state of each segment.

    The square is averaged over the entries of each matrix and then over the segments.
    The model's Jacobians come from the prediction (`Prediction.jacobians`); the targets
    come from `targets`, whose one provider is `true_system_targets` (decision 10.19).

    **Fields:**

    - `targets`: the map from a state to its target Jacobian.
    """

    targets: JacobianTargets

    @property
    def needs_neighbors(self) -> bool:
        """Never."""
        return False

    @property
    def needs_exact_neighbors(self) -> bool:
        """Never."""
        return False

    @property
    def needs_jacobians(self) -> bool:
        """Always."""
        return True

    @property
    def model_requirement(self) -> type[AbstractDynamicsModel]:
        """A model that gives its Jacobian."""
        return AbstractJacobianModel

    def __call__(self, prediction: Prediction, batch: Batch) -> Float[Array, ""]:
        """The mean over segments of the mean squared difference of the Jacobians at
        the first observed state."""
        if prediction.jacobians is None:
            raise ValueError("JacobianMatchingTerm needs the model's Jacobians.")
        targets = jax.vmap(self.targets)(batch.centers[:, 0])
        per_segment = jnp.mean((prediction.jacobians - targets) ** 2, axis=(1, 2))
        return jnp.mean(per_segment)
