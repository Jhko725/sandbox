"""The kinds of neighborhood discrepancy: the mismatch between the predicted and the
observed neighbors of one center at one time."""

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.metrics.measure_distances import maximum_mean_discrepancy


class AbstractNeighborhoodDiscrepancy(eqx.Module):
    """A neighborhood discrepancy of one center at one time.

    It receives the positions of the neighbors and the centers, predicted and observed;
    a kind that compares displacements forms them from these.
    """

    @abc.abstractmethod
    def __call__(
        self,
        predicted_neighbors: Float[Array, "neighbors dim"],
        observed_neighbors: Float[Array, "neighbors dim"],
        predicted_center: Float[Array, " dim"],
        observed_center: Float[Array, " dim"],
    ) -> Float[Array, ""]:
        """The discrepancy between the predicted and the observed neighborhood.

        **Arguments:**

        - `predicted_neighbors`: the predicted positions of the neighbors.
        - `observed_neighbors`: the observed positions of the same neighbors.
        - `predicted_center`: the predicted center.
        - `observed_center`: the observed center.

        **Returns:**

        A non-negative scalar, zero when the predicted and the observed arguments are
        equal.
        """
        ...


class MMDDiscrepancy(AbstractNeighborhoodDiscrepancy):
    """The MMD discrepancy: the squared maximum mean discrepancy between the predicted
    and the observed neighbor positions, as two samples.

    It ignores the centers and the pairing of the neighbors, as the submitted method
    does (decision 10.15), and it is the V-statistic of `maximum_mean_discrepancy` with
    fixed bandwidths (decision 10.14).

    **Fields:**

    - `bandwidth`: the bandwidths of the multiscale kernel.
    """

    bandwidth: tuple[float, ...] = eqx.field(static=True)

    def __call__(
        self,
        predicted_neighbors: Float[Array, "neighbors dim"],
        observed_neighbors: Float[Array, "neighbors dim"],
        predicted_center: Float[Array, " dim"],
        observed_center: Float[Array, " dim"],
    ) -> Float[Array, ""]:
        """The MMD between the neighbor positions; the centers are not read."""
        del predicted_center, observed_center
        return maximum_mean_discrepancy(
            predicted_neighbors, observed_neighbors, self.bandwidth
        )


class PairedDisplacementDiscrepancy(AbstractNeighborhoodDiscrepancy):
    """The paired displacement discrepancy with squared error: the mean over neighbors
    and components of the squared difference between each predicted displacement and
    the observed displacement of the same neighbor.

    A displacement is a neighbor minus its center, predicted against predicted and
    observed against observed (assumption A2 of the handoff
    `docs/plans/2026-12-01-contracts.md`).
    """

    def __call__(
        self,
        predicted_neighbors: Float[Array, "neighbors dim"],
        observed_neighbors: Float[Array, "neighbors dim"],
        predicted_center: Float[Array, " dim"],
        observed_center: Float[Array, " dim"],
    ) -> Float[Array, ""]:
        """The mean squared difference of the paired displacements."""
        predicted = predicted_neighbors - predicted_center
        observed = observed_neighbors - observed_center
        return jnp.mean((predicted - observed) ** 2)
