"""The four metrics of the long run: the Sinkhorn divergence, the maximum mean
discrepancy and the KL divergence of the samples of the true and the model's runs, and
the spectral Hellinger distance of their trajectories."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import xarray as xr
from jaxtyping import Array, Float, PRNGKeyArray

from ..metrics import gaussian_mixture_kl_divergence, maximum_mean_discrepancy, sinkhorn
from ..metrics.statistical import mean_spectral_hellinger_distance
from ..models import AbstractDynamicsModel
from .metric import AbstractMetric
from .reference import EvaluationReference, LongRun, ReferenceLongRun
from .rollouts import Rollouts


class SinkhornDivergence(AbstractMetric):
    """The Sinkhorn divergence of the sample of the true long run and that of the
    model's, by `metrics.sinkhorn`.

    The dataset holds the scalar `sinkhorn` and the detail `sinkhorn_baseline`, the
    divergence of the true sample and the baseline sample of the reference, which is
    the value of a model that samples the true distribution (assumption C3 of the plan
    of `evaluation`).
    """

    name: ClassVar[str] = "sinkhorn"
    needs_long_run: ClassVar[bool] = True

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The Sinkhorn divergence of the long runs of `reference` and `rollouts`.

        **Raises:**

        `ValueError` when the reference or the rollouts hold no long run.
        """
        true, model_run = _long_runs_of(reference, rollouts)
        return _sample_distance_dataset(
            self.name,
            float(
                sinkhorn(jnp.asarray(true.run.samples), jnp.asarray(model_run.samples))
            ),
            float(
                sinkhorn(
                    jnp.asarray(true.run.samples), jnp.asarray(true.baseline_samples)
                )
            ),
        )


class MaximumMeanDiscrepancy(AbstractMetric):
    """The maximum mean discrepancy of the sample of the true long run and that of the
    model's, by `metrics.maximum_mean_discrepancy`.

    The dataset holds the scalar `mmd` and the detail `mmd_baseline`, the discrepancy
    of the true sample and the baseline sample of the reference (assumption C3 of the
    plan of `evaluation`).

    **Fields:**

    - `bandwidth`: the bandwidths of the multiscale kernel, in the standardized
        coordinates.
    """

    name: ClassVar[str] = "mmd"
    needs_long_run: ClassVar[bool] = True
    bandwidth: tuple[float, ...]

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The maximum mean discrepancy of the long runs of `reference` and
        `rollouts`.

        **Raises:**

        `ValueError` when the reference or the rollouts hold no long run.
        """
        true, model_run = _long_runs_of(reference, rollouts)
        true_samples = jnp.asarray(true.run.samples)
        return _sample_distance_dataset(
            self.name,
            float(
                maximum_mean_discrepancy(
                    true_samples, jnp.asarray(model_run.samples), self.bandwidth
                )
            ),
            float(
                maximum_mean_discrepancy(
                    true_samples, jnp.asarray(true.baseline_samples), self.bandwidth
                )
            ),
        )


class KLDivergence(AbstractMetric):
    """The KL divergence of the Gaussian mixture of the model's long-run sample from
    that of the true sample, by `metrics.gaussian_mixture_kl_divergence`.

    The true sample is `p`, the one that the points are drawn from (decision 10.10 of
    the plan of `evaluation`, `docs/design/kl-divergence.md`). The dataset holds the
    scalar `kl_divergence` and the detail `kl_divergence_baseline`, the divergence of
    the baseline sample of the reference from the true sample (assumption C3 of the
    plan). Both estimates draw with `key`, so that they share their random points.

    **Fields:**

    - `key`: the key of the Monte Carlo draws, set by the caller (rule R12).
    - `num_samples`: the number of points drawn from the mixture of the true sample.
    - `variance`: the variance of each Gaussian component, in the standardized
        coordinates.
    - `floor`: the density below which the density of the second mixture is raised.
    """

    name: ClassVar[str] = "kl_divergence"
    needs_long_run: ClassVar[bool] = True
    key: PRNGKeyArray
    num_samples: int = 1000
    variance: float = 1.0
    floor: float = 1e-10

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The KL divergence of the long runs of `reference` and `rollouts`.

        **Raises:**

        `ValueError` when the reference or the rollouts hold no long run.
        """
        true, model_run = _long_runs_of(reference, rollouts)
        true_samples = jnp.asarray(true.run.samples)
        variance = jnp.asarray(self.variance)
        floor = jnp.asarray(self.floor)
        return _sample_distance_dataset(
            self.name,
            float(
                _kl_divergence(
                    true_samples,
                    jnp.asarray(model_run.samples),
                    self.key,
                    self.num_samples,
                    variance,
                    floor,
                )
            ),
            float(
                _kl_divergence(
                    true_samples,
                    jnp.asarray(true.baseline_samples),
                    self.key,
                    self.num_samples,
                    variance,
                    floor,
                )
            ),
        )


class SpectralHellinger(AbstractMetric):
    """The spectral Hellinger distance of the true and the model's long runs, per test
    trajectory and averaged over trajectories.

    For each trajectory, `metrics.statistical.mean_spectral_hellinger_distance`
    compares the true and the model's states at the times after the discarded part of
    the run. The scalar `spectral_hellinger` is the mean over trajectories; the dataset
    holds no baseline, since the true run has one trajectory per test trajectory.

    **Fields:**

    - `smoothing`: the standard deviation of the kernel that smooths each power
        spectrum, in frequency bins.
    """

    name: ClassVar[str] = "spectral_hellinger"
    needs_long_run: ClassVar[bool] = True
    smoothing: int = 20

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The spectral Hellinger distance of the long runs of `reference` and
        `rollouts`.

        **Raises:**

        `ValueError` when the reference or the rollouts hold no long run.
        """
        true, model_run = _long_runs_of(reference, rollouts)
        first_kept = true.settings.first_kept_index(true.run.t.shape[0])
        distance = _mean_spectral_hellinger(
            jnp.asarray(true.run.states[:, first_kept:]),
            jnp.asarray(model_run.states[:, first_kept:]),
            self.smoothing,
        )
        return xr.Dataset({self.name: ((), float(distance))})


def _long_runs_of(
    reference: EvaluationReference, rollouts: Rollouts
) -> tuple[ReferenceLongRun, LongRun]:
    """The long runs of `reference` and `rollouts`, which raises `ValueError` when
    either is `None`."""
    if reference.long_run is None or rollouts.long_run is None:
        raise ValueError("The reference and the rollouts must both hold a long run.")
    return reference.long_run, rollouts.long_run


def _sample_distance_dataset(name: str, value: float, baseline: float) -> xr.Dataset:
    """The dataset of a distance of samples: `value` as the scalar `name`, and
    `baseline` as `<name>_baseline`."""
    return xr.Dataset({name: ((), value), f"{name}_baseline": ((), baseline)})


@eqx.filter_jit
def _kl_divergence(
    p: Float[Array, "num_p dim"],
    q: Float[Array, "num_q dim"],
    key: PRNGKeyArray,
    num_samples: int,
    variance: Float[Array, ""],
    floor: Float[Array, ""],
) -> Float[Array, ""]:
    """`metrics.gaussian_mixture_kl_divergence` under `eqx.filter_jit`, which holds
    `num_samples`, a Python integer, static."""
    return gaussian_mixture_kl_divergence(
        p, q, key, num_samples=num_samples, variance=variance, floor=floor
    )


@eqx.filter_jit
def _mean_spectral_hellinger(
    true: Float[Array, "trajectories time dim"],
    modeled: Float[Array, "trajectories time dim"],
    smoothing: int,
) -> Float[Array, ""]:
    """The mean over trajectories of `mean_spectral_hellinger_distance`, with
    `smoothing`, a Python integer, static."""
    distances = jax.vmap(
        lambda x1, x2: mean_spectral_hellinger_distance(x1, x2, smoothing=smoothing)
    )(true, modeled)
    return jnp.mean(distances)
