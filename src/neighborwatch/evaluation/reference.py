"""The reference of an evaluation: the clean test states and the true system, both in
the training coordinates, and the long run of the true system with its samples."""

import math
from copy import replace
from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from ..continuous import AbstractVectorField, solve_ode_batch, SolverConfig
from ..data.dataset import LyapunovSettings
from ..data.view import DatasetView
from ..transforms import TransformedODE


# The fold-in indices of the keys of the long run's draws, from the key of
# `LongRunSettings.seed`. The samples of the true run and of the model's run share the
# first, so that both are drawn at the same trajectories and times; the baseline sample
# of the true run has the second.
_SAMPLE_DRAW = 0
_BASELINE_DRAW = 1


@dataclass(frozen=True, kw_only=True)
class LongRunSettings:
    """The length of the long run and the size of its samples, which the distribution
    metrics read.

    The values of an evaluation are those of `configs/evaluate.yaml` (assumption C2 and
    decision 10.12 of the plan of `evaluation`); the class has no defaults.

    **Fields:**

    - `lyapunov_times`: the length of the run, in Lyapunov times of the largest stored
        exponent.
    - `num_samples`: the number of states in each sample.
    - `discard_fraction`: the fraction of the run's times, from its start, that no
        sample is drawn from.
    - `seed`: the seed of the key of every draw of the long run.
    """

    lyapunov_times: float
    num_samples: int
    discard_fraction: float
    seed: int

    def first_kept_index(self, num_times: int) -> int:
        """The index of the first time after the discarded part, of a run of
        `num_times` times: ``ceil(discard_fraction * num_times)``."""
        return math.ceil(self.discard_fraction * num_times)


@dataclass(frozen=True, eq=False, kw_only=True)
class LongRun:
    """A run from the first clean state of each test trajectory, far past the test
    file, and a sample of its states.

    **Fields:**

    - `t`: the times of the run, at the sampling interval of the test file.
    - `states`: the state of each trajectory at each time.
    - `samples`: states drawn without replacement from the times after the discarded
        part, pooled over trajectories, one per row.
    """

    t: Float[np.ndarray, " time"]
    states: Float[np.ndarray, "trajectories time dim"]
    samples: Float[np.ndarray, "samples dim"]

    @classmethod
    def from_states(
        cls,
        t: Float[np.ndarray, " time"],
        states: Float[np.ndarray, "trajectories time dim"],
        settings: LongRunSettings,
    ) -> "LongRun":
        """The long run of `states`, with its sample drawn with the key of
        `_SAMPLE_DRAW`.

        Two runs of one shape and one seed are sampled at the same trajectories and
        times, which is what makes the samples of the true run and of the model's run
        comparable state by state.

        **Arguments:**

        - `t`: the times of the run.
        - `states`: the state of each trajectory at each time.
        - `settings`: the settings of the run.

        **Returns:**

        The run with its sample of `settings.num_samples` states.
        """
        pooled = _pooled_after_discard(states, settings)
        indices = _draw_indices(
            _draw_key(settings, _SAMPLE_DRAW), pooled.shape[0], settings.num_samples
        )
        return cls(t=t, states=states, samples=pooled[np.asarray(indices)])


@dataclass(frozen=True, eq=False, kw_only=True)
class ReferenceLongRun:
    """The long run of the true system, the second sample that gives the baseline of a
    distribution metric, and the settings of both.

    **Fields:**

    - `run`: the long run of the true system.
    - `baseline_samples`: `settings.num_samples` states of the same pool as
        `run.samples`, drawn with the key of `_BASELINE_DRAW` from the states that
        `run.samples` does not hold (assumption C3 of the plan of `evaluation`).
    - `settings`: the settings, which the model's long run follows.
    """

    run: LongRun
    baseline_samples: Float[np.ndarray, "samples dim"]
    settings: LongRunSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class EvaluationReference:
    """What a model is evaluated against: the clean states of the test view and the
    true system, both in the standardized coordinates that the model was trained in.

    Every metric reads the clean states, and every forecast starts from a clean state
    (decision 10.2 of the plan of `evaluation`). The reference stays out of tracing:
    its arrays are NumPy, and `system` holds the standardization's NumPy leaves.

    **Fields:**

    - `t`: the times of the test view.
    - `clean`: the clean standardized states of each test trajectory.
    - `system`: the true system in the standardized coordinates.
    - `solver`: the settings of every solve of `system`.
    - `lyapunovs`: the Lyapunov spectrum stored in the test file, or `None`.
    - `lyapunov_settings`: the settings with which `lyapunovs` was computed, or
        `None`.
    - `long_run`: the long run of `system` with its samples, or `None` until
        `with_long_run` adds it.
    """

    t: Float[np.ndarray, " time"]
    clean: Float[np.ndarray, "trajectories time dim"]
    system: TransformedODE
    solver: SolverConfig
    lyapunovs: Float[np.ndarray, " dim"] | None
    lyapunov_settings: LyapunovSettings | None
    long_run: ReferenceLongRun | None = None

    @classmethod
    def build(
        cls,
        test_view: DatasetView,
        system: AbstractVectorField,
        solver: SolverConfig,
    ) -> "EvaluationReference":
        """The reference of a test view, with the true system wrapped in the view's
        standardization.

        **Arguments:**

        - `test_view`: the test set, in the standardization of the training set.
        - `system`: the true system in its own coordinates, those of the data file.
        - `solver`: the settings of every solve of the true system.

        **Returns:**

        The reference, with the clean states of `test_view` and the spectrum of its
        dataset, and without a long run.
        """
        dataset = test_view.dataset
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        transformed = cast(
            TransformedODE, TransformedODE(system, test_view.standardization)
        )
        return cls(
            t=test_view.t,
            clean=test_view.clean,
            system=transformed,
            solver=solver,
            lyapunovs=dataset.lyapunovs,
            lyapunov_settings=dataset.lyapunov_settings,
        )

    def long_run_times(self, settings: LongRunSettings) -> Float[np.ndarray, " time"]:
        """The times of a long run: from the first time of the reference, at its
        sampling interval `dt`, for ``ceil(lyapunov_times / (max(lyapunovs) * dt))``
        steps.

        **Arguments:**

        - `settings`: the settings of the run.

        **Returns:**

        The times, the first time of the reference included.

        **Raises:**

        `ValueError` when the reference stores no Lyapunov spectrum, or its largest
        exponent is not positive.
        """
        if self.lyapunovs is None or not np.max(self.lyapunovs) > 0:
            raise ValueError(
                "A long run is measured in Lyapunov times and needs a positive largest "
                f"exponent; the reference stores {self.lyapunovs}."
            )
        dt = float(self.t[1] - self.t[0])
        num_steps = math.ceil(
            settings.lyapunov_times / (float(np.max(self.lyapunovs)) * dt)
        )
        return self.t[0] + dt * np.arange(num_steps + 1)

    def with_long_run(
        self, settings: LongRunSettings, *, batch_size: int | None
    ) -> "EvaluationReference":
        """This reference with the long run of the true system, which the distribution
        metrics need.

        The true system is solved with `solver` from the first clean state of each
        test trajectory at the times of `long_run_times` (decision 10.3 of the plan of
        `evaluation`). The run's sample is that of `LongRun.from_states`, and the
        baseline sample is drawn from the rest of the same pool.

        **Arguments:**

        - `settings`: the settings of the long run.
        - `batch_size`: the number of trajectories solved at once, as in
            `solve_ode_batch`.

        **Returns:**

        A copy of this reference whose `long_run` holds the run, its baseline sample
        and `settings`.

        **Raises:**

        `ValueError` when the pool after the discarded part holds fewer than twice
        `settings.num_samples` states, and as `long_run_times` raises.
        """
        t = self.long_run_times(settings)
        states = np.asarray(
            _solve_long_run(
                self.system,
                jnp.asarray(t),
                jnp.asarray(self.clean[:, 0]),
                self.solver,
                batch_size=batch_size,
            )
        )
        pooled = _pooled_after_discard(states, settings)
        if pooled.shape[0] < 2 * settings.num_samples:
            raise ValueError(
                f"Two disjoint samples of {settings.num_samples} states need "
                f"{2 * settings.num_samples} states after the discarded part; the long "
                f"run has {pooled.shape[0]}."
            )
        run = LongRun.from_states(t, states, settings)
        sample_indices = _draw_indices(
            _draw_key(settings, _SAMPLE_DRAW), pooled.shape[0], settings.num_samples
        )
        rest = np.setdiff1d(np.arange(pooled.shape[0]), np.asarray(sample_indices))
        baseline_indices = _draw_indices(
            _draw_key(settings, _BASELINE_DRAW), rest.shape[0], settings.num_samples
        )
        long_run = ReferenceLongRun(
            run=run,
            baseline_samples=pooled[rest[np.asarray(baseline_indices)]],
            settings=settings,
        )
        return replace(self, long_run=long_run)


def _pooled_after_discard(
    states: Float[np.ndarray, "trajectories time dim"], settings: LongRunSettings
) -> Float[np.ndarray, "pooled dim"]:
    """The states after the discarded part of each trajectory, pooled into one row per
    state, trajectory by trajectory."""
    kept = states[:, settings.first_kept_index(states.shape[1]) :]
    return kept.reshape(-1, states.shape[-1])


def _draw_key(settings: LongRunSettings, draw: int) -> PRNGKeyArray:
    """The key of the draw `draw` of a long run: the key of `settings.seed` folded
    with `draw`, one of the module constants `_SAMPLE_DRAW` and `_BASELINE_DRAW`."""
    return jax.random.fold_in(jax.random.key(settings.seed), draw)


@eqx.filter_jit
def _draw_indices(
    key: PRNGKeyArray, num_pooled: int, num_samples: int
) -> Int[Array, " samples"]:
    """`num_samples` distinct indices below `num_pooled`, drawn with `key`."""
    return jax.random.choice(key, num_pooled, (num_samples,), replace=False)


@eqx.filter_jit
def _solve_long_run(
    system: AbstractVectorField,
    t: Float[Array, " time"],
    initial_states: Float[Array, "trajectories dim"],
    solver: SolverConfig,
    *,
    batch_size: int | None,
) -> Float[Array, "trajectories time dim"]:
    """`solve_ode_batch` of the true system, under `eqx.filter_jit`."""
    return solve_ode_batch(system, t, initial_states, solver, batch_size=batch_size)
