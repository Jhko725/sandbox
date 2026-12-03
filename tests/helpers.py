# From UniversalForceReconstruction tests/helpers.py at b80a341.
"""Shared test helpers: the named tolerances ``TOL``, solver settings ``SOLVER``, the
linear field and the linear neural ODE that several test files build, the model of a
given field, the clean Lorenz63 data of the tests and their files, the training view of
a dataset, and the small training configuration of ``configs/train.yaml``."""

from copy import replace
from pathlib import Path
from typing import cast

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float
from neighborwatch.continuous import (
    AbstractVectorField,
    Lorenz63,
    solve_ode_batch,
    SolverConfig,
)
from neighborwatch.data.dataset import (
    generate_ode_dataset,
    LyapunovSettings,
    TimeSeriesDataset,
)
from neighborwatch.data.view import DatasetView
from neighborwatch.models import AbstractVectorFieldModel, NeuralODE
from omegaconf import DictConfig


# Tolerances (float64 throughout). Every tolerance in the suite is an entry here, used
# by name, so that a tolerance is a documented decision rather than a per-test literal.
# Numbers that are *laws* (an asymptotic slope bound, a finite-difference step, a
# magnitude range for a strategy) are not tolerances and stay where the law is stated.
# Each entry says what it bounds and in which unit.
TOL: dict[str, float] = {
    # Absolute and relative, in the units of the vector field's derivative: autodiff
    # against a hand-written Jacobian, equal up to float64 rounding.
    "jacobian": 1e-12,
    # Absolute and relative, in the units of the state per unit time: the transformed
    # field against the same composition written out, equal up to float64 rounding.
    "transformed_field": 1e-12,
    # Absolute and relative, in the units of the state: an adaptive solve at
    # SOLVER["tight"] against the matrix exponential of SciPy.
    "linear_solve": 1e-8,
    # Absolute, in the units of the variance of the standardized state: the variance
    # of data standardized by their own statistics against 1, equal up to float64
    # rounding.
    "standardized_variance": 1e-12,
    # Absolute and relative, in the units of the state: a standardization followed by
    # its inverse against the states it started from, equal up to float64 rounding.
    "standardization_round_trip": 1e-12,
    # In standard deviations of a sample statistic: the bound of a test that compares
    # a sample variance with its expectation, two-sided, false alarm about 6e-7.
    "sampling_sigmas": 5.0,
    # Relative, in the units of a loss (state squared): a trajectory term from an
    # adaptive solve at SOLVER["tight"] of a zero vector field against its closed form.
    "trajectory_term": 1e-8,
    # Relative, in the units of a loss (state squared): a neighborhood term from an
    # adaptive solve at SOLVER["tight"] of a zero vector field against its closed form.
    "neighborhood_term": 1e-8,
    # Relative, in the units of a loss (state squared): a term recomputed after a
    # change of values that it does not read, equal up to float64 rounding.
    "unread_values": 1e-12,
    # Absolute, in the units of the state: two adaptive solves at SOLVER["tight"] of
    # the same neighborhood by different systems of equations.
    "neighborhood_evolution": 1e-8,
    # Absolute, in the units of a Lyapunov exponent (one over time): the error that the
    # adaptive solves at SOLVER["tight"] add to an exponent over a span of 200 time
    # units, beside the bound of the initial frame that the test derives.
    "lyapunov_solve": 1e-8,
    # Absolute, in the units of the entries of a linear vector field's matrix (one over
    # time): a linear neural ODE after 200 Adam steps on exact solutions of a linear
    # system against the system's matrix; the fit reaches about 1e-4.
    "trainer_fit": 1e-3,
    # Relative, in the units of each leaf of a training state (model parameters,
    # optimizer moments): a run resumed from its checkpoint against an uninterrupted
    # run of the same steps, equal up to float64 rounding.
    "resumed_state": 1e-12,
    # Relative, in the units of the state: the prediction of a model restored from its
    # checkpoint against that of the model in memory, equal up to float64 rounding.
    "restored_prediction": 1e-12,
    # Relative, in the units of the Jacobian or of the vector field: a model that wraps
    # the true system against the true system, equal up to float64 rounding. The bound
    # of the Jacobian is also that of the standardized Jacobian against the
    # unstandardized one of tests/oracles.py, conjugated by the scale.
    "true_system_metric": 1e-10,
    # Relative, in the units of a flow-map Jacobian: a model that wraps the true system
    # solved at SOLVER["tight_bounded"] against it solved at SOLVER["bounded"].
    "true_system_flow_map": 1e-6,
    # Absolute, in the units of a cosine (dimensionless): the forecast of the true
    # system at SOLVER["tight_bounded"] against data solved at SOLVER["data"].
    "true_system_cosine": 1e-10,
    # Absolute, in the units of a relative error (dimensionless): the relative errors of
    # two linear fields, and of their flows over one step at SOLVER["tight_bounded"],
    # against the closed forms written with SciPy's `expm`.
    "linear_metric": 1e-8,
    # In standard errors of a Monte Carlo mean (dimensionless): the Gaussian-mixture KL
    # divergence against its closed form, two-sided, false alarm about 6e-5 (plan of
    # evaluation, item 4.3).
    "kl_sampling_sigmas": 4.0,
    # Absolute, in the units of a KL divergence (nats): the divergence of a sample with
    # itself against 0, equal up to float64 rounding.
    "kl_self": 1e-12,
    # Absolute, in the units of each distance (dimensionless for the MMD, nats for the
    # KL divergence): the long run of the true system as a model against the same run,
    # whose samples are equal, so each distance is 0 up to float64 rounding (plan of
    # evaluation, section 6.5).
    "true_system_distribution": 1e-8,
    # Absolute, in the units of the Sinkhorn divergence (state squared): the divergence
    # of a sample with itself is not 0 but the residual of ott-jax's convergence
    # threshold 0.001 in `metrics.sinkhorn`, measured at about 4e-8.
    "true_system_sinkhorn": 1e-6,
    # Ratio of the Sinkhorn divergence of the true system as a model to its baseline
    # (dimensionless): below it, the divergence reads as 0 beside the value of two
    # disjoint samples of the true run.
    "sinkhorn_baseline_ratio": 1e-3,
    # Absolute, in the units of a Hellinger distance (dimensionless): a distribution, or
    # a power spectrum, against itself. Rounding of order 1e-16 in `1 - sum(...)` comes
    # out of the square root as 1e-8, so the bound sits above it.
    "hellinger_self": 1e-6,
    # Absolute, in the units of a Lyapunov exponent (one over time): the spectrum of the
    # true system as a model against the spectrum of the same call on the system,
    # equal up to float64 rounding.
    "true_system_lyapunov": 1e-10,
}

# Solver settings of the tests, each with what it is for.
SOLVER: dict[str, SolverConfig] = {
    # An adaptive solve well below TOL["linear_solve"], with no bound on the steps.
    "tight": SolverConfig(rtol=1e-12, atol=1e-12, max_steps=None),
    # An adaptive solve whose bound on the steps ends a solve through a finite-time
    # blow-up, which raises.
    "bounded": SolverConfig(rtol=1e-8, atol=1e-8, max_steps=4096, throw=True),
    # The tolerances of scripts/data_generation/configs/system/lorenz63.yaml, for the
    # small datasets that the tests generate, with no bound on the steps of a burn-in.
    "data": SolverConfig(rtol=1e-8, atol=1e-10, max_steps=None),
    # As "bounded", but a failed solve returns non-finite states instead of raising.
    "bounded_no_throw": SolverConfig(rtol=1e-8, atol=1e-8, max_steps=4096, throw=False),
    # As "tight", with the bound on the steps that reverse-mode differentiation of a
    # solve needs, for the forecasts and the steps of the data of the tests.
    "tight_bounded": SolverConfig(rtol=1e-12, atol=1e-12, max_steps=16384),
}


class LinearField(AbstractVectorField):
    """The linear field `x' = A x`."""

    matrix: Float[Array, "dim dim"]
    dim: int = eqx.field(static=True)

    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The product `A u`."""
        return self.matrix @ u


class FieldModel(AbstractVectorFieldModel, strict=True):
    """A model whose dynamics are a given vector field, so that a true system can be
    evaluated as a model.

    **Fields:**

    - `field`: the vector field.
    - `solver`: the settings of every solve of the field.
    - `dim`: the `dim` of `field`.
    """

    field: AbstractVectorField
    solver: SolverConfig = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivative of `field` at the state `u`."""
        return self.field.vector_field(u)


def field_model(field: AbstractVectorField, solver: SolverConfig) -> FieldModel:
    """The `FieldModel` of `field`, with the dimension of `field`."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(FieldModel, FieldModel(field=field, solver=solver, dim=field.dim))


def linear_ode(weight: Float[Array, "dim dim"], solver: SolverConfig) -> NeuralODE:
    """A neural ODE whose network is one linear layer `u -> weight @ u`."""
    dim = weight.shape[0]
    layer = eqx.nn.Linear(dim, dim, use_bias=False, key=jax.random.key(0))
    layer = eqx.tree_at(lambda layer_: layer_.weight, layer, weight)
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(NeuralODE, NeuralODE(network=layer, solver=solver, dim=dim))


def lorenz63_dataset(
    num_trajectories: int, t_end: float, *, seed: int
) -> TimeSeriesDataset:
    """Clean Lorenz63 data at a step of 0.01 from time 0 to `t_end`, end excluded.

    Each initial state is a standard normal draw run for 50 time units first, so that
    the trajectories start on the attractor; the solve uses `SOLVER["data"]`.

    **Arguments:**

    - `num_trajectories`: the number of trajectories.
    - `t_end`: the end of the recorded times.
    - `seed`: the seed of the key that draws the initial states.

    **Returns:**

    The dataset in the coordinates of the system, without period, Lyapunov spectrum
    or Lyapunov settings.
    """
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    system = cast(Lorenz63, Lorenz63())
    drawn = jax.random.normal(jax.random.key(seed), (num_trajectories, system.dim))
    u0 = solve_ode_batch(
        system, jnp.asarray([0.0, 50.0]), drawn, SOLVER["data"], batch_size=None
    )[:, -1]
    return generate_ode_dataset(
        system, jnp.arange(0.0, t_end, 0.01), u0, SOLVER["data"], batch_size=None
    )


def training_view(
    dataset: TimeSeriesDataset,
    *,
    num_trajectories: int | None = None,
    noise_level: float = 0.1,
    noise_seed: int = 0,
) -> DatasetView:
    """The view of `dataset` standardized by the statistics of its own trajectories."""
    return DatasetView.training(
        dataset,
        num_trajectories=num_trajectories,
        noise_level=noise_level,
        noise_seed=noise_seed,
    )


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
"""The configuration tree of ``scripts/train.py`` and the settings of an evaluation."""
SPLITS = ("train", "validation", "test")
"""The splits of the data files of a run."""
NEIGHBOR_METHODS = ("efficient_neighborhood",)
"""The methods whose method file has a ``selection`` block, and so a neighbor table."""


def write_lorenz63_files(directory: Path) -> dict[str, Path]:
    """Write the train, validation and test files of Lorenz63 datasets of 4
    trajectories and 200 points (`lorenz63_dataset` to the time 2), one seed per
    split, into `directory`.

    The period is a placeholder that the file layout needs. The spectrum is a Lorenz63
    spectrum at the classical parameters, as `tests/test_evaluation_metrics.py` stores
    one; its positive largest exponent sets the length of a long run. The Lyapunov
    settings are short, for a test.

    **Returns:**

    The path of each split's file, under the split's name.
    """
    paths = {}
    for seed, split in enumerate(SPLITS):
        dataset = lorenz63_dataset(4, 2.0, seed=seed)
        paths[split] = directory / f"lorenz63_{split}.hdf5"
        replace(
            dataset,
            period=1.0,
            lyapunovs=np.array([0.9056, 0.0, -14.5723]),
            lyapunov_settings=LyapunovSettings(t_max=4.0, dt=0.2, rtol=1e-8, atol=1e-8),
        ).to_hdf5(paths[split])
    return paths


def compose_train(*overrides: str) -> DictConfig:
    """``configs/train.yaml`` composed with `overrides`, as `scripts/train.py` sees
    it."""
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return hydra.compose("train", overrides=list(overrides))


def small_train_config(
    method: str, files: dict[str, Path], *overrides: str
) -> DictConfig:
    """The configuration of `method` on `files`, with 4 steps, an evaluation every 2,
    a small model, small batches and wandb disabled; `overrides` come last."""
    neighbors = ["method.num_neighbors=4"] if method in NEIGHBOR_METHODS else []
    return compose_train(
        f"method={method}",
        *(f"data.files.{split}={files[split]}" for split in SPLITS),
        "data.noise_level=0.1",
        "model.width=8",
        "model.depth=1",
        "method.batch_size=8",
        *neighbors,
        "training.num_steps=4",
        "training.eval_every=2",
        "training.validation_batch_size=32",
        "training.print_every=1",
        "training.wandb.mode=disabled",
        *overrides,
    )
