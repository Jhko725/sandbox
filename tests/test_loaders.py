"""The draws of batches from `SegmentData`: training batches fixed by a key and
resumable from any step, validation batches that cover the segments at the starts
`0, S, 2S, ...` once, one compiled draw for data records of the same shapes, and three
trainer steps on the training batches of each kind of loss.

The batch of the efficient method against vanilla's lives here until the configuration
tree moves (unit 6 of the plan of `runner`).
"""

import itertools
from pathlib import Path
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from helpers import linear_ode, lorenz63_dataset, SOLVER, training_view
from jaxtyping import PRNGKeyArray
from neighborwatch.data.loaders import (
    Batch,
    draw_batch,
    SegmentData,
    training_batches,
    validation_batches,
)
from neighborwatch.data.view import DatasetView
from neighborwatch.losses import (
    Loss,
    NeighborhoodTerm,
    PairedDisplacementDiscrepancy,
    TrajectoryTerm,
)
from neighborwatch.neighborhood.selection import build_neighbor_table, SelectionSettings
from neighborwatch.neighborhood.table import NeighborTable
from neighborwatch.training.loggers import ListLogger
from neighborwatch.training.trainer import Trainer
from omegaconf import OmegaConf


_CONFIGS = Path(__file__).resolve().parents[1] / "scripts" / "training" / "configs"

_ROLLOUT_STEPS = 10
_NEIGHBOR_ROLLOUT_STEPS = 4
_NUM_NEIGHBORS = 4
_BATCH_SIZE = 16

# The settings of the neighbor table of `tests/test_neighbor_draws.py`.
_SETTINGS = SelectionSettings(
    "annulus", outer_fraction=0.05, max_neighbors=64, theiler_window=10
)


@pytest.fixture(scope="module")
def view() -> DatasetView:
    """The training view of 4 Lorenz63 trajectories of 200 points at 5% noise."""
    return training_view(lorenz63_dataset(4, 2.0, seed=0), noise_level=0.05)


@pytest.fixture(scope="module")
def table(view: DatasetView) -> NeighborTable:
    """The neighbor table of the training set."""
    return build_neighbor_table(view.noisy, _SETTINGS, key=jax.random.key(0))


def plain_data(view: DatasetView) -> SegmentData:
    """The training set without a neighbor table."""
    return SegmentData.build(view.t, view.noisy, _ROLLOUT_STEPS)


def neighbor_data(
    view: DatasetView, table: NeighborTable, offset: float = 0.0
) -> SegmentData:
    """The training set, shifted by `offset`, with the neighbor table `table`."""
    return SegmentData.build(
        view.t,
        view.noisy + offset,
        _ROLLOUT_STEPS,
        neighbor_table=table,
        num_neighbors=_NUM_NEIGHBORS,
        neighbor_rollout_steps=_NEIGHBOR_ROLLOUT_STEPS,
    )


def assert_batches_equal(first: list[Batch], second: list[Batch]) -> None:
    """Two lists of batches are equal, field by field."""
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert eqx.tree_equal(a, b)


def test_training_batches_resume_at_a_step(view: DatasetView, table: NeighborTable):
    """The batches from `start_step=3` are those that a fresh iterator gives from its
    third on."""
    data = neighbor_data(view, table)
    key = jax.random.key(1)
    fresh = list(itertools.islice(training_batches(data, key, _BATCH_SIZE), 3, 6))
    resumed = list(
        itertools.islice(training_batches(data, key, _BATCH_SIZE, start_step=3), 3)
    )
    assert_batches_equal(fresh, resumed)


def test_a_key_fixes_the_training_batches(view: DatasetView, table: NeighborTable):
    """One key gives the same batches twice, and two keys give different centers."""
    data = neighbor_data(view, table)

    def first_three(key: PRNGKeyArray) -> list[Batch]:
        """The first three training batches from `key`."""
        return list(itertools.islice(training_batches(data, key, _BATCH_SIZE), 3))

    assert_batches_equal(first_three(jax.random.key(1)), first_three(jax.random.key(1)))
    first = draw_batch(data, jax.random.key(1), _BATCH_SIZE)
    other = draw_batch(data, jax.random.key(2), _BATCH_SIZE)
    assert not np.array_equal(first.centers, other.centers)


@pytest.mark.parametrize("with_table", [False, True])
def test_validation_batches_cover_the_strided_segments_once(
    view: DatasetView, table: NeighborTable, with_table: bool
):
    """The validation batches hold, in order, the segments that start at `0, S, 2S,
    ...` of every trajectory while a full segment fits, written out here by NumPy
    slicing; the last batch is smaller; a second call returns the same list. Without a
    table every center is valid and no batch has neighbors."""
    data = neighbor_data(view, table) if with_table else plain_data(view)
    batch_size = 7
    batches = validation_batches(data, jax.random.key(3), batch_size)
    u = np.asarray(view.noisy)
    t = np.asarray(view.t)
    num_times = t.shape[0]
    expected_centers = np.stack(
        [
            u[trajectory, start : start + _ROLLOUT_STEPS + 1]
            for trajectory in range(u.shape[0])
            for start in range(0, num_times, _ROLLOUT_STEPS)
            if start + _ROLLOUT_STEPS <= num_times - 1
        ]
    )
    expected_ts = np.stack(
        [
            t[start : start + _ROLLOUT_STEPS + 1]
            for _ in range(u.shape[0])
            for start in range(0, num_times, _ROLLOUT_STEPS)
            if start + _ROLLOUT_STEPS <= num_times - 1
        ]
    )
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(batch.centers) for batch in batches]),
        expected_centers,
    )
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(batch.ts) for batch in batches]), expected_ts
    )
    sizes = [batch.centers.shape[0] for batch in batches]
    assert sizes[:-1] == [batch_size] * (len(sizes) - 1)
    assert 0 < sizes[-1] < batch_size
    assert_batches_equal(batches, validation_batches(data, jax.random.key(3), 7))
    if not with_table:
        assert all(batch.neighbors is None for batch in batches)
        assert all(bool(batch.valid.all()) for batch in batches)


def test_the_draw_compiles_once_for_data_of_the_same_shapes(
    view: DatasetView, table: NeighborTable
):
    """A second `SegmentData` with other values and the same shapes runs the program
    of the first: the arrays are leaves, and the static counts are equal."""
    counted = eqx.debug.assert_max_traces(draw_batch, max_traces=1)
    draw = eqx.filter_jit(counted)
    first = draw(neighbor_data(view, table), jax.random.key(0), _BATCH_SIZE)
    second = draw(neighbor_data(view, table, 1.0), jax.random.key(0), _BATCH_SIZE)
    assert eqx.debug.get_num_traces(counted) == 1
    np.testing.assert_array_equal(second.centers, first.centers + 1.0)


def trajectory_loss() -> Loss:
    """A loss of one plain `TrajectoryTerm`."""
    # The casts of this file are type-level only: ty reads an equinox constructor as
    # returning `Module`.
    return cast(
        Loss, Loss({"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None)
    )


def neighborhood_loss() -> Loss:
    """A loss of a trajectory term and a neighborhood term over the exact neighbor
    solve, over `_NEIGHBOR_ROLLOUT_STEPS`."""
    return cast(
        Loss,
        Loss(
            {
                "trajectory": TrajectoryTerm(),
                "neighborhood": NeighborhoodTerm(PairedDisplacementDiscrepancy()),
            },
            {"trajectory": 1.0, "neighborhood": 1.0},
            "exact",
            _NEIGHBOR_ROLLOUT_STEPS,
        ),
    )


@pytest.mark.parametrize("with_neighbors", [False, True])
def test_three_trainer_steps_on_training_batches_are_finite(
    view: DatasetView, table: NeighborTable, with_neighbors: bool
):
    """The `Trainer` runs three steps on `training_batches` of data that pass
    `Loss.check`, for a loss with a trajectory term and for one with a neighborhood
    term, and every logged loss is finite."""
    if with_neighbors:
        loss, data = neighborhood_loss(), neighbor_data(view, table)
    else:
        loss, data = trajectory_loss(), plain_data(view)
    model = linear_ode(jnp.zeros((3, 3)), SOLVER["bounded"])
    loss.check(model, data)
    logger = ListLogger()
    trainer = Trainer(optax.adabelief(2e-3), loss)
    trainer.train(
        model,
        training_batches(data, jax.random.key(4), _BATCH_SIZE),
        num_steps=3,
        logger=logger,
    )
    losses = [metrics["loss"] for _, metrics in logger.records]
    assert len(losses) == 3
    assert bool(np.all(np.isfinite(losses)))


def test_efficient_batch_matches_vanilla():
    """The efficient method solves as many trajectories per step as vanilla: its
    centers times one more than its neighbors, as the method files are written."""
    efficient = OmegaConf.load(_CONFIGS / "method" / "efficient_neighborhood.yaml")
    vanilla = OmegaConf.load(_CONFIGS / "method" / "vanilla.yaml")
    centers = efficient.loader_partial.batch_strategy.batch_size
    neighbors = efficient.loader_partial.num_neighbors
    assert centers * (neighbors + 1) == vanilla.loader_partial.batch_strategy.batch_size
