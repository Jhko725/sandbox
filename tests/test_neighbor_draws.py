"""The loader's neighbor draws: fixed by a key, distinct stored neighbors with a full
neighbor rollout, and uniform over the eligible neighbors of a center."""

from typing import cast

import equinox as eqx
import jax
import numpy as np
import pytest
from helpers import lorenz63_dataset, TOL, training_view
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from neighborwatch.data.loaders import (
    AbstractBatching,
    Batch,
    BatchState,
    FullBatching,
    RandomSampleBatching,
    SegmentLoader,
)
from neighborwatch.data.view import DatasetView
from neighborwatch.neighborhood.selection import build_neighbor_table, SelectionSettings
from neighborwatch.neighborhood.table import NeighborTable


_NOISE_LEVEL = 0.05
_SEGMENT_LENGTH = 11
_NEIGHBOR_ROLLOUT_LENGTH = 11
_NUM_NEIGHBORS = 16

# A table of at most 64 neighbors per center on 1,000 points, whose counts range from 0
# to 64 at these settings, so that some centers have fewer eligible neighbors than
# _NUM_NEIGHBORS and others more.
_SETTINGS = SelectionSettings(
    "annulus", outer_fraction=0.05, max_neighbors=64, theiler_window=10
)

# The number of draws for one center in the frequency test, as batches of copies of
# the center.
_DRAWS_PER_BATCH = 2000
_NUM_BATCHES = 10


@pytest.fixture(scope="module")
def view() -> DatasetView:
    """The training view of 4 clean Lorenz63 trajectories of 250 points; its noisy
    states are the training set of the tests."""
    return training_view(lorenz63_dataset(4, 2.49, seed=0), noise_level=_NOISE_LEVEL)


@pytest.fixture(scope="module")
def table(view: DatasetView) -> NeighborTable:
    """The neighbor table of the training set."""
    return build_neighbor_table(view.noisy, _SETTINGS, key=jax.random.key(0))


def neighbor_loader(
    view: DatasetView, table: NeighborTable, batching: AbstractBatching
) -> SegmentLoader:
    """A loader of the training set that draws `_NUM_NEIGHBORS` neighbors."""
    # The casts of this file are type-level only: ty reads equinox's metaclass as
    # returning `Module`.
    return cast(
        SegmentLoader,
        SegmentLoader(
            view.t,
            view.noisy,
            _SEGMENT_LENGTH,
            batching,
            neighbor_table=table,
            num_neighbors=_NUM_NEIGHBORS,
            neighbor_rollout_length=_NEIGHBOR_ROLLOUT_LENGTH,
        ),
    )


def first_batch(loader: SegmentLoader, key: PRNGKeyArray) -> Batch:
    """The first batch of `loader` from the key `key`."""
    batch, _ = loader.load_batch(loader.init(key))
    return batch


def point_indices(
    states: Float[np.ndarray, "*shape dim"],
    u: Float[np.ndarray, "trajectories time dim"],
) -> Int[np.ndarray, " *shape"]:
    """The index into the flattened `u` of each state, found by its first coordinate
    and confirmed on every coordinate. The noisy states are distinct."""
    points = u.reshape(-1, u.shape[-1])
    order = np.argsort(points[:, 0])
    found = order[np.searchsorted(points[order, 0], states[..., 0])]
    np.testing.assert_array_equal(points[found], states)
    return found


def eligible_counts(
    table: NeighborTable, time_length: int
) -> Int[np.ndarray, " centers"]:
    """The number of stored neighbors of each center that start at least
    `_NEIGHBOR_ROLLOUT_LENGTH` points before the end of their trajectory."""
    indices = np.asarray(table.indices)
    counts = np.asarray(table.counts)
    in_use = np.arange(indices.shape[1]) < counts[:, None]
    starts_early = indices % time_length <= time_length - _NEIGHBOR_ROLLOUT_LENGTH
    return np.sum(in_use & starts_early, axis=1)


def test_a_key_fixes_the_draws(view: DatasetView, table: NeighborTable):
    """Two loaders with the same key give the same batches; another key gives other
    neighbors for the same centers."""
    loaders = [
        neighbor_loader(
            view,
            table,
            cast(AbstractBatching, RandomSampleBatching(32, random_seed=0)),
        )
        for _ in range(2)
    ]
    first = first_batch(loaders[0], jax.random.key(1))
    again = first_batch(loaders[1], jax.random.key(1))
    other = first_batch(loaders[0], jax.random.key(2))
    for name in ("ts", "centers", "neighbors", "valid"):
        np.testing.assert_array_equal(getattr(first, name), getattr(again, name))
    np.testing.assert_array_equal(first.centers, other.centers)
    assert first.neighbors is not None and other.neighbors is not None
    assert not np.array_equal(first.neighbors, other.neighbors)


@pytest.fixture(scope="module")
def full_batch(view: DatasetView, table: NeighborTable) -> Batch:
    """One batch of every segment of the training set."""
    return first_batch(
        neighbor_loader(view, table, cast(AbstractBatching, FullBatching())),
        jax.random.key(0),
    )


def test_drawn_neighbors_are_distinct_stored_neighbors_with_a_full_rollout(
    view: DatasetView, table: NeighborTable, full_batch: Batch
):
    """A center is valid exactly when it has `_NUM_NEIGHBORS` eligible neighbors. The
    drawn neighbors of a valid center are distinct stored neighbors of it, each with a
    full neighbor rollout after it, and those of an invalid center are the center
    itself. A neighbor is identified by the first state of its segment, so the check
    against the row also catches a segment that was shifted back to fit."""
    assert full_batch.neighbors is not None
    assert full_batch.neighbors.shape[1] == _NEIGHBOR_ROLLOUT_LENGTH
    time_length = view.t.shape[0]
    centers = point_indices(np.asarray(full_batch.centers[:, 0]), view.noisy)
    neighbors = point_indices(np.asarray(full_batch.neighbors[:, 0]), view.noisy)
    expected_valid = eligible_counts(table, time_length)[centers] >= _NUM_NEIGHBORS
    valid: Bool[np.ndarray, " batch"] = np.asarray(full_batch.valid)
    np.testing.assert_array_equal(valid, expected_valid)
    assert valid.any() and not valid.all()
    indices = np.asarray(table.indices)
    counts = np.asarray(table.counts)
    for center, drawn in zip(centers[valid], neighbors[valid], strict=True):
        assert len(set(drawn)) == _NUM_NEIGHBORS
        assert set(drawn) <= set(indices[center, : counts[center]])
    last_start = time_length - _NEIGHBOR_ROLLOUT_LENGTH
    assert np.all(neighbors[valid] % time_length <= last_start)
    np.testing.assert_array_equal(
        neighbors[~valid],
        np.broadcast_to(centers[~valid, None], neighbors[~valid].shape),
    )


class RepeatedSegment(AbstractBatching):
    """Every batch is `size` copies of one segment index."""

    segment: int
    size: int

    @property
    def batch_size(self) -> int:
        """The number of copies."""
        return self.size

    def init(self, num_total_data: int) -> BatchState:
        """No state."""
        return None

    def generate_batch(
        self, batch_state: BatchState
    ) -> tuple[Int[Array, " batch"], BatchState]:
        """`size` copies of the segment index."""
        return jax.numpy.full(self.size, self.segment), None


def test_draws_are_uniform_over_eligible_neighbors(
    view: DatasetView, table: NeighborTable
):
    """Over `N` draws for one center with `E` eligible neighbors, each eligible
    neighbor is drawn and its count is Binomial(N, p) with `p = K / E`, since a draw is
    a uniform subset of `K` of the `E`. Each count lies within TOL["sampling_sigmas"]
    standard deviations `sqrt(N p (1 - p))` of `N p`, a false alarm of about 6e-7 per
    neighbor, and no ineligible neighbor is drawn."""
    time_length = view.t.shape[0]
    segments_per_trajectory = time_length - _SEGMENT_LENGTH + 1
    eligible = eligible_counts(table, time_length)
    # The first center of the first trajectory with between 2 K and 64 eligible
    # neighbors, so that p lies below one half.
    center = int(np.argmax(eligible[:segments_per_trajectory] >= 2 * _NUM_NEIGHBORS))
    num_eligible = int(eligible[center])
    assert num_eligible >= 2 * _NUM_NEIGHBORS
    loader = neighbor_loader(
        view,
        table,
        cast(AbstractBatching, RepeatedSegment(segment=center, size=_DRAWS_PER_BATCH)),
    )
    load_batch = eqx.filter_jit(loader.load_batch)
    state = loader.init(jax.random.key(0))
    drawn = []
    for _ in range(_NUM_BATCHES):
        batch, state = load_batch(state)
        assert batch.neighbors is not None
        drawn.append(point_indices(np.asarray(batch.neighbors[:, 0]), view.noisy))
    values, counts = np.unique(np.concatenate(drawn), return_counts=True)
    stored = np.asarray(table.indices)[center, : int(table.counts[center])]
    expected = stored[stored % time_length <= time_length - _NEIGHBOR_ROLLOUT_LENGTH]
    np.testing.assert_array_equal(values, np.sort(expected))
    num_draws = _DRAWS_PER_BATCH * _NUM_BATCHES
    p = _NUM_NEIGHBORS / num_eligible
    bound = TOL["sampling_sigmas"] * np.sqrt(num_draws * p * (1 - p))
    assert np.all(np.abs(counts - num_draws * p) <= bound)
