"""The neighbor table cache and its key, saving and loading a table, the validation
table and the loader's neighbor draws."""

from collections.abc import Callable
from copy import replace
from pathlib import Path
from typing import Any, cast

import equinox as eqx
import jax
import numpy as np
import pytest
from helpers import lorenz63_dataset, TOL
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.identity import DatasetView
from neighborwatch.data.loaders import (
    AbstractBatching,
    Batch,
    BatchState,
    FullBatching,
    RandomSampleBatching,
    SegmentLoader,
)
from neighborwatch.neighborhood import selection
from neighborwatch.neighborhood.selection import (
    build_neighbor_table,
    load_or_build_table,
    SelectionSettings,
    validation_table,
)
from neighborwatch.neighborhood.table import NeighborTable
from neighborwatch.transforms import Standardization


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
def clean() -> TimeSeriesDataset:
    """The clean training set, 4 trajectories of 250 points."""
    return lorenz63_dataset(4, 2.49, seed=0)


@pytest.fixture(scope="module")
def view(clean: TimeSeriesDataset) -> DatasetView:
    """The view of the training set, standardized by its own statistics; its noisy
    states are the training set of the tests."""
    return DatasetView(
        dataset=clean,
        standardization=Standardization.compute(clean.u),
        num_trajectories=None,
        noise_level=_NOISE_LEVEL,
        noise_seed=0,
    )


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


def assert_tables_equal(first: NeighborTable, second: NeighborTable):
    """Every array of the two tables agrees in dtype and value."""
    for name in (
        "indices",
        "counts",
        "inner_radius",
        "outer_radius",
        "noise_second_order",
        "noise_third_order",
    ):
        a, b = np.asarray(getattr(first, name)), np.asarray(getattr(second, name))
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)


def changed_views(view: DatasetView) -> dict[str, DatasetView]:
    """`view` with one field changed, for each field."""
    standardization = view.standardization
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    shifted = cast(
        Standardization,
        Standardization(
            standardization.mean + 1.0, standardization.scale, standardization.source
        ),
    )
    return {
        "dataset": replace(
            view, dataset=replace(view.dataset, u=view.dataset.u[::-1].copy())
        ),
        "num_trajectories": replace(view, num_trajectories=3),
        "noise_level": replace(
            view, noise_level=float(np.nextafter(_NOISE_LEVEL, 1.0))
        ),
        "noise_seed": replace(view, noise_seed=1),
        "standardization": replace(view, standardization=shifted),
    }


def changed_settings() -> dict[str, SelectionSettings]:
    """`_SETTINGS` with one field changed, for each field."""
    changed = {
        "strategy": replace(_SETTINGS, strategy="nearest"),
        "inner_multiplier": replace(_SETTINGS, inner_multiplier=8.5),
        "outer_fraction": replace(_SETTINGS, outer_fraction=0.06),
        "max_neighbors": replace(_SETTINGS, max_neighbors=63),
        "theiler_window": replace(_SETTINGS, theiler_window=11),
        "radius_bins": replace(_SETTINGS, radius_bins=512),
    }
    # One metric is implemented, so the constructor rejects any other; the key must
    # still read the field, so the value is set past the check.
    other_metric = replace(_SETTINGS)
    object.__setattr__(other_metric, "metric", "patch")
    changed["metric"] = other_metric
    return changed


def test_every_field_changes_the_key(view: DatasetView, monkeypatch: Any):
    """A change of any one field of the view or of the settings, or of the selector
    version, gives another key."""
    key = jax.random.key(0)
    reference = _SETTINGS.cache_key(view, key=key)
    views = changed_views(view)
    settings = changed_settings()
    assert set(settings) == {field for field in _SETTINGS.__dataclass_fields__}
    for name, changed in views.items():
        assert _SETTINGS.cache_key(changed, key=key) != reference, name
    for name, changed in settings.items():
        assert changed.cache_key(view, key=key) != reference, name
    monkeypatch.setattr(selection, "SELECTOR_VERSION", selection.SELECTOR_VERSION + 1)
    assert _SETTINGS.cache_key(view, key=key) != reference


def test_the_prng_key_enters_the_key_under_annulus_only(view: DatasetView):
    """Under `"annulus"`, whose stored subset depends on the PRNG key, two PRNG keys
    give two cache keys; under `"nearest"`, which does not draw, they give one."""
    first, second = jax.random.key(0), jax.random.key(1)
    annulus = _SETTINGS.cache_key(view, key=first)
    assert annulus != _SETTINGS.cache_key(view, key=second)
    assert annulus == _SETTINGS.cache_key(view, key=jax.random.key(0))
    nearest = replace(_SETTINGS, strategy="nearest")
    assert nearest.cache_key(view, key=first) == nearest.cache_key(view, key=second)


def test_a_table_survives_save_and_load(table: NeighborTable, tmp_path: Path):
    """A saved table loads with equal arrays and scalars of equal dtypes."""
    path = tmp_path / "entry" / "table.npz"
    table.save(path, u_hash="0123")
    assert_tables_equal(table, NeighborTable.load(path, u_hash="0123"))


def test_loading_with_another_hash_raises(table: NeighborTable, tmp_path: Path):
    """`load` with a hash other than the stored one raises (rule R11)."""
    path = tmp_path / "table.npz"
    table.save(path, u_hash="0123")
    with pytest.raises(ValueError, match="hash"):
        NeighborTable.load(path, u_hash="0124")


def counting(calls: list[int]) -> Callable[..., NeighborTable]:
    """`build_neighbor_table`, appending to `calls` at every call."""

    def build(
        u: Float[np.ndarray, "trajectories time dim"],
        settings: SelectionSettings,
        *,
        key: PRNGKeyArray,
    ) -> NeighborTable:
        calls.append(1)
        return build_neighbor_table(u, settings, key=key)

    return build


def test_second_call_reads_the_cache(view: DatasetView, tmp_path: Path):
    """The second call with the same inputs, the PRNG key included, returns an equal
    table without a build."""
    calls: list[int] = []
    built = load_or_build_table(
        view.noisy,
        view,
        _SETTINGS,
        tmp_path,
        key=jax.random.key(0),
        build=counting(calls),
    )
    read = load_or_build_table(
        view.noisy,
        view,
        _SETTINGS,
        tmp_path,
        key=jax.random.key(0),
        build=counting(calls),
    )
    assert len(calls) == 1
    entry = _SETTINGS.cache_key(view, key=jax.random.key(0))
    assert (tmp_path / entry / "table.npz").exists()
    assert_tables_equal(built, read)


def test_a_cache_of_other_data_raises(view: DatasetView, tmp_path: Path):
    """A cache entry whose stored hash differs from the hash of the array raises
    instead of being rebuilt."""
    load_or_build_table(view.noisy, view, _SETTINGS, tmp_path, key=jax.random.key(0))
    other = view.noisy.copy()
    other[0, 0, 0] = np.nextafter(other[0, 0, 0], np.inf)
    with pytest.raises(ValueError, match="hash"):
        load_or_build_table(other, view, _SETTINGS, tmp_path, key=jax.random.key(0))


def test_validation_table_carries_the_training_radii(
    view: DatasetView, table: NeighborTable
):
    """The table of another split has the radii and the noise estimates of the
    training table, and one row per point of the split."""
    validation = replace(view, dataset=lorenz63_dataset(4, 2.49, seed=1)).noisy
    result = validation_table(validation, table, _SETTINGS, key=jax.random.key(0))
    for name in (
        "inner_radius",
        "outer_radius",
        "noise_second_order",
        "noise_third_order",
    ):
        assert float(getattr(result, name)) == float(getattr(table, name)), name
    assert result.indices.shape == (validation.shape[0] * validation.shape[1], 64)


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


def test_drawn_neighbors_are_distinct_stored_neighbors(
    view: DatasetView, table: NeighborTable, full_batch: Batch
):
    """A center is valid exactly when it has `_NUM_NEIGHBORS` eligible neighbors; the
    drawn neighbors of a valid center are distinct stored neighbors of it, and those
    of an invalid one are the center itself."""
    assert full_batch.neighbors is not None
    time_length = view.t.shape[1]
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
    np.testing.assert_array_equal(
        neighbors[~valid],
        np.broadcast_to(centers[~valid, None], neighbors[~valid].shape),
    )


def test_no_neighbor_starts_near_the_end(
    view: DatasetView, table: NeighborTable, full_batch: Batch
):
    """Every drawn neighbor of a valid center is a stored neighbor with a full neighbor
    rollout after it. A neighbor is identified by the first state of its segment, so
    the check of the row also catches a segment that was shifted back to fit."""
    assert full_batch.neighbors is not None
    time_length = view.t.shape[1]
    valid = np.asarray(full_batch.valid)
    centers = point_indices(np.asarray(full_batch.centers[valid, 0]), view.noisy)
    neighbors = point_indices(np.asarray(full_batch.neighbors[valid, 0]), view.noisy)
    rows = np.asarray(table.indices)[centers]
    assert all(
        set(drawn) <= set(row) for drawn, row in zip(neighbors, rows, strict=True)
    )
    assert np.all(neighbors % time_length <= time_length - _NEIGHBOR_ROLLOUT_LENGTH)
    assert full_batch.neighbors.shape[1] == _NEIGHBOR_ROLLOUT_LENGTH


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
    time_length = view.t.shape[1]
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
