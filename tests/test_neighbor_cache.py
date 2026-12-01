"""The neighbor table cache and its key, saving and loading a table, and the
validation table."""

from copy import replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest
from helpers import lorenz63_dataset, training_view
from jaxtyping import Float, PRNGKeyArray
from neighborwatch.data.view import DatasetView
from neighborwatch.neighborhood import selection
from neighborwatch.neighborhood.selection import (
    build_neighbor_table,
    load_or_build_table,
    SelectionSettings,
    validation_table,
)
from neighborwatch.neighborhood.table import NeighborTable


_NOISE_LEVEL = 0.05

_SETTINGS = SelectionSettings(
    "annulus", outer_fraction=0.05, max_neighbors=64, theiler_window=10
)


@pytest.fixture(scope="module")
def view() -> DatasetView:
    """The training view of 4 clean Lorenz63 trajectories of 250 points; its noisy
    states are the training set of the tests."""
    return training_view(lorenz63_dataset(4, 2.49, seed=0), noise_level=_NOISE_LEVEL)


@pytest.fixture(scope="module")
def table(view: DatasetView) -> NeighborTable:
    """The neighbor table of the training set."""
    return build_neighbor_table(view.noisy, _SETTINGS, key=jax.random.key(0))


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
    """A change of the view's digest, of any one field of the settings, or of the
    selector version gives another key. `tests/test_dataset_identity.py` checks that
    every field of a view enters its digest."""
    key = jax.random.key(0)
    reference = _SETTINGS.cache_key(view, key=key)
    assert _SETTINGS.cache_key(replace(view, noise_seed=1), key=key) != reference
    settings = changed_settings()
    assert set(settings) == {field for field in _SETTINGS.__dataclass_fields__}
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
    """A saved table loads with equal arrays of equal dtypes."""
    path = tmp_path / "entry" / "table.npz"
    table.save(path, u_hash="0123")
    assert eqx.tree_equal(table, NeighborTable.load(path, u_hash="0123"))


def test_loading_with_another_hash_raises(table: NeighborTable, tmp_path: Path):
    """`load` with a hash other than the stored one raises (rule R11)."""
    path = tmp_path / "table.npz"
    table.save(path, u_hash="0123")
    with pytest.raises(ValueError, match="hash"):
        NeighborTable.load(path, u_hash="0124")


def test_second_call_reads_the_cache(
    view: DatasetView, tmp_path: Path, monkeypatch: Any
):
    """The second call with the same inputs, the PRNG key included, returns an equal
    table without a build."""
    calls: list[int] = []

    def counting_build(
        u: Float[np.ndarray, "trajectories time dim"],
        settings: SelectionSettings,
        *,
        key: PRNGKeyArray,
    ) -> NeighborTable:
        """`build_neighbor_table`, appending to `calls` at every call."""
        calls.append(1)
        return build_neighbor_table(u, settings, key=key)

    monkeypatch.setattr(selection, "build_neighbor_table", counting_build)
    built = load_or_build_table(
        view.noisy, view, _SETTINGS, tmp_path, key=jax.random.key(0)
    )
    read = load_or_build_table(
        view.noisy, view, _SETTINGS, tmp_path, key=jax.random.key(0)
    )
    assert len(calls) == 1
    entry = _SETTINGS.cache_key(view, key=jax.random.key(0))
    assert (tmp_path / entry / "table.npz").exists()
    assert eqx.tree_equal(built, read)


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
    """The table of another split has the radii of the training table, and one row
    per point of the split."""
    validation = replace(view, dataset=lorenz63_dataset(4, 2.49, seed=1)).noisy
    result = validation_table(validation, table, _SETTINGS, key=jax.random.key(0))
    assert float(result.inner_radius) == float(table.inner_radius)
    assert float(result.outer_radius) == float(table.outer_radius)
    assert result.indices.shape == (validation.shape[0] * validation.shape[1], 64)
