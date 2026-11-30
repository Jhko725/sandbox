"""The cache of neighbor tables, and the table of a split that is not cached.

A training table is stored once per dataset view and selection settings, in
`cache_dir/<key>/table.npz`, where `<key>` is `cache_key` of the two. The file also
holds a hash of the array the table was built from, so that a reader detects a cache
that does not belong to its data and raises (rule R11). The validation table is built
for every run from the training table's radii and is not cached.
"""

import hashlib
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, PRNGKeyArray

from ..data.identity import DatasetView
from . import selection
from .noise import NoiseLevel
from .selection import build_neighbor_table, search_neighbors, SelectionSettings
from .table import NeighborTable


_TABLE_FILE = "table.npz"

# The arrays of a `NeighborTable`, which the file stores under their field names.
_TABLE_FIELDS = (
    "indices",
    "counts",
    "inner_radius",
    "outer_radius",
    "noise_second_order",
    "noise_third_order",
)

Builder = Callable[..., NeighborTable]
"""A function with the signature of `build_neighbor_table`."""


def cache_key(view: DatasetView, settings: SelectionSettings) -> str:
    """The name of the cache entry of the table built from `view` and `settings`.

    The key is a digest of the view's digest, every field of `settings` and
    `selection.SELECTOR_VERSION`. A float field enters as its exact hexadecimal form,
    so that `8` and `8.0` from a configuration file give the same key.

    **Arguments:**

    - `view`: the view of the training set.
    - `settings`: the selection settings.

    **Returns:**

    A 16-character hexadecimal digest.
    """
    digest = hashlib.sha256()
    parts = [view.digest(), f"selector_version={selection.SELECTOR_VERSION}"]
    for field in fields(settings):
        value = getattr(settings, field.name)
        encoded = float(value).hex() if field.type is float else str(value)
        parts.append(f"{field.name}={encoded}")
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _hash_array(u: Float[np.ndarray, "trajectories time dim"]) -> str:
    """The SHA-256 hex digest of the dtype, the shape and the C-order bytes of `u`."""
    digest = hashlib.sha256()
    digest.update(f"{u.dtype.str}{u.shape}".encode())
    digest.update(np.ascontiguousarray(u).tobytes())
    return digest.hexdigest()


def _read_table(path: Path, u_hash: str) -> NeighborTable:
    """The table stored at `path`, after checking that it was built from the array of
    hash `u_hash`."""
    with np.load(path) as stored:
        stored_hash = str(stored["u_hash"])
        if stored_hash != u_hash:
            raise ValueError(
                f"The neighbor table at {path} was built from an array of hash "
                f"{stored_hash}, but the array passed in has hash {u_hash}."
            )
        arrays = {name: jnp.asarray(stored[name]) for name in _TABLE_FIELDS}
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(NeighborTable, NeighborTable(**arrays))


def _write_table(path: Path, table: NeighborTable, u_hash: str):
    """Store the arrays of `table` and `u_hash` at `path`, through a temporary file so
    that an interrupted write leaves no table behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez(
        temporary,
        u_hash=np.asarray(u_hash),
        indices=np.asarray(table.indices),
        counts=np.asarray(table.counts),
        inner_radius=np.asarray(table.inner_radius),
        outer_radius=np.asarray(table.outer_radius),
        noise_second_order=np.asarray(table.noise_second_order),
        noise_third_order=np.asarray(table.noise_third_order),
    )
    temporary.replace(path)


def load_or_build_table(
    u: Float[np.ndarray, "trajectories time dim"],
    view: DatasetView,
    settings: SelectionSettings,
    cache_dir: str | Path,
    *,
    key: PRNGKeyArray,
    build: Builder = build_neighbor_table,
) -> NeighborTable:
    """The neighbor table of a training set, read from the cache or built and stored.

    The entry is `cache_dir/<cache_key(view, settings)>/table.npz`. When it exists, it
    is read, and its stored hash of the array it was built from must equal the hash
    of `u`. When it does not exist, the table is built by `build` and written there
    with the hash of `u`.

    **Arguments:**

    - `u`: the noisy, standardized training set of `view`.
    - `view`: the view of the training set.
    - `settings`: the selection settings.
    - `cache_dir`: the directory of the cache entries.
    - `key`: the key of the build; a table read from the cache does not use it.
    - `build`: the function that builds a table, `build_neighbor_table`; a test passes
        a wrapper to count the builds.

    **Returns:**

    The neighbor table of `u`.

    **Raises:**

    `ValueError` when the stored hash differs from the hash of `u` (rule R11): the
    cache entry was built from other data, and it is not rebuilt silently.
    """
    path = Path(cache_dir) / cache_key(view, settings) / _TABLE_FILE
    u_hash = _hash_array(u)
    if path.exists():
        return _read_table(path, u_hash)
    table = build(u, settings, key=key)
    _write_table(path, table, u_hash)
    return table


def validation_table(
    u_validation: Float[np.ndarray, "trajectories time dim"],
    training_table: NeighborTable,
    settings: SelectionSettings,
    *,
    key: PRNGKeyArray,
) -> NeighborTable:
    """The neighbor table of another split, with the radii of the training table.

    The neighbors of a center of `u_validation` are points of `u_validation`, selected
    by `search_neighbors` at the inner and outer radius of `training_table`, which also
    records its noise estimates.

    **Arguments:**

    - `u_validation`: the noisy split in the coordinates of the training set.
    - `training_table`: the table of the training set.
    - `settings`: the selection settings of the training table.
    - `key`: the key of the random subset of `"annulus"`.

    **Returns:**

    The neighbor table of `u_validation`.
    """
    noise = NoiseLevel(
        second_order=float(training_table.noise_second_order),
        third_order=float(training_table.noise_third_order),
    )
    return search_neighbors(
        u_validation,
        settings,
        inner_radius=float(training_table.inner_radius),
        outer_radius=float(training_table.outer_radius),
        noise=noise,
        key=key,
    )
