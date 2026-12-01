"""Neighbor selection: from a training set and selection settings to a neighbor table.

`build_neighbor_table` estimates the noise level, sets the inner radius to a multiple
of it, finds the outer radius at which the annulus holds a set fraction of the points
on average, and stores the neighbors of every center. `search_neighbors` is the last
step alone, for a split that takes its radii from another table.

Distances are computed by brute force in JAX, from each center to every point of the
training set. The centers are processed `chunk_size` at a time, so memory grows with
the chunk size times the number of points and never with the square of the number of
points. The chunk size is batching only: the table does not depend on it.

`load_or_build_table` stores a training table once per dataset view, selection settings
and, under `"annulus"`, PRNG key, in `cache_dir/<key>/table.npz`, where `<key>` is
`SelectionSettings.cache_key`. The file also holds a hash of the array the table was
built from, so that a reader detects a cache entry that does not belong to its data and
raises (rule R11). `validation_table` builds the table of another split from the
training table's radii, for every run, and does not cache it.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from ..data.identity import DatasetView
from ..utils.hashing import hash_arrays
from .noise import estimate_noise_level, NoiseLevel
from .table import NeighborTable


SELECTOR_VERSION = 2
"""The version of the selection algorithm, which a cache key of a neighbor table reads.
It changes whenever a table built from the same data and settings would change."""

_STRATEGIES = ("annulus", "nearest")
_METRICS = ("full_state",)

_TABLE_FILE = "table.npz"


@dataclass(frozen=True)
class SelectionSettings:
    """How the neighbors of every center are selected.

    **Fields:**

    - `strategy`: `"annulus"` stores a uniform random subset of the points in the
        annulus; `"nearest"` stores the nearest points in the annulus.
    - `inner_multiplier`: the inner radius in units of the second-order noise
        estimate.
    - `outer_fraction`: the fraction of the points of the training set that the
        annulus holds on average over the centers, which fixes the outer radius.
    - `max_neighbors`: the number of slots of a row of the neighbor table.
    - `theiler_window`: the Theiler window in time steps. A point of the center's own
        trajectory at most this many steps away is not a neighbor.
    - `metric`: the distance between points; `"full_state"` is the Euclidean distance
        between full states, and the only one implemented.
    - `radius_bins`: the bins of each of the two histogram passes of
        `find_outer_radius`, at least 2. The two passes resolve the outer
        radius to the span of the first pass divided by `radius_bins**2`, so the bin
        count changes the outer radius and the table.
    """

    strategy: str
    inner_multiplier: float = 8.0
    outer_fraction: float = 0.05
    max_neighbors: int = 256
    theiler_window: int = 50
    metric: str = "full_state"
    radius_bins: int = 1024

    def __post_init__(self):
        if self.strategy not in _STRATEGIES:
            raise ValueError(
                f"Unknown strategy {self.strategy!r}; expected one of {_STRATEGIES}."
            )
        if self.metric not in _METRICS:
            raise ValueError(
                f"Unknown metric {self.metric!r}; expected one of {_METRICS}."
            )
        if not 0.0 < self.outer_fraction < 1.0:
            raise ValueError(
                f"outer_fraction must lie in (0, 1), got {self.outer_fraction}."
            )
        if self.max_neighbors < 1 or self.theiler_window < 0:
            raise ValueError(
                "max_neighbors must be positive and theiler_window non-negative, got "
                f"{self.max_neighbors} and {self.theiler_window}."
            )
        if self.radius_bins < 2:
            raise ValueError(f"radius_bins must be at least 2, got {self.radius_bins}.")

    def cache_key(self, view: DatasetView, *, key: PRNGKeyArray) -> str:
        """The name of the cache entry of the table built from `view` with these
        settings and the key `key`.

        The key is a digest of the view's digest, `SELECTOR_VERSION` and every field of
        the settings. A float field enters as its exact hexadecimal form, so that `8`
        and `8.0` from a configuration file give the same key. Under `"annulus"` the
        digest also reads the data of `key`, by its dtype, shape and bytes, since the
        stored random subset depends on it; under `"nearest"` the table does not
        depend on `key`, and the key does not read it.

        **Arguments:**

        - `view`: the view of the training set.
        - `key`: the key of the build.

        **Returns:**

        A 16-character hexadecimal digest.
        """
        digest = hashlib.sha256()
        parts = [view.digest(), f"selector_version={SELECTOR_VERSION}"]
        for field in fields(self):
            value = getattr(self, field.name)
            encoded = float(value).hex() if field.type is float else str(value)
            parts.append(f"{field.name}={encoded}")
        if self.strategy == "annulus":
            key_data = np.asarray(jax.random.key_data(key))
            parts.append(f"key={hash_arrays(key_data)}")
        for part in parts:
            digest.update(part.encode())
            digest.update(b"\0")
        return digest.hexdigest()[:16]


def _require_x64():
    """Raise unless JAX computes in float64, which the counts and radii need."""
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Neighbor selection needs jax_enable_x64.")


def _squared_distances(
    center: Int[Array, ""], points: Float[Array, "points dim"]
) -> Float[Array, " points"]:
    """The squared Euclidean distances from one center to every point, exactly zero
    from the center to itself."""
    point = points[center]
    squared = jnp.sum(point**2) + jnp.sum(points**2, axis=1) - 2 * point @ points.T
    is_self = center == jnp.arange(points.shape[0])
    return jnp.where(is_self, 0.0, jnp.maximum(squared, 0.0))


def _center_histogram(
    center: Int[Array, ""],
    points: Float[Array, "points dim"],
    low: Float[Array, ""],
    width: Float[Array, ""],
    bins: int,
) -> Int[Array, " bins"]:
    """The number of points whose distance from one center lies in each bin
    `(low + k width, low + (k + 1) width]`."""
    distances = jnp.sqrt(_squared_distances(center, points))
    in_range = (distances > low) & (distances <= low + bins * width)
    bin_index = jnp.clip(jnp.ceil((distances - low) / width) - 1, 0, bins - 1)
    return (
        jnp.zeros(bins, dtype=jnp.int64)
        .at[bin_index.astype(jnp.int64)]
        .add(in_range.astype(jnp.int64))
    )


@partial(jax.jit, static_argnames=("bins", "chunk_size"))
def _histogram(
    points: Float[Array, "points dim"],
    low: Float[Array, ""],
    width: Float[Array, ""],
    *,
    bins: int,
    chunk_size: int,
) -> Int[Array, " bins"]:
    """The histogram of `_center_histogram` summed over every center of the training
    set: a `vmap` over the centers of a chunk, a `scan` over the chunks that carries
    the histogram, and one more `vmap` over the centers left over when `chunk_size`
    does not divide their number."""

    def chunk_histogram(centers: Int[Array, " chunk"]) -> Int[Array, " bins"]:
        per_center = jax.vmap(
            lambda center: _center_histogram(center, points, low, width, bins)
        )(centers)
        return jnp.sum(per_center, axis=0)

    def add_chunk(
        histogram: Int[Array, " bins"], centers: Int[Array, " chunk"]
    ) -> tuple[Int[Array, " bins"], None]:
        return histogram + chunk_histogram(centers), None

    num_points = points.shape[0]
    num_full = num_points // chunk_size * chunk_size
    centers = jnp.arange(num_points)
    histogram, _ = jax.lax.scan(
        add_chunk,
        jnp.zeros(bins, dtype=jnp.int64),
        centers[:num_full].reshape(-1, chunk_size),
    )
    if num_full < num_points:
        histogram = histogram + chunk_histogram(centers[num_full:])
    return histogram


@dataclass(frozen=True)
class _Crossing:
    """The bin of a histogram pass in which the cumulative pair count reaches a
    target, with the counts up to its lower and its upper edge."""

    bin: int
    pairs_below: int
    pairs_at: int


def _locate_target(
    points: Float[Array, "points dim"],
    low: float,
    width: float,
    pairs_below_low: int,
    target_pairs: float,
    *,
    bins: int,
    chunk_size: int,
) -> _Crossing:
    """The bin of the histogram of `bins` bins from `low` in steps of `width` in which
    the number of pairs above the inner radius reaches `target_pairs`, given the
    `pairs_below_low` pairs between the inner radius and `low`."""
    histogram = _histogram(
        points,
        jnp.asarray(low),
        jnp.asarray(width),
        bins=bins,
        chunk_size=chunk_size,
    )
    cumulative = pairs_below_low + np.cumsum(np.asarray(histogram))
    if cumulative[-1] < target_pairs:
        raise ValueError(
            f"The annulus never holds {target_pairs} pairs: the inner radius is too "
            "large for the outer fraction."
        )
    crossing = int(np.argmax(cumulative >= target_pairs))
    below = int(cumulative[crossing - 1]) if crossing > 0 else pairs_below_low
    return _Crossing(
        bin=crossing, pairs_below=below, pairs_at=int(cumulative[crossing])
    )


def find_outer_radius(
    u: Float[np.ndarray, "trajectories time dim"],
    inner_radius: float,
    outer_fraction: float,
    *,
    radius_bins: int,
    chunk_size: int = 256,
) -> float:
    """The outer radius at which the annulus holds `outer_fraction` of the points on
    average.

    For a radius `r`, the size of the annulus of a center is the number of points of
    the training set whose distance from it lies in `(inner_radius, r]`, the center
    itself excluded and no Theiler window applied. The outer radius is the `r` at which
    the mean of that size over every center equals `outer_fraction` times the number
    of points. This is the definition of the outer radius in the submission's code.

    The mean size is a step function of `r`. Two histogram passes over every pair of
    points locate the step at which it reaches the target: the first spans
    `inner_radius` to twice the largest distance from the mean point, and the second
    refines the bin in which the target falls. The radius is then interpolated
    linearly in that bin, as `find_r_max` interpolates between its sweep radii, so it
    lies within one bin of the second pass, the span of the first pass divided by
    `radius_bins**2`, of the exact step.

    **Arguments:**

    - `u`: the training set.
    - `inner_radius`: the inner radius of the annulus.
    - `outer_fraction`: the fraction of the points, in `(0, 1)`.
    - `radius_bins`: the bins of each histogram pass, `SelectionSettings.radius_bins`.
    - `chunk_size`: the number of centers whose distances to every point are held at
        once. It sets the memory and not the radius: at 50,000 points a chunk of 256
        holds a few arrays of 256 x 50,000 float64, about 100 MB each.

    **Returns:**

    The outer radius.

    **Raises:**

    `ValueError` when even the largest radius holds fewer than the target.
    """
    _require_x64()
    points = jnp.asarray(u, dtype=jnp.float64).reshape(-1, u.shape[-1])
    target_pairs = outer_fraction * points.shape[0] ** 2
    largest = 2 * float(jnp.max(jnp.linalg.norm(points - points.mean(0), axis=1)))
    if largest <= inner_radius:
        raise ValueError(
            f"The inner radius {inner_radius} exceeds every distance between points."
        )
    # The factor keeps the largest distance inside the last bin despite rounding.
    width = (largest - inner_radius) * (1 + 1e-9) / radius_bins
    coarse = _locate_target(
        points,
        inner_radius,
        width,
        0,
        target_pairs,
        bins=radius_bins,
        chunk_size=chunk_size,
    )
    low = inner_radius + coarse.bin * width
    width = width / radius_bins
    fine = _locate_target(
        points,
        low,
        width,
        coarse.pairs_below,
        target_pairs,
        bins=radius_bins,
        chunk_size=chunk_size,
    )
    fraction_of_bin = (target_pairs - fine.pairs_below) / (
        fine.pairs_at - fine.pairs_below
    )
    return low + (fine.bin + fraction_of_bin) * width


def _select_center(
    center: Int[Array, ""],
    points: Float[Array, "points dim"],
    time_length: Int[Array, ""],
    inner_radius: Float[Array, ""],
    outer_radius: Float[Array, ""],
    theiler_window: Int[Array, ""],
    key: PRNGKeyArray,
    *,
    strategy: str,
    max_neighbors: int,
) -> tuple[Int[Array, " max_neighbors"], Int[Array, ""]]:
    """The row of the neighbor table of one center, and its count.

    A point is allowed when its distance from the center lies in
    `[inner_radius, outer_radius]` and it is not of the center's trajectory within
    `theiler_window` steps. Each allowed point gets a score: minus its squared distance
    for `"nearest"`, a uniform random number drawn with the key folded with the
    center's index for `"annulus"`. A row holds the allowed points of the
    `max_neighbors` highest scores, and the center itself in the slots left over.
    """
    squared = _squared_distances(center, points)
    point_indices = jnp.arange(points.shape[0])
    same_trajectory = center // time_length == point_indices // time_length
    steps_apart = jnp.abs(center - point_indices)
    allowed = (
        (squared >= inner_radius**2)
        & (squared <= outer_radius**2)
        & ~(same_trajectory & (steps_apart <= theiler_window))
    )
    if strategy == "nearest":
        scores = -squared
    else:
        scores = jax.random.uniform(jax.random.fold_in(key, center), (points.shape[0],))
    scores = jnp.where(allowed, scores, -jnp.inf)
    best_scores, best_points = jax.lax.top_k(scores, max_neighbors)
    is_neighbor = best_scores > -jnp.inf
    indices = jnp.where(is_neighbor, best_points, center)
    return indices, jnp.sum(is_neighbor)


@partial(jax.jit, static_argnames=("strategy", "max_neighbors", "chunk_size"))
def _select_rows(
    points: Float[Array, "points dim"],
    time_length: Int[Array, ""],
    inner_radius: Float[Array, ""],
    outer_radius: Float[Array, ""],
    theiler_window: Int[Array, ""],
    key: PRNGKeyArray,
    *,
    strategy: str,
    max_neighbors: int,
    chunk_size: int,
) -> tuple[Int[Array, "points max_neighbors"], Int[Array, " points"]]:
    """The rows of `_select_center` for every center, `chunk_size` centers at a
    time."""
    select = partial(
        _select_center,
        points=points,
        time_length=time_length,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        theiler_window=theiler_window,
        key=key,
        strategy=strategy,
        max_neighbors=max_neighbors,
    )
    return jax.lax.map(select, jnp.arange(points.shape[0]), batch_size=chunk_size)


def search_neighbors(
    u: Float[np.ndarray, "trajectories time dim"],
    settings: SelectionSettings,
    *,
    inner_radius: float,
    outer_radius: float,
    noise: NoiseLevel,
    key: PRNGKeyArray,
    chunk_size: int = 256,
) -> NeighborTable:
    """Select the neighbors of every point of `u` with given radii.

    Every point of every trajectory is a center and a candidate neighbor. A neighbor
    lies at a distance of at least `inner_radius` and at most `outer_radius` from its
    center, and outside the Theiler window of the center's trajectory. With
    `"nearest"` a row holds the nearest such points, nearest first; with `"annulus"` a
    uniform random subset of them, drawn from `key`. A row holds at most
    `settings.max_neighbors`, and the table does not depend on the chunk size.

    **Arguments:**

    - `u`: the points to select from.
    - `settings`: the strategy, the number of slots and the Theiler window are read;
        the radii are not computed from it.
    - `inner_radius`: the inner radius of the annulus.
    - `outer_radius`: the outer radius of the annulus.
    - `noise`: the noise estimates that the radii came from, recorded in the table.
    - `key`: the key of the random subset of `"annulus"`; `"nearest"` does not read it.
    - `chunk_size`: the number of centers whose distances to every point are held at
        once; the table does not depend on it.

    **Returns:**

    The neighbor table of `u`.
    """
    _require_x64()
    _, time_length, dim = u.shape
    points = jnp.asarray(u, dtype=jnp.float64).reshape(-1, dim)
    if settings.max_neighbors > points.shape[0]:
        raise ValueError(
            f"max_neighbors {settings.max_neighbors} exceeds the "
            f"{points.shape[0]} points of the training set."
        )
    rows, counts = _select_rows(
        points,
        jnp.asarray(time_length),
        jnp.asarray(inner_radius, dtype=jnp.float64),
        jnp.asarray(outer_radius, dtype=jnp.float64),
        jnp.asarray(settings.theiler_window),
        key,
        strategy=settings.strategy,
        max_neighbors=settings.max_neighbors,
        chunk_size=chunk_size,
    )
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(
        NeighborTable,
        NeighborTable(
            indices=rows.astype(jnp.int32),
            counts=counts.astype(jnp.int32),
            inner_radius=jnp.asarray(inner_radius, dtype=jnp.float64),
            outer_radius=jnp.asarray(outer_radius, dtype=jnp.float64),
            noise_second_order=jnp.asarray(noise.second_order, dtype=jnp.float64),
            noise_third_order=jnp.asarray(noise.third_order, dtype=jnp.float64),
        ),
    )


def build_neighbor_table(
    u: Float[np.ndarray, "trajectories time dim"],
    settings: SelectionSettings,
    *,
    key: PRNGKeyArray,
    chunk_size: int = 256,
) -> NeighborTable:
    """Build the neighbor table of a training set.

    The inner radius is `settings.inner_multiplier` times the second-order noise
    estimate of `estimate_noise_level`. The outer radius is the radius of
    `find_outer_radius` at `settings.outer_fraction` and `settings.radius_bins`.
    `search_neighbors` then fills the table.

    **Arguments:**

    - `u`: the noisy, standardized training set.
    - `settings`: the selection settings.
    - `key`: the key of the random subset of `"annulus"`.
    - `chunk_size`: the number of centers whose distances to every point are held at
        once; the table does not depend on it.

    **Returns:**

    The neighbor table, with the radii and the noise estimates.
    """
    noise = estimate_noise_level(u)
    inner_radius = settings.inner_multiplier * noise.second_order
    outer_radius = find_outer_radius(
        u,
        inner_radius,
        settings.outer_fraction,
        radius_bins=settings.radius_bins,
        chunk_size=chunk_size,
    )
    return search_neighbors(
        u,
        settings,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        noise=noise,
        key=key,
        chunk_size=chunk_size,
    )


Builder = Callable[..., NeighborTable]
"""A function with the signature of `build_neighbor_table`."""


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

    The entry is `cache_dir/<settings.cache_key(view, key=key)>/table.npz`. When it
    exists, it is read by `NeighborTable.load`, and its stored hash of the array it was
    built from must equal the hash of `u`. When it does not exist, the table is built
    by `build` and written there by `NeighborTable.save` with the hash of `u`.

    **Arguments:**

    - `u`: the noisy, standardized training set of `view`.
    - `view`: the view of the training set.
    - `settings`: the selection settings.
    - `cache_dir`: the directory of the cache entries.
    - `key`: the key of the build. Under `"annulus"` it is part of the cache key;
        under `"nearest"` a table read from the cache does not use it.
    - `build`: the function that builds a table, `build_neighbor_table`; a test passes
        a wrapper to count the builds.

    **Returns:**

    The neighbor table of `u`.

    **Raises:**

    `ValueError` when the stored hash differs from the hash of `u` (rule R11): the
    cache entry was built from other data, and it is not rebuilt silently.
    """
    path = Path(cache_dir) / settings.cache_key(view, key=key) / _TABLE_FILE
    u_hash = hash_arrays(u)
    if path.exists():
        return NeighborTable.load(path, u_hash=u_hash)
    table = build(u, settings, key=key)
    table.save(path, u_hash=u_hash)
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
