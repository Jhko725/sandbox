"""Neighbor selection: from a training set and selection settings to a neighbor table.

`build_neighbor_table` estimates the noise level, sets the inner radius to a multiple
of it, finds the outer radius at which the annulus holds a set fraction of the points
on average, and stores the neighbors of every center. `search_neighbors` is the last
step alone, for a split that takes its radii from another table.

Distances are computed by brute force in JAX, between a chunk of centers and every
point of the training set, so memory grows with the chunk times the number of points
and never with the square of the number of points.
"""

from dataclasses import dataclass
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .noise import estimate_noise_level, NoiseLevel
from .table import NeighborTable


SELECTOR_VERSION = 1
"""The version of the selection algorithm, which a cache key of a neighbor table reads.
It changes whenever a table built from the same data and settings would change."""

_STRATEGIES = ("annulus", "nearest")
_METRICS = ("full_state",)

# The number of centers whose distances to every point are held at once. At 50,000
# points a chunk holds a few arrays of 256 x 50,000 float64, about 100 MB each.
_CENTER_CHUNK = 256

# The bins of each of the two histogram passes of `find_outer_radius`. Two passes
# resolve the outer radius to the largest pairwise distance divided by 1024**2.
_HISTOGRAM_BINS = 1024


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
    """

    strategy: str
    inner_multiplier: float = 8.0
    outer_fraction: float = 0.05
    max_neighbors: int = 256
    theiler_window: int = 50
    metric: str = "full_state"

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


def _require_x64():
    """Raise unless JAX computes in float64, which the counts and radii need."""
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Neighbor selection needs jax_enable_x64.")


def _squared_distances(
    center_indices: Int[Array, " chunk"], points: Float[Array, "points dim"]
) -> Float[Array, "chunk points"]:
    """The squared Euclidean distances from each center of a chunk to every point,
    exactly zero from a center to itself."""
    centers = points[center_indices]
    squared = (
        jnp.sum(centers**2, axis=1, keepdims=True)
        + jnp.sum(points**2, axis=1)
        - 2 * centers @ points.T
    )
    is_self = center_indices[:, None] == jnp.arange(points.shape[0])
    return jnp.where(is_self, 0.0, jnp.maximum(squared, 0.0))


@partial(jax.jit, static_argnames="bins")
def _histogram_chunk(
    center_indices: Int[Array, " chunk"],
    center_is_real: Bool[Array, " chunk"],
    points: Float[Array, "points dim"],
    low: Float[Array, ""],
    width: Float[Array, ""],
    *,
    bins: int,
) -> Int[Array, " bins"]:
    """The number of pairs of a chunk of centers and every point whose distance lies
    in each bin `(low + k width, low + (k + 1) width]`. Padding centers count
    nothing."""
    distances = jnp.sqrt(_squared_distances(center_indices, points))
    in_range = (distances > low) & (distances <= low + bins * width)
    in_range = in_range & center_is_real[:, None]
    bin_index = jnp.clip(jnp.ceil((distances - low) / width) - 1, 0, bins - 1)
    return (
        jnp.zeros(bins, dtype=jnp.int64)
        .at[bin_index.astype(jnp.int64).ravel()]
        .add(in_range.ravel().astype(jnp.int64))
    )


def _padded_chunks(num_points: int) -> list[tuple[Int[Array, " chunk"], int]]:
    """The center indices in chunks of `_CENTER_CHUNK`, the last one padded with
    center 0, each with its number of real centers."""
    chunks = []
    for start in range(0, num_points, _CENTER_CHUNK):
        stop = min(start + _CENTER_CHUNK, num_points)
        indices = np.zeros(_CENTER_CHUNK, dtype=np.int64)
        indices[: stop - start] = np.arange(start, stop)
        chunks.append((jnp.asarray(indices), stop - start))
    return chunks


def _histogram(
    points: Float[Array, "points dim"], low: float, width: float
) -> Int[np.ndarray, " bins"]:
    """The histogram of `_histogram_chunk` over every center of the training set."""
    counts = np.zeros(_HISTOGRAM_BINS, dtype=np.int64)
    for center_indices, num_real in _padded_chunks(points.shape[0]):
        center_is_real = jnp.arange(_CENTER_CHUNK) < num_real
        counts += np.asarray(
            _histogram_chunk(
                center_indices,
                center_is_real,
                points,
                jnp.asarray(low),
                jnp.asarray(width),
                bins=_HISTOGRAM_BINS,
            )
        )
    return counts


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
) -> _Crossing:
    """The bin of the histogram from `low` in steps of `width` in which the number of
    pairs above the inner radius reaches `target_pairs`, given the `pairs_below_low`
    pairs between the inner radius and `low`."""
    cumulative = pairs_below_low + np.cumsum(_histogram(points, low, width))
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
    1024**2, of the exact step.

    **Arguments:**

    - `u`: the training set.
    - `inner_radius`: the inner radius of the annulus.
    - `outer_fraction`: the fraction of the points, in `(0, 1)`.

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
    width = (largest - inner_radius) * (1 + 1e-9) / _HISTOGRAM_BINS
    coarse = _locate_target(points, inner_radius, width, 0, target_pairs)
    low = inner_radius + coarse.bin * width
    width = width / _HISTOGRAM_BINS
    fine = _locate_target(points, low, width, coarse.pairs_below, target_pairs)
    fraction_of_bin = (target_pairs - fine.pairs_below) / (
        fine.pairs_at - fine.pairs_below
    )
    return low + (fine.bin + fraction_of_bin) * width


@partial(jax.jit, static_argnames=("strategy", "max_neighbors"))
def _select_chunk(
    center_indices: Int[Array, " chunk"],
    points: Float[Array, "points dim"],
    time_length: Int[Array, ""],
    inner_radius: Float[Array, ""],
    outer_radius: Float[Array, ""],
    theiler_window: Int[Array, ""],
    key: PRNGKeyArray,
    *,
    strategy: str,
    max_neighbors: int,
) -> tuple[Int[Array, "chunk max_neighbors"], Int[Array, " chunk"]]:
    """The rows of the neighbor table for a chunk of centers, and their counts.

    A point is allowed when its distance from the center lies in
    `[inner_radius, outer_radius]` and it is not of the center's trajectory within
    `theiler_window` steps. Each allowed point gets a score: minus its squared distance
    for `"nearest"`, a uniform random number drawn with the key folded with the
    center's index for `"annulus"`. A row holds the allowed points of the
    `max_neighbors` highest scores, and the center itself in the slots left over.
    """
    squared = _squared_distances(center_indices, points)
    point_indices = jnp.arange(points.shape[0])
    same_trajectory = (
        center_indices[:, None] // time_length == point_indices // time_length
    )
    steps_apart = jnp.abs(center_indices[:, None] - point_indices)
    allowed = (
        (squared >= inner_radius**2)
        & (squared <= outer_radius**2)
        & ~(same_trajectory & (steps_apart <= theiler_window))
    )
    if strategy == "nearest":
        scores = -squared
    else:
        scores = jax.vmap(
            lambda center: jax.random.uniform(
                jax.random.fold_in(key, center), (points.shape[0],)
            )
        )(center_indices)
    scores = jnp.where(allowed, scores, -jnp.inf)
    best_scores, best_points = jax.lax.top_k(scores, max_neighbors)
    is_neighbor = best_scores > -jnp.inf
    indices = jnp.where(is_neighbor, best_points, center_indices[:, None])
    return indices, jnp.sum(is_neighbor, axis=1)


def search_neighbors(
    u: Float[np.ndarray, "trajectories time dim"],
    settings: SelectionSettings,
    *,
    inner_radius: float,
    outer_radius: float,
    noise: NoiseLevel,
    key: PRNGKeyArray,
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
    rows, counts = [], []
    for center_indices, num_real in _padded_chunks(points.shape[0]):
        chunk_rows, chunk_counts = _select_chunk(
            center_indices,
            points,
            jnp.asarray(time_length),
            jnp.asarray(inner_radius, dtype=jnp.float64),
            jnp.asarray(outer_radius, dtype=jnp.float64),
            jnp.asarray(settings.theiler_window),
            key,
            strategy=settings.strategy,
            max_neighbors=settings.max_neighbors,
        )
        rows.append(chunk_rows[:num_real])
        counts.append(chunk_counts[:num_real])
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(
        NeighborTable,
        NeighborTable(
            indices=jnp.concatenate(rows).astype(jnp.int32),
            counts=jnp.concatenate(counts).astype(jnp.int32),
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
) -> NeighborTable:
    """Build the neighbor table of a training set.

    The inner radius is `settings.inner_multiplier` times the second-order noise
    estimate of `estimate_noise_level`. The outer radius is the radius of
    `find_outer_radius` at `settings.outer_fraction`. `search_neighbors` then fills
    the table.

    **Arguments:**

    - `u`: the noisy, standardized training set.
    - `settings`: the selection settings.
    - `key`: the key of the random subset of `"annulus"`.

    **Returns:**

    The neighbor table, with the radii and the noise estimates.
    """
    noise = estimate_noise_level(u)
    inner_radius = settings.inner_multiplier * noise.second_order
    outer_radius = find_outer_radius(u, inner_radius, settings.outer_fraction)
    return search_neighbors(
        u,
        settings,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        noise=noise,
        key=key,
    )
