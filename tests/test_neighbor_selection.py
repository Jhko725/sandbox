"""Neighbor selection: the noise estimate, the radii and the neighbor table."""

import jax
import numpy as np
import pytest
from helpers import lorenz63_dataset, TOL
from hypothesis import given, strategies as st
from jaxtyping import Float, Int
from neighborwatch.neighborhood.noise import estimate_noise_level
from neighborwatch.neighborhood.selection import (
    build_neighbor_table,
    find_outer_radius,
    search_neighbors,
    SelectionSettings,
)
from neighborwatch.neighborhood.table import NeighborTable
from scipy.spatial import KDTree


_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)

# The asymptotic variance of the MAD scale of n independent Gaussian samples, in units
# of sigma**2 / n: 1 / (16 phi(q)**2 q**2) with q = Phi^{-1}(3/4) = 0.6745, from the
# variance p (1 - p) / (n f(q)**2) of the sample median of |X|, whose density at q is
# f(q) = 2 phi(q), at p = 1/2.
_MAD_VARIANCE = 1.3605

# Successive differences of independent noise are correlated, with lag correlations
# rho_k. For a Gaussian pair of correlation rho, the indicators of |X| <= q and
# |Y| <= q have a correlation of at most rho**2, since the indicator is even and its
# Hermite expansion starts at degree 2. The variance of the median is then inflated by
# at most 1 + 2 sum_k rho_k**2: 1 + 2 (4/9 + 1/36) = 1.94 for second differences
# (rho = -2/3, 1/6), and 1 + 2 (9/16 + 9/100 + 1/400) = 2.31 for third differences
# (rho = -3/4, 3/10, -1/20). The larger bound covers both.
_DEPENDENCE_INFLATION = 2.31

# The two statements of the plan about a sine: its second- and third-order estimates
# differ by more than 10% at 8 points per period and agree within 5% at 100.
_COARSE_DIFFERENCE = 0.10
_FINE_AGREEMENT = 0.05

# The noise added to the sine, relative to its unit amplitude. At 100 points per period
# the second difference of the sine is 4 sin(pi/100)**2 / sqrt(6) = 0.0016 of its
# amplitude, small against this noise, so both estimates see the noise; at 8 points per
# period it is 0.24 and the third difference 0.10, far above it.
_SINE_NOISE = 0.01


@given(
    intercepts=st.lists(st.integers(-100, 100), min_size=6, max_size=6),
    slopes=st.lists(st.integers(-100, 100), min_size=6, max_size=6),
)
def test_noise_is_zero_on_a_line(intercepts: list[int], slopes: list[int]):
    """Integer lines are exact in float64, so every difference is exactly zero."""
    steps = np.arange(50.0)[None, :, None]
    u = np.reshape(intercepts, (2, 1, 3)) + np.reshape(slopes, (2, 1, 3)) * steps
    assert estimate_noise_level(u, order=2) == 0.0
    assert estimate_noise_level(u, order=3) == 0.0


@given(seed=_SEEDS, noise_level=st.floats(1e-3, 1.0))
def test_noise_recovers_a_gaussian_level(seed: int, noise_level: float):
    """The estimates at order 2 and 3 recover the noise on lines within
    TOL["sampling_sigmas"] standard errors, the standard error bounded by
    sqrt(_DEPENDENCE_INFLATION * _MAD_VARIANCE / n) relative, n the number of
    differences over every trajectory and coordinate."""
    rng = np.random.default_rng(seed)
    steps = np.arange(1000.0)[None, :, None]
    u = 3.0 - 2.0 * steps + noise_level * rng.standard_normal((4, 1000, 3))
    num_differences = 4 * 997 * 3
    bound = TOL["sampling_sigmas"] * np.sqrt(
        _DEPENDENCE_INFLATION * _MAD_VARIANCE / num_differences
    )
    for order in (2, 3):
        assert abs(estimate_noise_level(u, order=order) / noise_level - 1) < bound


def noisy_sine(
    seed: int, points_per_period: int
) -> Float[np.ndarray, "trajectories time dim"]:
    """Four trajectories of 1000 points of a unit sine in three coordinates, with
    random phases and Gaussian noise of standard deviation `_SINE_NOISE`."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, size=(4, 1, 3))
    steps = np.arange(1000)[None, :, None]
    sine = np.sin(2 * np.pi * steps / points_per_period + phases)
    return sine + _SINE_NOISE * rng.standard_normal((4, 1000, 3))


def relative_spread(u: Float[np.ndarray, "trajectories time dim"]) -> float:
    """The difference of the estimates at order 2 and 3, relative to the one at
    order 3."""
    second = estimate_noise_level(u, order=2)
    third = estimate_noise_level(u, order=3)
    return abs(second - third) / third


@given(seed=_SEEDS)
def test_noise_orders_disagree_on_a_coarse_sine(seed: int):
    """At 8 points per period the sine dominates both differences, unequally."""
    assert relative_spread(noisy_sine(seed, 8)) > _COARSE_DIFFERENCE


@given(seed=_SEEDS)
def test_noise_orders_agree_on_a_fine_sine(seed: int):
    """At 100 points per period the noise dominates both differences."""
    assert relative_spread(noisy_sine(seed, 100)) < _FINE_AGREEMENT


@pytest.mark.parametrize(("order", "time_points"), [(0, 10), (2, 2), (3, 3)])
def test_noise_estimate_raises_without_one_difference(order: int, time_points: int):
    """An order below 1 raises, and so do trajectories with no more time points than
    the order, which have no difference of that order."""
    with pytest.raises(ValueError, match="order"):
        estimate_noise_level(np.zeros((2, time_points, 3)), order=order)


@pytest.mark.parametrize(
    ("strategy", "metric"), [("ball", "full_state"), ("nearest", "delay")]
)
def test_settings_reject_unknown_values(strategy: str, metric: str):
    """An unknown strategy or metric raises at construction."""
    with pytest.raises(ValueError, match="Unknown"):
        SelectionSettings(strategy=strategy, metric=metric)


@pytest.mark.parametrize("radius_bins", [0, 1])
def test_settings_reject_fewer_than_two_bins(radius_bins: int):
    """A bin count below 2 raises at construction."""
    with pytest.raises(ValueError, match="radius_bins"):
        SelectionSettings(strategy="nearest", radius_bins=radius_bins)


# The Theiler window of the tests, shorter than the default: about half of the pairs 5
# steps apart on the fixture's trajectories lie in the annulus, so the bound of the
# window decides whether they are neighbors.
_THEILER = 5
_LARGE = 1024  # more slots than any center of the fixture has allowed points
_SMALL = 64  # fewer slots than many centers have allowed points


@pytest.fixture(scope="module")
def lorenz() -> Float[np.ndarray, "trajectories time dim"]:
    """Four standardized Lorenz63 trajectories of 1000 points at a step of 0.01, with
    Gaussian noise of standard deviation 0.01."""
    dataset = lorenz63_dataset(4, 10.0, seed=0)
    u = dataset.u[:, :1000]
    u = (u - u.mean(axis=(0, 1))) / u.std(axis=(0, 1))
    return u + 0.01 * np.random.default_rng(1).standard_normal(u.shape)


def oracle_rows(
    u: Float[np.ndarray, "trajectories time dim"],
    inner_radius: float,
    outer_radius: float,
) -> list[Int[np.ndarray, " allowed"]]:
    """The allowed points of every center, nearest first, from SciPy's KD-tree (since
    SciPy 1.6 `KDTree` is the implementation of `cKDTree`): the points within the outer
    radius, less those closer than the inner radius and those of the center's
    trajectory within `_THEILER` steps."""
    time_length = u.shape[1]
    points = u.reshape(-1, u.shape[-1])
    within = KDTree(points).query_ball_point(points, outer_radius)
    rows = []
    for center, candidates in enumerate(within):
        candidates = np.asarray(candidates, dtype=np.int64)
        distances = np.linalg.norm(points[candidates] - points[center], axis=1)
        same_trajectory = candidates // time_length == center // time_length
        near_in_time = same_trajectory & (np.abs(candidates - center) <= _THEILER)
        keep = (distances >= inner_radius) & ~near_in_time
        rows.append(candidates[keep][np.argsort(distances[keep])])
    return rows


def as_numpy(table: NeighborTable) -> NeighborTable:
    """The table with NumPy leaves, so that `NeighborTable.stored` on each of thousands
    of centers slices NumPy arrays and does not dispatch to JAX once per call."""
    return jax.tree.map(np.asarray, table)


@pytest.fixture(scope="module")
def nearest_large(lorenz: Float[np.ndarray, "trajectories time dim"]) -> NeighborTable:
    """The table of `"nearest"` with more slots than any row needs, with NumPy
    leaves."""
    settings = SelectionSettings(
        strategy="nearest", max_neighbors=_LARGE, theiler_window=_THEILER
    )
    return as_numpy(build_neighbor_table(lorenz, settings, key=jax.random.key(0)))


@pytest.fixture(scope="module")
def oracle(
    lorenz: Float[np.ndarray, "trajectories time dim"], nearest_large: NeighborTable
) -> list[Int[np.ndarray, " allowed"]]:
    """The KD-tree rows at the radii of `nearest_large`."""
    return oracle_rows(
        lorenz, float(nearest_large.inner_radius), float(nearest_large.outer_radius)
    )


def search_at_radii_of(
    u: Float[np.ndarray, "trajectories time dim"],
    reference: NeighborTable,
    strategy: str,
    max_neighbors: int,
    seed: int,
    chunk_size: int = 256,
) -> NeighborTable:
    """The table of `u` at the radii of `reference`, with NumPy leaves."""
    table = search_neighbors(
        u,
        SelectionSettings(
            strategy=strategy, max_neighbors=max_neighbors, theiler_window=_THEILER
        ),
        inner_radius=float(reference.inner_radius),
        outer_radius=float(reference.outer_radius),
        key=jax.random.key(seed),
        chunk_size=chunk_size,
    )
    return as_numpy(table)


def test_radii_follow_their_definitions(
    lorenz: Float[np.ndarray, "trajectories time dim"], nearest_large: NeighborTable
):
    """The inner radius is 8 noise estimates; at the outer radius the annulus holds 5%
    of the points on average, counted by the KD-tree to within the resolution of
    `find_outer_radius`, two of its finest bins on either side."""
    inner_radius = float(nearest_large.inner_radius)
    assert inner_radius == 8 * estimate_noise_level(lorenz, order=2)
    points = lorenz.reshape(-1, 3)
    tree = KDTree(points)
    largest = 2 * np.max(np.linalg.norm(points - points.mean(0), axis=1))
    resolution = 2 * (largest - inner_radius) / 1024**2
    outer_radius = float(nearest_large.outer_radius)
    assert outer_radius == find_outer_radius(
        lorenz, inner_radius, 0.05, radius_bins=1024
    )

    def mean_annulus_size(radius: float) -> float:
        within = tree.query_ball_point(points, radius, return_length=True)
        inside = tree.query_ball_point(points, inner_radius, return_length=True)
        return float(np.mean(within - inside))

    target = 0.05 * points.shape[0]
    assert mean_annulus_size(outer_radius - resolution) <= target
    assert mean_annulus_size(outer_radius + resolution) >= target


def test_nearest_table_equals_the_kd_tree(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    oracle: list[Int[np.ndarray, " allowed"]],
):
    """With room for every allowed point, a row of `"nearest"` is the KD-tree's row in
    the same order; with fewer slots, it is the KD-tree's nearest points."""
    assert max(len(row) for row in oracle) < _LARGE
    small = search_at_radii_of(lorenz, nearest_large, "nearest", _SMALL, seed=0)
    assert any(len(row) > _SMALL for row in oracle)
    for center, row in enumerate(oracle):
        np.testing.assert_array_equal(nearest_large.stored(center), row)
        np.testing.assert_array_equal(small.stored(center), row[:_SMALL])


def test_annulus_table_equals_the_kd_tree(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    oracle: list[Int[np.ndarray, " allowed"]],
):
    """With room for every allowed point, a row of `"annulus"` holds the KD-tree's row;
    with fewer slots, a subset of it of the size of the slots, which depends on the
    key."""
    large = search_at_radii_of(lorenz, nearest_large, "annulus", _LARGE, seed=0)
    small = search_at_radii_of(lorenz, nearest_large, "annulus", _SMALL, seed=0)
    other_key = search_at_radii_of(lorenz, nearest_large, "annulus", _SMALL, seed=1)
    for center, row in enumerate(oracle):
        np.testing.assert_array_equal(np.sort(large.stored(center)), np.sort(row))
        subset = small.stored(center)
        assert len(np.unique(subset)) == min(len(row), _SMALL)
        assert np.isin(subset, row).all()
    assert not np.array_equal(np.asarray(small.indices), np.asarray(other_key.indices))


@pytest.mark.parametrize("strategy", ["annulus", "nearest"])
def test_stored_neighbors_lie_in_the_allowed_range(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    strategy: str,
):
    """No stored neighbor is of the center's trajectory within the Theiler window,
    closer than the inner radius, or farther than the outer radius."""
    table = search_at_radii_of(lorenz, nearest_large, strategy, _SMALL, seed=0)
    points = lorenz.reshape(-1, 3)
    time_length = lorenz.shape[1]
    for center in range(points.shape[0]):
        neighbors = table.stored(center)
        distances = np.linalg.norm(points[neighbors] - points[center], axis=1)
        same_trajectory = neighbors // time_length == center // time_length
        assert not (same_trajectory & (np.abs(neighbors - center) <= _THEILER)).any()
        assert (distances >= float(table.inner_radius)).all()
        assert (distances <= float(table.outer_radius)).all()


def test_nearest_leaves_out_only_farther_points(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    oracle: list[Int[np.ndarray, " allowed"]],
):
    """With `"nearest"`, no allowed point that is not stored is closer than the
    farthest stored one."""
    table = search_at_radii_of(lorenz, nearest_large, "nearest", _SMALL, seed=0)
    points = lorenz.reshape(-1, 3)
    for center, row in enumerate(oracle):
        neighbors = table.stored(center)
        left_out = np.setdiff1d(row, neighbors)
        if len(neighbors) == 0 or len(left_out) == 0:
            continue
        farthest = np.linalg.norm(points[neighbors] - points[center], axis=1).max()
        closest_left_out = np.linalg.norm(
            points[left_out] - points[center], axis=1
        ).min()
        assert closest_left_out >= farthest


@pytest.mark.parametrize("strategy", ["annulus", "nearest"])
def test_counts_are_the_valid_slots(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    oracle: list[Int[np.ndarray, " allowed"]],
    strategy: str,
):
    """`counts` is the number of slots that do not hold the center, which come first
    in the row, and is `max_neighbors` wherever the allowed range holds at least that
    many points."""
    table = search_at_radii_of(lorenz, nearest_large, strategy, _SMALL, seed=0)
    indices = np.asarray(table.indices)
    counts = np.asarray(table.counts)
    holds_center = indices == np.arange(indices.shape[0])[:, None]
    np.testing.assert_array_equal(holds_center, np.arange(_SMALL) >= counts[:, None])
    allowed = np.array([len(row) for row in oracle])
    np.testing.assert_array_equal(counts, np.minimum(allowed, _SMALL))


# A chunk size that divides the fixture's 4000 centers, against the default of 256,
# which leaves 160 centers over.
_DIVIDING_CHUNK = 500


def test_outer_radius_does_not_depend_on_the_chunk_size(
    lorenz: Float[np.ndarray, "trajectories time dim"], nearest_large: NeighborTable
):
    """The outer radius at a chunk size that divides the number of centers equals the
    one at the default chunk size, which does not."""
    outer_radius = find_outer_radius(
        lorenz,
        float(nearest_large.inner_radius),
        0.05,
        radius_bins=1024,
        chunk_size=_DIVIDING_CHUNK,
    )
    assert outer_radius == float(nearest_large.outer_radius)


@pytest.mark.parametrize("strategy", ["annulus", "nearest"])
def test_table_does_not_depend_on_the_chunk_size(
    lorenz: Float[np.ndarray, "trajectories time dim"],
    nearest_large: NeighborTable,
    strategy: str,
):
    """A chunk size that divides the number of centers and one that does not give
    equal tables."""
    tables = [
        search_at_radii_of(
            lorenz, nearest_large, strategy, _SMALL, seed=0, chunk_size=chunk_size
        )
        for chunk_size in (256, _DIVIDING_CHUNK)
    ]
    for leaf, other in zip(*map(jax.tree.leaves, tables), strict=True):
        np.testing.assert_array_equal(leaf, other)
