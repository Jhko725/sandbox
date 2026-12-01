"""The identity of a training set: a dataset with its content hash, and a view of it."""

from copy import replace
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from helpers import lorenz63_dataset, TOL
from hypothesis import assume, given, strategies as st
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.view import DatasetView
from neighborwatch.transforms import Standardization
from neighborwatch.utils.hashing import hash_arrays


_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)


def _rewrite_hash(source: Path, target: Path, stored_hash: str | None):
    """Copy the file `source` to `target` with `stored_hash` as its `content_hash`
    attribute, or without the attribute when it is `None`."""
    stored = xr.load_dataset(source, engine="h5netcdf")
    stored.attrs.pop("content_hash")
    if stored_hash is not None:
        stored.attrs["content_hash"] = stored_hash
    stored.to_netcdf(target, engine="h5netcdf")


@pytest.fixture(scope="module")
def clean() -> TimeSeriesDataset:
    """Clean Lorenz63 data: 8 trajectories of 2000 points at a step of 0.01, enough
    points that the variance bound below detects noise 1.5 times too large at a noise
    level of 0.1 or more. The period and the spectrum are placeholders that the file
    layout needs."""
    return replace(lorenz63_dataset(8, 20.0, seed=0), period=1.0, lyapunovs=np.zeros(3))


@pytest.fixture(scope="module")
def train_path(
    clean: TimeSeriesDataset, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """`clean` written to a file with its content hash."""
    path = tmp_path_factory.mktemp("data") / "lorenz63_train.hdf5"
    clean.to_hdf5(path)
    return path


def training_view(
    dataset: TimeSeriesDataset,
    *,
    num_trajectories: int | None = None,
    noise_level: float = 0.1,
    noise_seed: int = 0,
) -> DatasetView:
    """The view of `dataset` standardized by the statistics of its own trajectories."""
    count = len(dataset) if num_trajectories is None else num_trajectories
    return DatasetView(
        dataset=dataset,
        standardization=Standardization.compute(dataset.u[:count]),
        num_trajectories=num_trajectories,
        noise_level=noise_level,
        noise_seed=noise_seed,
    )


def reversed_dataset(dataset: TimeSeriesDataset) -> TimeSeriesDataset:
    """Another dataset of the same shape: the trajectories of `dataset` in reverse
    order."""
    return replace(dataset, u=dataset.u[::-1].copy())


@given(noise_level=st.floats(min_value=0.0, max_value=1.0), seed=_SEEDS)
def test_noisy_states_have_variance_one_plus_noise(
    clean: TimeSeriesDataset, noise_level: float, seed: int
):
    """Standardized by its own statistics and then noised at level `p`, each coordinate
    has the standard deviation `sqrt(1 + p**2)`."""
    view = training_view(clean, noise_level=noise_level, noise_seed=seed)
    # The bound treats the clean standardized states x as fixed and only the noise e
    # as random; the noise is independent across points, while x is correlated along
    # each trajectory, which does not matter once x is fixed. Over the N points of one
    # coordinate, x has mean 0 and variance exactly 1, so the sample variance of x + e
    # is 1 + var(e) + 2 cov(x, e) up to a term of order p**2 / N. var(e) has the
    # standard deviation p**2 sqrt(2 / N), and cov(x, e) = mean(x e) has p / sqrt(N);
    # the two are uncorrelated, so the sample variance has the standard deviation
    # p sqrt((2 p**2 + 4) / N) about 1 + p**2.
    num_points = view.noisy.shape[0] * view.noisy.shape[1]
    p = view.noise_level
    sigma = p * np.sqrt((2 * p**2 + 4) / num_points)
    bound = (
        TOL["sampling_sigmas"] * sigma
        + p**2 / num_points
        + TOL["standardized_variance"]
    )
    variance = np.var(view.noisy, axis=(0, 1))
    assert np.all(np.abs(variance - (1 + p**2)) <= bound), (variance, bound)


@given(seed=_SEEDS, other_seed=_SEEDS)
def test_noise_is_fixed_by_its_seed(
    clean: TimeSeriesDataset, seed: int, other_seed: int
):
    """The same seed draws the same noise and another seed other noise, and the clean
    states are the standardized states of the file whatever the seed."""
    assume(seed != other_seed)
    view = training_view(clean, noise_seed=seed)
    again = training_view(clean, noise_seed=seed)
    other = replace(view, noise_seed=other_seed)

    np.testing.assert_array_equal(again.noisy, view.noisy)
    assert not np.array_equal(other.noisy, view.noisy)
    np.testing.assert_array_equal(other.clean, view.clean)
    expected = np.asarray(view.standardization(jnp.asarray(clean.u)))
    np.testing.assert_array_equal(view.clean, expected)


def test_two_files_of_one_shape_get_different_noise(clean: TimeSeriesDataset):
    """Two files of the same shape under one standardization, noise level and seed get
    different noise."""
    view = training_view(clean)
    other = replace(view, dataset=reversed_dataset(clean))

    assert other.noisy.shape == view.noisy.shape
    assert not np.allclose(other.noisy - other.clean, view.noisy - view.clean)


@given(data=st.data())
def test_noise_of_the_first_trajectories_does_not_depend_on_their_count(
    clean: TimeSeriesDataset, data: st.DataObject
):
    """A view of the first `n` trajectories holds the first `n` trajectories of the
    view of all of them, noise included, under one standardization, at the same
    times."""
    count = data.draw(st.integers(min_value=1, max_value=len(clean) - 1))
    seed = data.draw(_SEEDS)
    every = training_view(clean, noise_seed=seed)
    first = replace(every, num_trajectories=count)

    np.testing.assert_array_equal(first.t, every.t)
    np.testing.assert_array_equal(first.noisy, every.noisy[:count])


def test_view_arrays_cannot_be_written(clean: TimeSeriesDataset):
    """The arrays of a view are read-only, so that no caller changes the data of
    another."""
    view = training_view(clean)
    for array in (view.t, view.clean, view.noisy):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


def test_dataset_arrays_cannot_be_written(clean: TimeSeriesDataset):
    """A write through the dataset raises, so that the content hash stays the hash of
    the arrays; the array that the caller passed in can still be written."""
    u = clean.u.copy()
    dataset = replace(clean, u=u)
    for array in (dataset.t, dataset.u):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0
    u[0] = 0.0


@pytest.mark.parametrize("num_trajectories", [0, 9])
def test_a_trajectory_count_outside_the_file_raises(
    clean: TimeSeriesDataset, num_trajectories: int
):
    """A view uses between 1 and all of the trajectories of its file."""
    with pytest.raises(ValueError, match="num_trajectories"):
        replace(training_view(clean), num_trajectories=num_trajectories)


def test_the_training_view_is_the_source_of_its_statistics(clean: TimeSeriesDataset):
    """A view standardized by the statistics of its own trajectories is their source;
    the view of another file, or of fewer trajectories, under that standardization is
    not."""
    view = training_view(clean, num_trajectories=6)

    assert view.is_statistics_source
    assert not replace(view, dataset=reversed_dataset(clean)).is_statistics_source
    assert not replace(view, num_trajectories=5).is_statistics_source


def test_a_dataset_survives_a_write_and_a_load(
    clean: TimeSeriesDataset, tmp_path: Path
):
    """`from_hdf5` reads back what `to_hdf5` wrote, with the same content hash."""
    path = tmp_path / "lorenz63.hdf5"
    clean.to_hdf5(path)
    loaded = TimeSeriesDataset.from_hdf5(path)

    assert loaded.content_hash == clean.content_hash
    np.testing.assert_array_equal(loaded.t, clean.t)
    np.testing.assert_array_equal(loaded.u, clean.u)
    assert loaded.period == clean.period
    np.testing.assert_array_equal(loaded.lyapunovs, clean.lyapunovs)


def test_to_hdf5_raises_without_a_period(clean: TimeSeriesDataset, tmp_path: Path):
    """A dataset that has no period is not written, since the file stores one."""
    with pytest.raises(ValueError, match="stores a period"):
        replace(clean, period=None).to_hdf5(tmp_path / "no_period.hdf5")


def test_a_file_without_a_stored_hash_raises(train_path: Path, tmp_path: Path):
    """A file without the `content_hash` attribute does not load."""
    path = tmp_path / "without_hash.hdf5"
    _rewrite_hash(train_path, path, stored_hash=None)
    with pytest.raises(ValueError, match="stores no content hash"):
        TimeSeriesDataset.from_hdf5(path)


def test_hash_arrays_is_pinned():
    """`hash_arrays(t, u)` on two small arrays equals the value that
    `hash_trajectories(t, u)` gave at commit `a799c80`, so that the content hash of a
    stored dataset keeps its value."""
    t = np.arange(6, dtype=np.float64).reshape(2, 3)
    u = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    assert (
        hash_arrays(t, u)
        == "e3f373aaf92deca1f669f4c46a6d6475450d1ce2b2ef86099708b68a692b1a4e"
    )


def test_standardization_of_its_own_source(clean: TimeSeriesDataset):
    """The statistics of `u` standardize `u` to zero mean and unit standard deviation
    per coordinate, the inverse returns `u`, and the source is the hash of `u`."""
    standardization = Standardization.compute(clean.u)
    standardized = np.asarray(standardization(jnp.asarray(clean.u)))

    np.testing.assert_allclose(
        np.mean(standardized, axis=(0, 1)), 0.0, atol=TOL["standardized_mean"]
    )
    np.testing.assert_allclose(
        np.var(standardized, axis=(0, 1)), 1.0, atol=TOL["standardized_variance"]
    )
    np.testing.assert_allclose(
        np.asarray(standardization.inverse(jnp.asarray(standardized))),
        clean.u,
        rtol=TOL["standardization_round_trip"],
        atol=TOL["standardization_round_trip"],
    )
    assert standardization.source == hash_arrays(clean.u)


def test_standardization_holds_numpy_arrays():
    """A standardization built from JAX arrays holds float64 NumPy arrays."""
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    standardization = cast(
        Standardization,
        Standardization(
            jnp.asarray([0.0, 1.0, 2.0]), jnp.asarray([1.0, 2.0, 3.0]), source="a" * 64
        ),
    )
    for leaf in (standardization.mean, standardization.scale):
        assert type(leaf) is np.ndarray
        assert leaf.dtype == np.float64


@given(data=st.data())
def test_content_hash_changes_in_the_last_bit(
    clean: TimeSeriesDataset, data: st.DataObject
):
    """Moving one state to the next float64 changes the content hash."""
    index = data.draw(st.integers(min_value=0, max_value=clean.u.size - 1))
    u = clean.u.copy()
    flat = u.reshape(-1)
    flat[index] = np.nextafter(flat[index], np.inf)
    assert replace(clean, u=u).content_hash != clean.content_hash


def _with_next_float(array: np.ndarray, index: int) -> np.ndarray:
    """`array` with entry `index` moved to the next float64."""
    changed = array.copy()
    changed[index] = np.nextafter(changed[index], np.inf)
    return changed


@pytest.mark.parametrize(
    "change",
    [
        "dataset",
        "num_trajectories",
        "noise_level",
        "noise_seed",
        "standardization.mean",
        "standardization.scale",
        "standardization.source",
    ],
)
def test_views_that_differ_in_one_field_have_different_digests(
    clean: TimeSeriesDataset, change: str
):
    """Each field of the view, and each field of its standardization, enters the
    digest."""
    view = training_view(clean, num_trajectories=4)
    standardization = view.standardization
    # The casts are type-level only: ty reads equinox's metaclass as returning
    # `Module`.
    changed = {
        "dataset": lambda: replace(view, dataset=reversed_dataset(clean)),
        "num_trajectories": lambda: replace(view, num_trajectories=5),
        "noise_level": lambda: replace(
            view, noise_level=float(np.nextafter(view.noise_level, np.inf))
        ),
        "noise_seed": lambda: replace(view, noise_seed=1),
        "standardization.mean": lambda: replace(
            view,
            standardization=cast(
                Standardization,
                Standardization(
                    _with_next_float(standardization.mean, 1),
                    standardization.scale,
                    standardization.source,
                ),
            ),
        ),
        "standardization.scale": lambda: replace(
            view,
            standardization=cast(
                Standardization,
                Standardization(
                    standardization.mean,
                    _with_next_float(standardization.scale, 2),
                    standardization.source,
                ),
            ),
        ),
        "standardization.source": lambda: replace(
            view,
            standardization=cast(
                Standardization,
                Standardization(standardization.mean, standardization.scale, "c" * 64),
            ),
        ),
    }[change]()
    assert changed.digest() != view.digest()


def test_the_digest_reads_the_resolved_trajectory_count(clean: TimeSeriesDataset):
    """A view of every trajectory has one digest, whether its count is `None` or the
    number of trajectories of the file."""
    view = training_view(clean)
    assert replace(view, num_trajectories=len(clean)).digest() == view.digest()


def test_a_stored_hash_that_disagrees_with_the_arrays_raises(
    train_path: Path, tmp_path: Path
):
    """A file whose stored hash is not the hash of its arrays does not load."""
    path = tmp_path / "corrupt.hdf5"
    _rewrite_hash(train_path, path, stored_hash="0" * 64)
    with pytest.raises(ValueError, match="content hash"):
        TimeSeriesDataset.from_hdf5(path)
