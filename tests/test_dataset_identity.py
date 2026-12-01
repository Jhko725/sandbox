"""The identity of a training set: a clean dataset with its content hash, and a view."""

from copy import replace
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from helpers import lorenz63_dataset, TOL
from hypothesis import assume, given, strategies as st
from neighborwatch.data.dataset import Coordinates, TimeSeriesDataset
from neighborwatch.data.identity import apply_view, DatasetView, load_view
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


@given(noise_level=st.floats(min_value=0.0, max_value=1.0), seed=_SEEDS)
def test_noisy_training_set_has_variance_one_plus_noise(
    train_path: Path, noise_level: float, seed: int
):
    """Standardized by clean statistics and then noised at level `p`, each coordinate
    has the standard deviation `sqrt(1 + p**2)`."""
    noisy, view = load_view(
        train_path, num_trajectories=None, noise_level=noise_level, noise_seed=seed
    )
    # The bound treats the clean standardized states x as fixed and only the noise e
    # as random; the noise is independent across points, while x is correlated along
    # each trajectory, which does not matter once x is fixed. Over the N points of one
    # coordinate, x has mean 0 and variance exactly 1, so the sample variance of x + e
    # is 1 + var(e) + 2 cov(x, e) up to a term of order p**2 / N. var(e) has the
    # standard deviation p**2 sqrt(2 / N), and cov(x, e) = mean(x e) has p / sqrt(N);
    # the two are uncorrelated, so the sample variance has the standard deviation
    # p sqrt((2 p**2 + 4) / N) about 1 + p**2.
    num_points = noisy.u.shape[0] * noisy.u.shape[1]
    p = view.noise_level
    sigma = p * np.sqrt((2 * p**2 + 4) / num_points)
    bound = (
        TOL["sampling_sigmas"] * sigma
        + p**2 / num_points
        + TOL["standardized_variance"]
    )
    variance = np.var(noisy.u, axis=(0, 1))
    assert np.all(np.abs(variance - (1 + p**2)) <= bound), (variance, bound)


def test_two_splits_of_one_view_get_different_noise(
    clean: TimeSeriesDataset, train_path: Path, tmp_path: Path
):
    """A second file of the same shape gets noise that differs from the training
    noise under the same view, and the same noise when the view is applied again."""
    # The last trajectory first: another clean array of the same shape.
    other_clean = replace(clean, t=clean.t[::-1].copy(), u=clean.u[::-1].copy())
    other_path = tmp_path / "lorenz63_validation.hdf5"
    other_clean.to_hdf5(other_path)
    train, view = load_view(
        train_path, num_trajectories=None, noise_level=0.1, noise_seed=0
    )
    train_noise = train.u - apply_view(train_path, view).clean.u

    split = apply_view(other_path, view)
    again = apply_view(other_path, view)

    assert split.noisy.u.shape == train.u.shape
    assert not np.allclose(split.noisy.u - split.clean.u, train_noise)
    np.testing.assert_array_equal(again.noisy.u, split.noisy.u)


@given(seed=_SEEDS, other_seed=_SEEDS)
def test_noise_is_fixed_by_its_seed(train_path: Path, seed: int, other_seed: int):
    """The same seed draws the same noise, another seed other noise, and the clean
    split is the standardized file, untouched by the noise."""
    assume(seed != other_seed)
    _, view = load_view(
        train_path, num_trajectories=None, noise_level=0.1, noise_seed=seed
    )
    split = apply_view(train_path, view)
    clean_before = split.clean.u.copy()

    again = apply_view(train_path, view)
    other = apply_view(train_path, replace(view, noise_seed=other_seed))

    np.testing.assert_array_equal(again.noisy.u, split.noisy.u)
    assert not np.array_equal(other.noisy.u, split.noisy.u)
    np.testing.assert_array_equal(split.clean.u, clean_before)
    reloaded = TimeSeriesDataset.from_hdf5(train_path).standardize(view.coordinates)
    np.testing.assert_array_equal(split.clean.u, reloaded.u)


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


def test_to_hdf5_raises_on_what_the_file_cannot_store(
    clean: TimeSeriesDataset, tmp_path: Path
):
    """A dataset whose trajectories have different times, or that has no period, is
    not written."""
    shifted = clean.t.copy()
    shifted[1] += 1.0
    with pytest.raises(ValueError, match="different times"):
        replace(clean, t=shifted).to_hdf5(tmp_path / "shifted.hdf5")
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


def _view() -> DatasetView:
    """A view of three coordinates, with every field set."""
    return DatasetView(
        content_hash="a" * 64,
        num_trajectories=4,
        noise_level=0.1,
        noise_seed=0,
        coordinates=Coordinates(
            mean=np.array([0.0, 1.0, 2.0]),
            scale=np.array([1.0, 2.0, 3.0]),
            source="b" * 64,
        ),
    )


def _with_next_float(array: np.ndarray, index: int) -> np.ndarray:
    """`array` with entry `index` moved to the next float64."""
    changed = array.copy()
    changed[index] = np.nextafter(changed[index], np.inf)
    return changed


@pytest.mark.parametrize(
    "change",
    [
        "content_hash",
        "num_trajectories",
        "noise_level",
        "noise_seed",
        "coordinates.mean",
        "coordinates.scale",
        "coordinates.source",
    ],
)
def test_views_that_differ_in_one_field_have_different_digests(change: str):
    """Each field of the view, and each field of its coordinates, enters the digest."""
    view = _view()
    coordinates = view.coordinates
    changed = {
        "content_hash": lambda: replace(view, content_hash="c" * 64),
        "num_trajectories": lambda: replace(view, num_trajectories=5),
        "noise_level": lambda: replace(
            view, noise_level=float(np.nextafter(view.noise_level, np.inf))
        ),
        "noise_seed": lambda: replace(view, noise_seed=1),
        "coordinates.mean": lambda: replace(
            view,
            coordinates=replace(
                coordinates, mean=_with_next_float(coordinates.mean, 1)
            ),
        ),
        "coordinates.scale": lambda: replace(
            view,
            coordinates=replace(
                coordinates, scale=_with_next_float(coordinates.scale, 2)
            ),
        ),
        "coordinates.source": lambda: replace(
            view, coordinates=replace(coordinates, source="c" * 64)
        ),
    }[change]()
    assert changed.digest() != view.digest()


def test_a_stored_hash_that_disagrees_with_the_arrays_raises(
    train_path: Path, tmp_path: Path
):
    """A file whose stored hash is not the hash of its arrays does not load."""
    path = tmp_path / "corrupt.hdf5"
    _rewrite_hash(train_path, path, stored_hash="0" * 64)
    with pytest.raises(ValueError, match="content hash"):
        TimeSeriesDataset.from_hdf5(path)
