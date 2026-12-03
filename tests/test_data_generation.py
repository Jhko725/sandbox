"""The generation script's datasets: one period for every split, a Lyapunov spectrum
for each, the same content hashes from the same settings, and a round trip through
the file."""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from helpers import SOLVER
from neighborwatch.continuous import Lorenz63
from neighborwatch.data.dataset import LyapunovSettings, TimeSeriesDataset


pytestmark = pytest.mark.slow

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "data_generation"
    / "generate_ode_data.py"
)


def load_script() -> ModuleType:
    """The generation script as a module, loaded by path because `scripts/` is not a
    package."""
    spec = importlib.util.spec_from_file_location("generate_ode_data", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(num_trajectories: dict[str, int]) -> dict[str, TimeSeriesDataset]:
    """Lorenz63 datasets of 3 trajectories per split over short spans, at the
    tolerances of the Lorenz63 system configuration."""
    return load_script().generate_datasets(
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        cast(Lorenz63, Lorenz63()),
        num_trajectories,
        key=0,
        solver_config=SOLVER["data"],
        init_mean=0.0,
        init_std=1.0,
        burnin_time=5.0,
        # The span of lorenz63.yaml: over 20 time units the power spectrum of 3
        # trajectories has no peak, and the period estimate fails.
        period_t_max=50.0,
        period_dt=0.02,
        period_smoothing=10,
        lyapunov_t_max=4.0,
        lyapunov_dt=0.2,
        num_periods=2,
        pts_per_period=20,
        batch_size=0,
    )


_SPLITS = {"train": 3, "validation": 3, "test": 3}


@pytest.fixture(scope="module")
def datasets() -> dict[str, TimeSeriesDataset]:
    """The datasets of the three splits."""
    return generate(_SPLITS)


def test_splits_share_one_period_and_one_sampling_interval(
    datasets: dict[str, TimeSeriesDataset],
):
    """The period of the training split sets the times of every split."""
    assert set(datasets) == set(_SPLITS)
    assert len({dataset.period for dataset in datasets.values()}) == 1
    assert len({dataset.dt for dataset in datasets.values()}) == 1


def test_each_split_has_a_lyapunov_spectrum_of_the_system_dimension(
    datasets: dict[str, TimeSeriesDataset],
):
    """Each dataset carries a finite spectrum of three exponents for Lorenz63."""
    for dataset in datasets.values():
        assert dataset.lyapunovs is not None
        assert dataset.lyapunovs.shape == (3,)
        assert np.all(np.isfinite(dataset.lyapunovs))


def test_each_split_records_the_lyapunov_settings_of_its_arguments(
    datasets: dict[str, TimeSeriesDataset],
):
    """The settings are the span and the step passed in and the tolerances of
    `SOLVER["data"]`."""
    expected = LyapunovSettings(t_max=4.0, dt=0.2, rtol=1e-8, atol=1e-10)
    for dataset in datasets.values():
        assert dataset.lyapunov_settings == expected


def test_same_settings_give_the_same_content_hashes(
    datasets: dict[str, TimeSeriesDataset],
):
    """A second call with the same settings draws and solves the same trajectories."""
    again = generate(_SPLITS)
    assert {split: d.content_hash for split, d in again.items()} == {
        split: d.content_hash for split, d in datasets.items()
    }


def test_a_dataset_survives_the_file(
    datasets: dict[str, TimeSeriesDataset], tmp_path: Path
):
    """`from_hdf5` reads back the arrays, the period and the spectrum `to_hdf5`
    wrote."""
    dataset = datasets["train"]
    dataset.to_hdf5(tmp_path / "train.hdf5")
    loaded = TimeSeriesDataset.from_hdf5(tmp_path / "train.hdf5")
    assert loaded.content_hash == dataset.content_hash
    assert loaded.period == dataset.period
    assert loaded.lyapunov_settings == dataset.lyapunov_settings
    assert dataset.lyapunovs is not None and loaded.lyapunovs is not None
    np.testing.assert_array_equal(loaded.lyapunovs, dataset.lyapunovs)


def test_settings_without_a_training_split_raise():
    """The period has no split to be estimated on."""
    with pytest.raises(ValueError, match="'train'"):
        generate({"validation": 3, "test": 3})
