"""The evaluation of a run directory: the settings file, `evaluate_run`, and the file
``evaluation.nc``.

The settings file builds each of its metrics under its own name, and an unknown name
raises. After a 4-step run of the vanilla method on Lorenz63 data files of 4
trajectories and 200 points, with a short long run: `evaluate_run` returns the six
default scalars, finite, at the best step, with the test view's digest and the time of
each rollout and of the true long run; the file is written, a second write raises, and
`read_evaluation` reads the same dataset back. A training file changed after the run
makes `evaluate_run` raise on the digest, and the metric `jacobian_error` alone is
evaluated without a rollout and written with an empty dimension of rollouts.
"""

import math
import shutil
from copy import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from helpers import (
    CONFIGS,
    small_train_config,
    training_view,
    write_lorenz63_files,
)
from neighborwatch.continuous import SolverConfig
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.evaluation import (
    AbstractMetric,
    evaluate_run,
    EvaluationReference,
    EvaluationSettings,
    metric as metric_module,
    read_evaluation,
    write_evaluation,
)
from neighborwatch.experiment.experiment import Experiment
from neighborwatch.experiment.run import Run
from neighborwatch.training.loggers import ListLogger
from omegaconf import OmegaConf


_SETTINGS_FILE = CONFIGS / "evaluate.yaml"
# The six default metrics of decision 10.14 of the plan of `evaluation`, written out
# here as the oracle of the settings file's list.
_DEFAULT = {
    "valid_prediction_time",
    "sinkhorn",
    "kl_divergence",
    "lyapunov_error",
    "jacobian_error",
    "vector_field_error",
}
# A long run of 1 Lyapunov time at the step 0.01 of the test files: 112 times, of which
# the second half of 4 trajectories pools 224 states, enough for two samples of 100.
_SHORT_LONG_RUN = {"lyapunov_times": 1.0, "num_samples": 100, "discard_fraction": 0.5}


def test_the_settings_file_builds_each_metric_under_its_name():
    """Every name of `default` is a metric of the file, the six of the plan; each
    entry builds a metric of its own name; and the reference solver is a
    `SolverConfig` with a bound on its steps, which reverse-mode differentiation of a
    solve needs."""
    settings = EvaluationSettings.from_yaml(_SETTINGS_FILE)
    assert set(settings.default) == _DEFAULT
    assert set(settings.default) <= set(settings.metrics)
    assert len(settings.metrics) == 10
    for name in settings.metrics:
        metric = settings.metric(name)
        assert isinstance(metric, AbstractMetric)
        assert metric.name == name
    solver = settings.solver()
    assert isinstance(solver, SolverConfig)
    assert solver.max_steps is not None


def test_an_unknown_metric_name_raises():
    """`EvaluationSettings.metric` of a name without an entry raises `ValueError`."""
    settings = EvaluationSettings.from_yaml(_SETTINGS_FILE)
    with pytest.raises(ValueError, match="no_such_metric"):
        settings.metric("no_such_metric")


@pytest.fixture(scope="module")
def data_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The train, validation and test files of `write_lorenz63_files`."""
    return write_lorenz63_files(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="module")
def trained_run(
    data_files: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, int]:
    """The directory of a 4-step run of the vanilla method, and the step of its lowest
    logged validation trajectory loss."""
    run_dir = tmp_path_factory.mktemp("runs") / "vanilla"
    logger = ListLogger()
    Experiment.from_config(small_train_config("vanilla", data_files), run_dir).train(
        logger
    )
    validation = {
        step: metrics["val/trajectory_loss"]
        for step, metrics in logger.records
        if "val/trajectory_loss" in metrics
    }
    return run_dir, min(validation, key=validation.__getitem__)


def _short_settings() -> EvaluationSettings:
    """The settings file with the long run of `_SHORT_LONG_RUN`."""
    return replace(
        EvaluationSettings.from_yaml(_SETTINGS_FILE), long_run=_SHORT_LONG_RUN
    )


@pytest.mark.slow
def test_a_run_is_evaluated_written_and_read_back(
    trained_run: tuple[Path, int], data_files: dict[str, Path]
):
    """The six default scalars are finite; the attributes hold the best step, the
    time of the true long run, and the content hash and digest of the test view; both
    rollouts are timed; the file is written once, a second write
    raises, and the file reads back as the dataset written."""
    run_dir, best = trained_run
    result = evaluate_run(run_dir, _short_settings())

    assert set(result["metric"].values) == _DEFAULT
    for name in _DEFAULT:
        assert result[name].ndim == 0
        assert math.isfinite(float(result[name]))
    assert result.attrs["step"] == best
    assert result.attrs["reference_long_run_seconds"] >= 0
    assert list(result["rollout"].values) == ["forecast", "long_run"]
    assert all(result["rollout_seconds"].values >= 0)
    test_dataset = TimeSeriesDataset.from_hdf5(data_files["test"])
    test_view = training_view(TimeSeriesDataset.from_hdf5(data_files["train"]))
    assert result.attrs["test_content_hash"] == test_dataset.content_hash
    assert (
        result.attrs["test_view_digest"]
        == test_view.with_dataset(test_dataset).digest()
    )

    path = write_evaluation(result, run_dir)
    assert path == run_dir / "evaluation.nc"
    with pytest.raises(FileExistsError):
        write_evaluation(result, run_dir)
    xr.testing.assert_identical(read_evaluation(run_dir), result)
    write_evaluation(result, run_dir, overwrite=True)


@pytest.mark.slow
def test_a_changed_training_file_raises_on_the_digest(
    trained_run: tuple[Path, int], data_files: dict[str, Path], tmp_path: Path
):
    """A copy of the run whose training file has since been replaced by another
    dataset raises `ValueError` on the digest of the training view."""
    run_dir, _ = trained_run
    copied = tmp_path / "run"
    copied.mkdir()
    for name in (Run.CONFIG_FILE, Run.METADATA_FILE):
        shutil.copy(run_dir / name, copied / name)
    changed_train = tmp_path / "lorenz63_train.hdf5"
    shutil.copy(data_files["validation"], changed_train)
    cfg = OmegaConf.load(copied / Run.CONFIG_FILE)
    cfg.data.files.train = str(changed_train)
    OmegaConf.save(cfg, copied / Run.CONFIG_FILE)
    with pytest.raises(ValueError, match="digest"):
        evaluate_run(copied, _short_settings())


@pytest.mark.slow
def test_the_jacobian_error_alone_solves_no_rollout(
    trained_run: tuple[Path, int], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """With the metric `jacobian_error` alone, one finite scalar is computed while the
    forecast, the model's long run and the true long run all raise if called; no
    rollout or true long run is timed, and the empty dimension of rollouts survives
    the file."""

    def _no_solve(*args: object, **kwargs: object) -> None:
        """Fail the test: a rollout was solved."""
        raise AssertionError("a rollout was solved")

    monkeypatch.setattr(metric_module, "forecast", _no_solve)
    monkeypatch.setattr(metric_module, "long_run", _no_solve)
    monkeypatch.setattr(EvaluationReference, "with_long_run", _no_solve)
    run_dir, _ = trained_run
    result = evaluate_run(run_dir, _short_settings(), metric_names=["jacobian_error"])
    assert list(result["metric"].values) == ["jacobian_error"]
    assert "reference_long_run_seconds" not in result.attrs
    assert result.sizes["rollout"] == 0
    write_evaluation(result, tmp_path)
    xr.testing.assert_identical(read_evaluation(tmp_path), result)
    assert np.isfinite(float(result["jacobian_error"]))
