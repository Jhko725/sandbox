"""The evaluation of a run directory: `EvaluationSettings`, read from
``configs/evaluate.yaml``; `evaluate_run`, which evaluates the model of a run against
its clean test view; and `write_evaluation` and `read_evaluation`, which store the
result as ``<run_dir>/evaluation.nc``.

``scripts/evaluate.py`` calls these functions for each run directory that it is given
(decisions 10.2, 10.6 and 10.14 of the plan of `evaluation`).
"""

import dataclasses
import inspect
import json
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Literal

import jax
import xarray as xr
from hydra.utils import get_class
from jaxtyping import PRNGKeyArray
from omegaconf import OmegaConf

from ..continuous import SolverConfig
from ..data.dataset import TimeSeriesDataset
from ..data.view import DatasetView
from ..experiment.experiment import load_model
from ..experiment.instantiate import instantiate, TARGET
from ..experiment.provenance import git_state
from ..experiment.run import Run
from ..training.checkpoint import OrbaxCheckpointer
from .metric import AbstractMetric, evaluate_model
from .reference import EvaluationReference, LongRunSettings


EVALUATION_FILE = "evaluation.nc"
"""The name of the file of an evaluation in its run directory (assumption C8 of the plan
of `evaluation`)."""

# The keys of the entry `long_run`: the fields of `LongRunSettings` except its seed.
_LONG_RUN_KEYS = frozenset({"lyapunov_times", "num_samples", "discard_fraction"})


@dataclass(frozen=True, kw_only=True)
class EvaluationSettings:
    """The settings of an evaluation, as ``configs/evaluate.yaml`` gives them.

    The settings stay out of tracing and hold plain Python, so that they are written to
    the attributes of an evaluation as JSON (`to_json`). A metric entry is the mapping
    that `experiment.instantiate` takes, without the key of a metric that draws random
    numbers: `metric` adds it.

    **Fields:**

    - `step`: the step evaluated by default: an integer, ``"best"`` for the step of the
        lowest ``val/trajectory_loss``, or ``None`` for the latest step.
    - `seed`: the seed of the key of every draw of an evaluation: the long run's draws
        and the key of each metric that takes a `key` argument.
    - `batch_size`: the number of trajectories solved at once, by the convention of
        `jax.lax.map`.
    - `reference_solver`: the entry of the `SolverConfig` of every solve of the true
        system.
    - `long_run`: ``lyapunov_times``, ``num_samples`` and ``discard_fraction`` of the
        `LongRunSettings`, whose seed is `seed`.
    - `metrics`: the entry of each metric, under the metric's `name`.
    - `default`: the names of the metrics evaluated when none are chosen.
    """

    step: int | Literal["best"] | None
    seed: int
    batch_size: int | None
    reference_solver: dict[str, Any]
    long_run: dict[str, Any]
    metrics: dict[str, dict[str, Any]]
    default: tuple[str, ...]

    def __post_init__(self) -> None:
        """**Raises:**

        `ValueError` when `step` is a string other than ``"best"``, when `long_run`
        does not hold exactly its three keys, or when a name of `default` has no
        entry in `metrics`.
        """
        if isinstance(self.step, str) and self.step != "best":
            raise ValueError(
                f"step must be an integer, null or 'best', got {self.step}"
            )
        if set(self.long_run) != _LONG_RUN_KEYS:
            raise ValueError(
                f"long_run must hold {sorted(_LONG_RUN_KEYS)}, got "
                f"{sorted(self.long_run)}"
            )
        unknown = [name for name in self.default if name not in self.metrics]
        if unknown:
            raise ValueError(f"default names metrics without an entry: {unknown}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EvaluationSettings":
        """The settings of the YAML file at `path`, with OmegaConf's interpolations
        resolved.

        **Raises:**

        `TypeError` when a key of the class is missing or the file holds another, and
        `ValueError` as the class raises.
        """
        loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} does not hold a mapping")
        entries = {str(k): v for k, v in loaded.items()}
        if "default" in entries:
            entries["default"] = tuple(entries["default"])
        return cls(**entries)

    def to_json(self) -> str:
        """The settings as a JSON string."""
        return json.dumps(dataclasses.asdict(self))

    def solver(self) -> SolverConfig:
        """The `SolverConfig` of `reference_solver`."""
        return instantiate(self.reference_solver)

    def long_run_settings(self) -> LongRunSettings:
        """The `LongRunSettings` of `long_run`, with `seed` as its seed."""
        return LongRunSettings(**self.long_run, seed=self.seed)

    def metric(self, name: str) -> AbstractMetric:
        """The metric of the entry `name`, with the key `metric_key(seed, name)` when
        its class takes a `key` argument.

        **Raises:**

        `ValueError` when `metrics` has no entry `name`, or when the entry builds
        something other than a metric of that name.
        """
        if name not in self.metrics:
            raise ValueError(
                f"No metric {name!r}; the metrics are {sorted(self.metrics)}"
            )
        entry = self.metrics[name]
        parameters = inspect.signature(get_class(entry[TARGET])).parameters
        overrides = {"key": metric_key(self.seed, name)} if "key" in parameters else {}
        metric = instantiate(entry, **overrides)
        if not isinstance(metric, AbstractMetric) or metric.name != name:
            raise ValueError(f"The entry {name!r} builds {metric!r}")
        return metric


def metric_key(seed: int, name: str) -> PRNGKeyArray:
    """The key of the metric `name`: the key of `seed` folded with the CRC-32 checksum
    of the name.

    The checksum depends on the name alone, so a metric gets the same key whichever
    other metrics are evaluated with it, and the order of the settings file does not
    matter.
    """
    return jax.random.fold_in(jax.random.key(seed), zlib.crc32(name.encode()))


def evaluate_run(
    run_dir: str | Path,
    settings: EvaluationSettings,
    *,
    metric_names: Sequence[str] | None = None,
    step: int | Literal["best"] | None = None,
) -> xr.Dataset:
    """The metrics of the model of the run in `run_dir` against its clean test view.

    The training view is rebuilt from the run's configuration as
    `Experiment.from_config` builds it, and its digest is checked against the one in
    the run's metadata. The test view is the test file in the training view's
    standardization and noise (`DatasetView.with_dataset`), and every metric reads its
    clean states (decision 10.2 of the plan of `evaluation`). The reference holds the
    true system of ``data.system``, solved with `settings.solver()`, and its long run
    when a chosen metric needs one. The model is loaded at the step resolved as
    `Run.restore` resolves it.

    **Arguments:**

    - `run_dir`: the run directory.
    - `settings`: the settings of the evaluation.
    - `metric_names`: the names of the metrics; `settings.default` when ``None``.
    - `step`: the step of the model; `settings.step` when ``None``.

    **Returns:**

    The dataset of `evaluate_model`, with the attributes `step`, the step loaded;
    `run_dir`; `test_content_hash` and `test_view_digest`, of the test data; `git`,
    the git state of this package as JSON; `evaluated_at`, the time in UTC;
    `settings`, the settings as JSON; and, when the long run is built,
    `reference_long_run_seconds`, the time of `EvaluationReference.with_long_run`
    measured with `time.perf_counter`, compilation included.

    **Raises:**

    `ValueError` when the digest of the rebuilt training view differs from the stored
    one, for an unknown metric name, and as `evaluate_model` raises;
    `FileNotFoundError` when the run holds no checkpoint.
    """
    run = Run.open(run_dir)
    names = settings.default if metric_names is None else tuple(metric_names)
    metrics = [settings.metric(name) for name in names]
    data = run.cfg["data"]
    train_view = DatasetView.training(
        TimeSeriesDataset.from_hdf5(data["files"]["train"]),
        num_trajectories=data["num_trajectories"],
        noise_level=data["noise_level"],
        noise_seed=data["noise_seed"],
    )
    stored_digest = run.metadata["data"]["train"]["view_digest"]
    if train_view.digest() != stored_digest:
        raise ValueError(
            f"The training view of {data['files']['train']} has the digest "
            f"{train_view.digest()}, and the run {run.dir} was trained on "
            f"{stored_digest}"
        )
    test_view = train_view.with_dataset(
        TimeSeriesDataset.from_hdf5(data["files"]["test"])
    )
    loaded_step = _resolve_step(run, settings.step if step is None else step)
    model = load_model(run.dir, loaded_step)
    reference = EvaluationReference.build(
        test_view, instantiate(data["system"]), settings.solver()
    )
    reference_long_run_seconds = None
    if any(metric.needs_long_run for metric in metrics):
        start = time.perf_counter()
        reference = reference.with_long_run(
            settings.long_run_settings(), batch_size=settings.batch_size
        )
        reference_long_run_seconds = time.perf_counter() - start
    result = evaluate_model(model, reference, metrics, batch_size=settings.batch_size)
    if reference_long_run_seconds is not None:
        result.attrs["reference_long_run_seconds"] = reference_long_run_seconds
    result.attrs.update(
        {
            "step": loaded_step,
            "run_dir": str(run.dir),
            "test_content_hash": test_view.dataset.content_hash,
            "test_view_digest": test_view.digest(),
            "git": json.dumps(git_state()),
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings.to_json(),
        }
    )
    return result


def _resolve_step(run: Run, step: int | Literal["best"] | None) -> int:
    """The integer step that `run.restore(template, step)` restores: `step` itself,
    the step of the lowest ``val/trajectory_loss`` for ``"best"``, or the latest step
    for ``None``.

    **Raises:**

    `FileNotFoundError` when the run holds no checkpoint.
    """
    latest = run.latest_step()
    if latest is None:
        raise FileNotFoundError(f"no checkpoint under {run.checkpoint_dir}")
    if step == "best":
        with OrbaxCheckpointer(run.checkpoint_dir) as checkpointer:
            best = checkpointer.best_step()
        if best is None:
            raise FileNotFoundError(f"no checkpoint under {run.checkpoint_dir}")
        return best
    return latest if step is None else step


def evaluation_path(run_dir: str | Path, *, overwrite: bool = False) -> Path:
    """The path of the evaluation of the run in `run_dir`, ``<run_dir>/evaluation.nc``,
    to be written.

    **Raises:**

    `FileExistsError` when the file exists and `overwrite` is false.
    """
    path = Path(run_dir) / EVALUATION_FILE
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite to replace it")
    return path


def write_evaluation(
    dataset: xr.Dataset, run_dir: str | Path, *, overwrite: bool = False
) -> Path:
    """Write `dataset` to ``<run_dir>/evaluation.nc`` with the engine ``h5netcdf``.

    **Returns:**

    The path written.

    **Raises:**

    `FileExistsError` as `evaluation_path` raises.
    """
    path = evaluation_path(run_dir, overwrite=overwrite)
    dataset.to_netcdf(path, engine="h5netcdf")
    return path


def read_evaluation(run_dir: str | Path) -> xr.Dataset:
    """The evaluation stored in ``<run_dir>/evaluation.nc``, loaded into memory, with
    the file closed so that it can be overwritten."""
    with xr.open_dataset(Path(run_dir) / EVALUATION_FILE, engine="h5netcdf") as stored:
        return stored.load()
