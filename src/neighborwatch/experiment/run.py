# From deep_isochron src/deep_isochron/experiment/run.py at f762816: `Run` from lines
# 72-245, and `Experiment`, `load_run`, `load_model` and `_git_state` adapted from lines
# 277-489 and from src/deep_isochron/utils/provenance.py.
"""A training run: its directory (``Run``), its objects (``Experiment``), and reopening
it (``load_run``, ``load_model``).

``Run`` is the run directory as an object: ``config.yaml``, ``metadata.json`` and
``checkpoints/`` under one path, and the only place that spells out this layout. Hydra
creates the directory before the run starts, so a run exists once the directory holds
its configuration or its checkpoints. ``Run.from_config`` refuses a directory that
already holds a run; continuing one is the explicit ``resume=True``, which records the
changes of the configuration in the metadata. ``Run.open`` reads a run back, and
``run.checkpointer()`` is the ``OrbaxCheckpointer`` of the run, which keeps the best
checkpoint by ``val/trajectory_loss`` and the latest one. ``restore`` reads the latest,
a given or the best step.

``Experiment.from_config`` is the one place where a composed configuration becomes
objects (decision 10.12 of the plan of `runner`): the data, the keys of the run seed,
the model, the neighbor tables, the trainer, the state and the batches. Nothing else
under ``src`` reads a Hydra object. ``Experiment.train`` runs the steps that remain.
``load_run`` and ``load_model`` rebuild a state from the stored configuration alone,
without the data files, and restore a checkpoint into it.

``Run`` holds the resolved configuration as plain Python, not a Hydra object:
``Experiment.from_config`` resolves it before it creates the run.
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, ClassVar, Literal, TypeVar

import equinox as eqx
from omegaconf import DictConfig, OmegaConf

from ..data.dataset import TimeSeriesDataset
from ..data.loaders import Batch, SegmentData, training_batches, validation_batches
from ..data.view import DatasetView
from ..models import AbstractDynamicsModel
from ..neighborhood.selection import (
    load_or_build_table,
    SelectionSettings,
    validation_table,
)
from ..neighborhood.table import NeighborTable
from ..training.checkpoint import Checkpointer, OrbaxCheckpointer
from ..training.evaluation import Evaluator
from ..training.loggers import Logger
from ..training.trainer import Trainer, TrainerState
from ..transforms import Standardization
from .instantiate import instantiate
from .logging import build_logger
from .seeds import RunKeys


S = TypeVar("S", bound=eqx.Module)


@dataclass(frozen=True)
class Run:
    """A run directory.

    **Attributes:**

    - `dir`: the path. Under it, ``config.yaml`` is the resolved configuration,
        ``metadata.json`` the metadata, and ``checkpoints/`` the Orbax directory,
        which carries the metadata as its ``custom_metadata``.
    - `cfg`: the resolved configuration, plain Python.
    - `metadata`: the metadata, which the experiment layer computes; with a resume,
        the record ``resumed`` of the configuration changes is added.
    """

    dir: Path
    cfg: dict[str, Any]
    metadata: dict[str, Any]

    CONFIG_FILE: ClassVar[str] = "config.yaml"
    METADATA_FILE: ClassVar[str] = "metadata.json"
    CHECKPOINT_DIR: ClassVar[str] = "checkpoints"

    @property
    def checkpoint_dir(self) -> Path:
        """``dir/checkpoints``."""
        return self.dir / self.CHECKPOINT_DIR

    @staticmethod
    def exists(run_dir: str | Path) -> bool:
        """Whether `run_dir` holds a run: its configuration file or its checkpoints.

        A directory that merely exists is not a run, since Hydra creates it, with
        ``.hydra/``, before the run starts."""
        d = Path(run_dir)
        return (d / Run.CONFIG_FILE).exists() or (d / Run.CHECKPOINT_DIR).exists()

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        run_dir: str | Path,
        metadata: Mapping[str, Any],
        *,
        resume: bool = False,
    ) -> Run:
        """Start a run in `run_dir`, or with `resume` continue the run there.

        The configuration and the metadata are written either way. With `resume`,
        `cfg` may differ from the stored configuration: the differences go into
        ``metadata["resumed"]``, with the history of earlier resumes, and
        ``config.yaml`` is rewritten.

        **Arguments:**

        - `cfg`: the resolved configuration, plain Python.
        - `run_dir`: the run directory, which may exist without holding a run.
        - `metadata`: the metadata to record.
        - `resume`: whether to continue the run in `run_dir`.

        **Returns:**

        The run.

        **Raises:**

        `FileExistsError` when `run_dir` holds a run and `resume` is false;
        `FileNotFoundError` with `resume` when `run_dir` holds no run or no
        checkpoint to continue from.
        """
        if resume:
            return cls._resume(cfg, run_dir, metadata)
        d = Path(run_dir)
        if cls.exists(d):
            raise FileExistsError(
                f"{d} already holds a run. Continue it with resume=True, or choose "
                "another directory, such as another tag."
            )
        d.mkdir(parents=True, exist_ok=True)
        run = cls(d, dict(cfg), dict(metadata))
        run._write()
        return run

    @classmethod
    def _resume(
        cls, cfg: Mapping[str, Any], run_dir: str | Path, metadata: Mapping[str, Any]
    ) -> Run:
        """The run in `run_dir` continued with `cfg`, with the resume record and its
        history added to the metadata."""
        previous = cls.open(run_dir)
        step = previous.latest_step()
        if step is None:
            raise FileNotFoundError(f"no checkpoint to resume under {previous.dir}")
        changes = _config_changes(previous.cfg, dict(cfg))
        earlier = previous.metadata.get("resumed", {}).get("history", [])
        meta = {
            **metadata,
            "resumed": {
                "from_step": step,
                "config_changes": changes,
                "history": [*earlier, {"from_step": step, "config_changes": changes}],
            },
        }
        run = cls(previous.dir, dict(cfg), meta)
        run._write()
        return run

    @classmethod
    def open(cls, run_dir: str | Path) -> Run:
        """Read the run in `run_dir` back.

        **Raises:**

        `FileNotFoundError` when `run_dir` holds no configuration file."""
        d = Path(run_dir)
        if not (d / cls.CONFIG_FILE).exists():
            raise FileNotFoundError(f"no run under {d}: no {cls.CONFIG_FILE}")
        cfg = OmegaConf.to_container(OmegaConf.load(d / cls.CONFIG_FILE))
        if not isinstance(cfg, dict):
            raise ValueError(f"{d / cls.CONFIG_FILE} does not hold a mapping")
        metadata: dict[str, Any] = {}
        if (d / cls.METADATA_FILE).exists():
            metadata = json.loads((d / cls.METADATA_FILE).read_text())
        return cls(d, {str(k): v for k, v in cfg.items()}, metadata)

    def _write(self) -> None:
        """Write ``config.yaml`` and ``metadata.json``."""
        (self.dir / self.CONFIG_FILE).write_text(
            OmegaConf.to_yaml(OmegaConf.create(self.cfg))
        )
        (self.dir / self.METADATA_FILE).write_text(
            json.dumps(self.metadata, indent=2, default=str)
        )

    def checkpointer(self) -> OrbaxCheckpointer:
        """The ``OrbaxCheckpointer`` in ``checkpoints/``, carrying this run's metadata.

        It selects on ``val/trajectory_loss`` and keeps the best checkpoint and the
        latest. It writes every state that it is offered, since the trainer offers a
        state at each evaluation only. The caller closes it."""
        return OrbaxCheckpointer(self.checkpoint_dir, custom_metadata=self.metadata)

    def latest_step(self) -> int | None:
        """The most recent checkpointed step, or ``None`` when there is none yet."""
        if not self.checkpoint_dir.exists():
            return None
        with OrbaxCheckpointer(self.checkpoint_dir) as checkpointer:
            return checkpointer.latest_step

    def restore(self, template: S, step: int | Literal["best"] | None = None) -> S:
        """The checkpointed state at `step`, in the structure of `template`.

        **Arguments:**

        - `template`: a state of the structure that was saved; its static parts are
            kept.
        - `step`: the step; the latest when ``None``, and with ``"best"`` the step of
            the lowest ``val/trajectory_loss``, which
            ``OrbaxCheckpointer.best_step`` reads from the stored metrics.

        **Returns:**

        The restored state.

        **Raises:**

        `FileNotFoundError` when the run holds no checkpoint; `ValueError` for a
        string other than ``"best"``.
        """
        if isinstance(step, str) and step != "best":
            raise ValueError(f"step must be an integer, None or 'best', got {step!r}")
        if self.latest_step() is None:
            raise FileNotFoundError(f"no checkpoint under {self.checkpoint_dir}")
        with OrbaxCheckpointer(self.checkpoint_dir) as checkpointer:
            if step == "best":
                step = checkpointer.best_step()
            return checkpointer.restore(template, step)


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """`d` with nested keys joined by dots."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _config_changes(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> dict[str, list[Any]]:
    """``{dotted.key: [old, new]}`` for every leaf that differs between `old` and
    `new`, with a missing leaf as ``None``."""
    a, b = _flatten(old), _flatten(new)
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}


VERSIONED_PACKAGES = ("jax", "equinox", "diffrax", "optax", "orbax-checkpoint")
"""The packages whose installed versions the run's metadata records."""
NEIGHBOR_TABLE_DIR = "neighbor_tables"
"""The cache directory of the neighbor tables, beside the training file."""


@dataclass(frozen=True)
class Experiment:
    """The objects of one training run, built from its configuration in one place.

    `from_config` builds them, and `train` runs the steps that remain to
    ``training.num_steps``. A notebook may instead call ``trainer.train`` itself with
    the same state, batches and evaluator. `batches` is an iterator, which a run
    consumes, so `train` runs once per `Experiment`.

    **Attributes:**

    - `run`: the run directory.
    - `trainer`: the trainer of the method's loss and the optimizer.
    - `state`: the state at step 0, or the restored state of a resumed run.
    - `batches`: the training batches from the step of `state` on.
    - `evaluator`: the validation metrics on the fixed validation batches.
    """

    run: Run
    trainer: Trainer
    state: TrainerState
    batches: Iterator[Batch]
    evaluator: Evaluator

    @classmethod
    def from_config(
        cls, cfg: DictConfig, run_dir: str | Path, *, resume: bool = False
    ) -> Experiment:
        """Build the run's objects from `cfg` and create the run in `run_dir`, or with
        `resume` continue the run there from its latest checkpoint.

        The objects are built in this order: the training and the validation view of
        the two data files, both in the standardization of the training states; the
        keys of ``cfg.seed``; the model, with the model key; the neighbor tables when
        the method has a ``selection`` block, the training table cached beside the
        training file; the two `SegmentData`; the trainer, whose loss is checked
        against the model and both data records; the run; the state, restored with
        `resume`; the training batches from the state's step; the validation batches
        and their evaluator. ``data.num_trajectories`` limits the training view; the
        validation view holds every trajectory of its file. ``jax_enable_x64`` must be
        on, since a dataset view refuses to standardize without it.

        **Arguments:**

        - `cfg`: the composed configuration of ``configs/train.yaml``.
        - `run_dir`: the run directory, Hydra's output directory under
            ``scripts/train.py``.
        - `resume`: whether to continue the run in `run_dir`.

        **Returns:**

        The experiment.

        **Raises:**

        `ValueError` when the training view is not the source of its statistics, or
        when the model or the data do not give a term of the loss what it needs
        (`Loss.check`); `FileExistsError` and `FileNotFoundError` as
        `Run.from_config`.
        """
        config = _resolved(cfg)
        train_view, validation_view = _views(cfg.data)
        keys = RunKeys.from_seed(cfg.seed)
        model = instantiate(cfg.model, key=keys.model)
        selection = cfg.method.get("selection")
        settings = None if selection is None else instantiate(selection)
        train_table, validation_table_ = (
            (None, None)
            if settings is None
            else _neighbor_tables(
                Path(cfg.data.files.train).parent / NEIGHBOR_TABLE_DIR,
                settings,
                train_view,
                validation_view,
                keys,
            )
        )
        train_data = _segment_data(cfg, train_view, train_table)
        validation_data = _segment_data(cfg, validation_view, validation_table_)
        trainer = _trainer(cfg)
        trainer.loss.check(model, train_data)
        trainer.loss.check(model, validation_data)
        metadata = _metadata(
            config,
            train_view,
            validation_view,
            None
            if settings is None
            else settings.cache_key(train_view, key=keys.table),
        )
        run = Run.from_config(config, run_dir, metadata, resume=resume)
        state = trainer.init(model)
        if resume:
            state = run.restore(state)
        batches = training_batches(
            train_data, keys.loader, cfg.method.batch_size, start_step=int(state.step)
        )
        evaluator = Evaluator(
            trainer.loss,
            validation_batches(
                validation_data,
                keys.validation_draws,
                cfg.training.validation_batch_size,
            ),
        )
        return cls(run, trainer, state, batches, evaluator)

    def train(
        self, logger: Logger | None = None, *, checkpointer: Checkpointer | None = None
    ) -> TrainerState:
        """Run ``training.num_steps`` minus the step of `state`, evaluating every
        ``training.eval_every`` steps.

        **Arguments:**

        - `logger`: the logger; when ``None``, the logger of `build_logger` from the
            run's configuration, whose wandb run, if any, is finished afterward.
        - `checkpointer`: the checkpointer; ``run.checkpointer()`` when ``None``,
            which selects on ``val/trajectory_loss`` and keeps the best and the latest
            step.

        **Returns:**

        The final state.
        """
        training = self.run.cfg["training"]
        wandb_run = None
        if logger is None:
            logger, wandb_run = build_logger(
                OmegaConf.create(self.run.cfg), self.run.dir
            )
        try:
            return self.trainer.train(
                self.state,
                self.batches,
                num_steps=training["num_steps"] - int(self.state.step),
                logger=logger,
                checkpointer=(
                    self.run.checkpointer() if checkpointer is None else checkpointer
                ),
                evaluate=self.evaluator,
                eval_every=training["eval_every"],
            )
        finally:
            if wandb_run is not None:
                wandb_run.finish()


def load_run(
    run_dir: str | Path, step: int | Literal["best"] | None = None
) -> TrainerState:
    """The state of the run in `run_dir` at `step`.

    The template of the state is rebuilt from the stored configuration alone: the model
    of the ``model`` group, initialized with the model key of the run seed, and the
    trainer of the ``method.loss`` and ``training.optimizer`` entries, which give the
    structure of the optimizer state. No data file is read. ``jax_enable_x64`` must be
    on, as it was when the run trained.

    **Arguments:**

    - `run_dir`: the run directory.
    - `step`: the latest step when ``None``, a step, or ``"best"``, the step of the
        lowest ``val/trajectory_loss`` (`Run.restore`).

    **Returns:**

    The restored state.

    **Raises:**

    `FileNotFoundError` when `run_dir` holds no run or no checkpoint.
    """
    run = Run.open(run_dir)
    cfg = OmegaConf.create(run.cfg)
    model = instantiate(cfg.model, key=RunKeys.from_seed(cfg.seed).model)
    return run.restore(_trainer(cfg).init(model), step)


def load_model(
    run_dir: str | Path, step: int | Literal["best"] | None = None
) -> AbstractDynamicsModel:
    """The model of the run in `run_dir` at `step`, with the arguments of `load_run`."""
    return load_run(run_dir, step).model


def _resolved(cfg: DictConfig) -> dict[str, Any]:
    """`cfg` as plain Python with every interpolation resolved.

    **Raises:**

    `omegaconf.MissingMandatoryValue` for a value that is still ``???``."""
    # A composed configuration resolves to a mapping with string keys; OmegaConf types
    # the result as any container. Type-level only.
    return cast(
        dict[str, Any],
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    )


def _views(data: DictConfig) -> tuple[DatasetView, DatasetView]:
    """The training and the validation view of the ``data`` group, as
    ``scripts/training/train_baselines.py`` built them at ``787ef77``.

    The standardization is computed from the unstandardized states of the training
    trajectories that the view uses, and the validation view takes it.

    **Raises:**

    `ValueError` when the training view is not the source of its statistics."""
    train_file = TimeSeriesDataset.from_hdf5(data.files.train)
    validation_file = TimeSeriesDataset.from_hdf5(data.files.validation)
    train_view = DatasetView(
        dataset=train_file,
        standardization=Standardization.compute(train_file.u[: data.num_trajectories]),
        num_trajectories=data.num_trajectories,
        noise_level=data.noise_level,
        noise_seed=data.noise_seed,
    )
    if not train_view.is_statistics_source:
        raise ValueError("The training view is not the source of its statistics.")
    validation_view = DatasetView(
        dataset=validation_file,
        standardization=train_view.standardization,
        num_trajectories=None,
        noise_level=data.noise_level,
        noise_seed=data.noise_seed,
    )
    return train_view, validation_view


def _neighbor_tables(
    cache_dir: Path,
    settings: SelectionSettings,
    train_view: DatasetView,
    validation_view: DatasetView,
    keys: RunKeys,
) -> tuple[NeighborTable, NeighborTable]:
    """The neighbor tables of the training and the validation data: the first read
    from `cache_dir` or built and stored there, with the key ``keys.table``; the second
    built from the radii of the first, with the key ``keys.validation_table``."""
    train_table = load_or_build_table(
        train_view.noisy, train_view, settings, cache_dir, key=keys.table
    )
    return train_table, validation_table(
        validation_view.noisy, train_table, settings, key=keys.validation_table
    )


def _segment_data(
    cfg: DictConfig, view: DatasetView, table: NeighborTable | None
) -> SegmentData:
    """The `SegmentData` of the noisy states of `view`, with the rollout of
    ``training.rollout_steps``, and with `table` and the method's ``num_neighbors``
    and ``loss.neighbor_rollout_steps``, which are null without a table."""
    return SegmentData.build(
        view.t,
        view.noisy,
        cfg.training.rollout_steps,
        neighbor_table=table,
        num_neighbors=cfg.method.num_neighbors,
        neighbor_rollout_steps=cfg.method.loss.neighbor_rollout_steps,
    )


def _trainer(cfg: DictConfig) -> Trainer:
    """The trainer of the ``method.loss`` and ``training.optimizer`` entries."""
    return Trainer(instantiate(cfg.training.optimizer), instantiate(cfg.method.loss))


def _metadata(
    config: Mapping[str, Any],
    train_view: DatasetView,
    validation_view: DatasetView,
    table_cache_key: str | None,
) -> dict[str, Any]:
    """The run's metadata: the resolved configuration, the run seed and the noise seed,
    the content hash and the view digest of both data sets, the cache key of the
    training table or ``None``, the git state, and the versions of
    `VERSIONED_PACKAGES`."""
    return {
        "config": dict(config),
        "seed": config["seed"],
        "noise_seed": config["data"]["noise_seed"],
        "data": {
            name: {
                "content_hash": view.dataset.content_hash,
                "view_digest": view.digest(),
            }
            for name, view in (("train", train_view), ("validation", validation_view))
        },
        "neighbor_table": table_cache_key,
        "git": _git_state(),
        "versions": {
            package: importlib.metadata.version(package)
            for package in VERSIONED_PACKAGES
        },
    }


def _git_state() -> dict[str, Any]:
    """``{"commit": sha, "dirty": bool}`` of the checkout that this package is imported
    from, not of the working directory; both ``None`` outside a checkout or without
    git. Untracked files count as dirty."""
    here = Path(__file__).resolve().parent
    try:
        commit = _git(here, "rev-parse", "HEAD")
        status = _git(here, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def _git(directory: Path, *arguments: str) -> str:
    """The output of ``git -C directory *arguments``, stripped.

    **Raises:**

    `OSError` without git, and `subprocess.CalledProcessError` when the command
    fails."""
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
