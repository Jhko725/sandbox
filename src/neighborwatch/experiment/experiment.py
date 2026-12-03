# From deep_isochron src/deep_isochron/experiment/run.py at f762816: `Experiment`,
# `load_run` and `load_model` adapted from lines 277-489.
"""The objects of a training run (``Experiment``), and reopening a run (``load_run``,
``load_model``).

``Experiment.from_config`` is the one place where a composed configuration becomes
objects (decision 10.12 of the plan of `runner`): the data, the keys of the run seed,
the model, the neighbor tables, the trainer, the state and the batches. Besides it,
only ``build_logger`` under ``src`` reads a Hydra object. ``Experiment.train`` runs the
steps that remain and records their cost in the run's metadata (decision 10.15 of the
plan of `evaluation`). ``load_run`` and ``load_model`` rebuild a state from the stored
configuration alone, without the data files, and restore a checkpoint into it.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, Literal

import jax
from omegaconf import DictConfig, OmegaConf

from ..data.dataset import TimeSeriesDataset
from ..data.loaders import Batch, NeighborData, SegmentData
from ..data.view import DatasetView
from ..models import AbstractDynamicsModel
from ..neighborhood.selection import load_or_build_table, validation_table
from ..neighborhood.table import NeighborTable
from ..training.checkpoint import Checkpointer
from ..training.cost import peak_memory_bytes
from ..training.evaluation import Evaluator
from ..training.loggers import Logger
from ..training.trainer import Trainer, TrainerState
from .instantiate import instantiate
from .logging import build_logger
from .provenance import run_metadata
from .run import Run
from .seeds import RunKeys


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
    - `table_seconds`: the seconds that `from_config` spent on the two neighbor
        tables, or ``None`` for a method without them.
    - `peak_bytes_after_tables`: the peak device memory (`peak_memory_bytes`) where
        `from_config` has built the neighbor tables, or would have; ``None`` on a
        device without memory statistics.
    """

    run: Run
    trainer: Trainer
    state: TrainerState
    batches: Iterator[Batch]
    evaluator: Evaluator
    table_seconds: float | None
    peak_bytes_after_tables: int | None

    @classmethod
    def from_config(
        cls, cfg: DictConfig, run_dir: str | Path, *, resume: bool = False
    ) -> Experiment:
        """Build the run's objects from `cfg` and create the run in `run_dir`, or with
        `resume` continue the run there from its latest checkpoint.

        The objects are built in this order: the training view of the training file
        (`DatasetView.training`) and the validation view in its standardization and
        noise (`DatasetView.with_dataset`); the keys of ``cfg.seed``; the model, with
        the model key; the neighbor tables when the method has a ``selection`` block,
        the training table read from or stored in the cache beside the training file and
        the validation table built from its radii; the two `SegmentData`; the trainer,
        whose loss is checked against the model and both data records; the run; the
        state, restored with `resume`; the training batches from the state's step; the
        validation batches and their evaluator. ``data.num_trajectories`` limits the
        training view; the validation view holds every trajectory of its file.
        ``jax_enable_x64`` must be on, since a dataset view refuses to standardize
        without it.

        **Arguments:**

        - `cfg`: the composed configuration of ``configs/train.yaml``.
        - `run_dir`: the run directory, Hydra's output directory under
            ``scripts/train.py``.
        - `resume`: whether to continue the run in `run_dir`.

        **Returns:**

        The experiment.

        **Raises:**

        `omegaconf.MissingMandatoryValue` for a value of `cfg` that is still ``???``;
        `ValueError` when the model or the data do not give a term of the loss what it
        needs (`Loss.check`); `FileExistsError` and `FileNotFoundError` as
        `Run.from_config`.
        """
        # A composed configuration resolves to a mapping with string keys; OmegaConf
        # types the result as any container. Type-level only.
        config = cast(
            dict[str, Any],
            OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        )
        train_view = DatasetView.training(
            TimeSeriesDataset.from_hdf5(cfg.data.files.train),
            num_trajectories=cfg.data.num_trajectories,
            noise_level=cfg.data.noise_level,
            noise_seed=cfg.data.noise_seed,
        )
        validation_view = train_view.with_dataset(
            TimeSeriesDataset.from_hdf5(cfg.data.files.validation)
        )
        keys = RunKeys.from_seed(cfg.seed)
        model = instantiate(cfg.model, key=keys.model)
        train_table = validation_table_ = table_cache_key = table_seconds = None
        selection = cfg.method.get("selection")
        if selection is not None:
            settings = instantiate(selection)
            table_start = time.perf_counter()
            train_table = load_or_build_table(
                train_view.noisy,
                train_view,
                settings,
                Path(cfg.data.files.train).parent / NEIGHBOR_TABLE_DIR,
                key=keys.table,
            )
            validation_table_ = validation_table(
                validation_view.noisy, train_table, settings, key=keys.validation_table
            )
            jax.block_until_ready((train_table, validation_table_))
            table_seconds = time.perf_counter() - table_start
            table_cache_key = settings.cache_key(train_view, key=keys.table)
        peak_bytes_after_tables = peak_memory_bytes()
        train_data = _segment_data(cfg, train_view, train_table)
        validation_data = _segment_data(cfg, validation_view, validation_table_)
        trainer = _trainer(cfg)
        trainer.loss.check(model, train_data)
        trainer.loss.check(model, validation_data)
        metadata = run_metadata(config, train_view, validation_view, table_cache_key)
        run = Run.from_config(config, run_dir, metadata, resume=resume)
        state = trainer.init(model)
        if resume:
            state = run.restore(state)
        batches = train_data.training_batches(
            keys.loader, cfg.method.batch_size, start_step=int(state.step)
        )
        evaluator = Evaluator(
            trainer.loss,
            validation_data.validation_batches(
                keys.validation_draws, cfg.training.validation_batch_size
            ),
        )
        return cls(
            run,
            trainer,
            state,
            batches,
            evaluator,
            table_seconds,
            peak_bytes_after_tables,
        )

    def train(
        self, logger: Logger | None = None, *, checkpointer: Checkpointer | None = None
    ) -> TrainerState:
        """Train from the step of `state` to ``training.num_steps``, evaluating every
        ``training.eval_every`` steps, and record the cost of the call.

        The cost goes to ``run.record_cost`` once the training ends: ``from_step``
        and ``to_step``, ``train_call_seconds`` (the time of the whole call to
        ``trainer.train``), `table_seconds`, `peak_bytes_after_tables` and
        ``peak_bytes_at_end`` (`peak_memory_bytes` after the training); `Run` adds
        the time ``at``. A call that raises records nothing.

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
        start = time.perf_counter()
        try:
            state = self.trainer.train(
                self.state,
                self.batches,
                num_steps=training["num_steps"],
                logger=logger,
                checkpointer=(
                    self.run.checkpointer() if checkpointer is None else checkpointer
                ),
                evaluate=self.evaluator,
                eval_every=training["eval_every"],
            )
            self.run.record_cost(
                {
                    "from_step": int(self.state.step),
                    "to_step": int(state.step),
                    "train_call_seconds": time.perf_counter() - start,
                    "table_seconds": self.table_seconds,
                    "peak_bytes_after_tables": self.peak_bytes_after_tables,
                    "peak_bytes_at_end": peak_memory_bytes(),
                }
            )
            return state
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


def _segment_data(
    cfg: DictConfig, view: DatasetView, table: NeighborTable | None
) -> SegmentData:
    """The `SegmentData` of the noisy states of `view`, with the rollout of
    ``training.rollout_steps``, and with `table` and the method's ``num_neighbors``
    and ``loss.neighbor_rollout_steps``, which are null without a table."""
    neighbors = None
    if table is not None:
        neighbors = NeighborData.build(
            view.noisy,
            table,
            cfg.method.num_neighbors,
            cfg.method.loss.neighbor_rollout_steps,
        )
    return SegmentData.build(view.t, view.noisy, cfg.training.rollout_steps, neighbors)


def _trainer(cfg: DictConfig) -> Trainer:
    """The trainer of the ``method.loss`` and ``training.optimizer`` entries."""
    return Trainer(instantiate(cfg.training.optimizer), instantiate(cfg.method.loss))
