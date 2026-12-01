# From deep_isochron src/deep_isochron/experiment/logging.py at f762816.
"""``build_logger``: the run's logger from the ``training`` group of the configuration.

The logger is a ``PrintLogger`` every ``training.print_every`` steps, and a
``WandbLogger`` beside it unless ``training.wandb.mode`` is ``disabled``, both wrapped
in a ``DelayedLogger`` so that the host never waits on the current step. This module is
the one place that calls ``wandb.init``, and it imports wandb only then. The logger
classes live in ``training.loggers``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from ..training.loggers import (
    DelayedLogger,
    Logger,
    MultiLogger,
    PrintLogger,
    WandbLogger,
)


def build_logger(
    cfg: DictConfig, run_dir: Path, *, group: str | None = None
) -> tuple[Logger, Any]:
    """The run's logger and the wandb run that it logs to, if any.

    **Arguments:**

    - `cfg`: the composed configuration; ``training.print_every`` and
        ``training.wandb`` (``mode``, ``project``, ``entity``) are read, and the
        resolved configuration is recorded on the wandb run.
    - `run_dir`: the run directory, wandb's ``dir``.
    - `group`: the wandb group; the script passes the sweep directory's name under a
        multirun.

    **Returns:**

    ``(logger, wandb_run)``, with ``wandb_run`` ``None`` when the mode is
    ``disabled``. The caller finishes the wandb run after closing the logger.
    """
    training = cfg.training
    loggers: list[Logger] = [PrintLogger(every=training.print_every)]
    wandb_run = None
    if training.wandb.mode != "disabled":
        import wandb  # imported only when a run is asked for

        wandb_run = wandb.init(
            mode=training.wandb.mode,
            project=training.wandb.project,
            entity=training.wandb.entity,
            dir=str(run_dir),
            # A composed configuration resolves to a mapping with string keys;
            # OmegaConf types the result as any container. Type-level only.
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
            group=group,
        )
        loggers.append(WandbLogger(wandb_run))
    return DelayedLogger(MultiLogger(*loggers)), wandb_run
