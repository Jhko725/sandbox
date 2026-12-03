"""Train one run from the configuration tree ``configs/``.

    uv run python scripts/train.py method=efficient_neighborhood data=lorenz63 seed=1
    uv run python scripts/train.py method=vanilla resume=true training.num_steps=8000
    uv run python scripts/train.py -m seed=0,1,2     # one SLURM job per seed

Hydra owns the run directory, ``results/<data>/noise=<level>/<method>/<tag>/seed=<k>``
(``configs/train.yaml``), and the run's configuration, metadata and checkpoints land
there. A directory that already holds a run is refused unless ``resume=true``; a
variant of a run gets another ``tag``. Under a multirun the wandb group is the name of
the sweep directory. The data files must exist: ``scripts/data_generation`` writes
them.
"""

import logging
from pathlib import Path

import hydra
import jax
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from neighborwatch.experiment.logging import build_logger
from neighborwatch.experiment.run import Experiment
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train the run of `cfg` in Hydra's output directory."""
    # Hydra sets the root logger to INFO, which lets the absl messages of Orbax and JAX
    # through; the run's own output is its PrintLogger.
    for name in ("absl", "jax", "orbax"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # Select the GPU before the first array exists, as train_baselines.py did.
    if cfg.gpu_id != "auto":
        jax.config.update("jax_default_device", jax.devices("gpu")[cfg.gpu_id])
    hydra_config = HydraConfig.get()
    run_dir = Path(hydra_config.runtime.output_dir)
    group = (
        Path(hydra_config.sweep.dir).name
        if hydra_config.mode == RunMode.MULTIRUN
        else None
    )
    experiment = Experiment.from_config(cfg, run_dir, resume=cfg.resume)
    # The script builds the logger itself to pass the wandb group, and so finishes
    # the wandb run itself.
    logger, wandb_run = build_logger(cfg, run_dir, group=group)
    try:
        experiment.train(logger)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
