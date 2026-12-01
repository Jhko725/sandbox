import warnings
from pathlib import Path

import equinox as eqx
import orbax.checkpoint as ocp
from hydra.utils import instantiate
from jaxtyping import PyTree
from omegaconf import OmegaConf

from neighborwatch.models import NeuralODE


def _infer_step(ckpt_dir: Path) -> int:
    """Given a checkpoint directory created by orbax.checkpoint consisting of a
    checkpoint from a single train step, determine and return the corresponding step
    number."""
    ckpt_step_dirs = sorted(
        filter(lambda p: p.is_dir() and p.stem.isnumeric(), ckpt_dir.iterdir())
    )
    if len(ckpt_step_dirs) > 1:
        warnings.warn(
            "Given directory contains checkpoints from multiple steps. "
            "Returning the largest step."
        )
        print(ckpt_step_dirs)
    return int(ckpt_step_dirs[-1].stem)


def load_model(
    loaddir: str | Path,
    step_number: int | None = None,
    options: ocp.CheckpointManagerOptions | None = None,
) -> PyTree:
    """Loads a model from a checkpoint that `training/base.py` writes, whose metadata
    is the Hydra config of the model.

    loaddir: Directory containing the checkpoints
    step_number: Number corresponding to the specific checkpoint
    """
    options = ocp.CheckpointManagerOptions() if options is None else options

    loaddir = Path(loaddir).resolve()
    if step_number is None:
        step_number = _infer_step(loaddir)

    with ocp.CheckpointManager(loaddir, options=options) as mngr_load:
        model_config = mngr_load.metadata().custom_metadata
        model_backbone = instantiate(OmegaConf.create(model_config))

        weights_backbone, rest = eqx.partition(model_backbone, eqx.is_array_like)
        weights_load = mngr_load.restore(
            step_number,
            args=ocp.args.StandardRestore(weights_backbone),
        )
    return eqx.combine(weights_load, rest)


def load_experiment(
    exp_type: str,
    key: int,
    downsample: int,
    train_length: int,
    noise: float,
    rootdir,
) -> NeuralODE:
    loaddir = Path(rootdir) / f"downsample={downsample}/len={train_length}/{exp_type}"
    if exp_type == "neighborhood":
        loaddir = loaddir / "weight=1.0"
    elif exp_type == "proxy_tangent_evolution":
        loaddir = loaddir / "weight=0.001"

    model_paths = list(loaddir.glob(f"*_noise={noise}_key={key}*"))
    if len(model_paths) == 0:
        raise ValueError("No models found with the given conditions")
    elif len(model_paths) > 1:
        raise ValueError("Multiple models found with the given conditions!")
    else:
        return load_model(model_paths[0])
