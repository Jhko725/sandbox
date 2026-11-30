"""The training script's pieces still run together: two steps of each method."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest
from helpers import SOLVER
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from neighborwatch.continuous import Lorenz63
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.utils import generate_ode_dataset
from neighborwatch.training import VanillaTrainer
from omegaconf import DictConfig, OmegaConf


_CONFIGS = Path(__file__).resolve().parents[1] / "scripts" / "training" / "configs"
_METHODS = ["vanilla", "dyslim", "neighborhood", "efficient_neighborhood"]

# The overrides that a dataset of 4 trajectories of 200 points forces on the method
# files, with the reason for each:
# - `batch_size`: 64 in place of 2048, so that two CPU steps take seconds; the
#   efficient method divides it by its 32 neighbors and draws 2 centers.
# - `loader_cache_path`: null, since no cache exists for this dataset; the loader then
#   computes its radii from `r_min_kwargs` and `r_max_kwargs`, which stay as written.
# - `launcher=local`: the SLURM launcher needs a cluster; it changes no method value.
_OVERRIDES = {
    "vanilla": ["method.loader_partial.batch_strategy.batch_size=64"],
    "dyslim": ["method.loader_partial.batch_strategy.batch_size=64"],
    "neighborhood": ["method.loader_partial.batch_strategy.batch_size=64"],
    "efficient_neighborhood": [
        "method.loader_partial.batch_strategy.batch_size=64",
        "method.loader_partial.loader_cache_path=null",
    ],
}


def compose_config(method: str, savedir: Path) -> DictConfig:
    """The training configuration of `method`, from the files under `_CONFIGS`."""
    with initialize_config_dir(config_dir=str(_CONFIGS), version_base=None):
        return compose(
            config_name="config",
            overrides=[
                f"method={method}",
                "launcher=local",
                f"training.savedir={savedir}",
                "training.max_epochs=2",
                "training.wandb_mode=disabled",
                *_OVERRIDES[method],
            ],
        )


@pytest.fixture(scope="module")
def dataset() -> TimeSeriesDataset:
    """Standardized Lorenz63 data: 4 trajectories of 200 points at a step of 0.01."""
    raw = generate_ode_dataset(
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        cast(Lorenz63, Lorenz63()),
        t_burnin=50.0,
        t_span=(0.0, 2.0),
        dt=0.01,
        n_data=4,
        seed=0,
        solver_config=SOLVER["data"],
    )
    standardized, _ = raw.standardize()
    return standardized


@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
def test_two_training_steps_give_a_finite_loss(
    method: str, dataset: TimeSeriesDataset, tmp_path: Path
):
    """The model, the loss and the loader of each method train for two finite steps."""
    cfg = compose_config(method, tmp_path)
    model = instantiate(cfg.model)
    loader = instantiate(cfg.method.loader_partial)(dataset)
    loss_fn = instantiate(cfg.method.loss_fn)
    trainer: VanillaTrainer = instantiate(cfg.training)
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(config, dict)
    _, losses = trainer.train(model, loss_fn, loader, None, config=config)
    assert losses.shape == (2,)
    assert bool(np.all(np.isfinite(losses)))
