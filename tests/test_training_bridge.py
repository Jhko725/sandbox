"""The training script's pieces still run together: two steps of each method, and the
batch of the efficient method against vanilla's."""

from pathlib import Path
from typing import cast

import jax
import numpy as np
import pytest
from helpers import SOLVER
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from neighborwatch.continuous import Lorenz63
from neighborwatch.data.dataset import Coordinates, TimeSeriesDataset
from neighborwatch.data.utils import generate_ode_dataset
from neighborwatch.losses import Loss
from neighborwatch.neighborhood.selection import build_neighbor_table
from neighborwatch.training import VanillaTrainer
from omegaconf import DictConfig, OmegaConf


_CONFIGS = Path(__file__).resolve().parents[1] / "scripts" / "training" / "configs"
_METHODS = ["vanilla", "dyslim", "neighborhood", "efficient_neighborhood"]

# The overrides that a dataset of 4 trajectories of 200 points forces on the method
# files, with the reason for each:
# - `batch_size`: 64 in place of 2048, so that two CPU steps take seconds; for the
#   efficient method, 2 centers in place of 64, so that its 2 x 31 neighbor solves cost
#   what they did before its batch was written out.
# - `launcher=local`: the SLURM launcher needs a cluster; it changes no method value.
# The `selection` blocks stay as written: on this dataset they give about 37% of the
# centers enough eligible neighbors, which is enough for a finite neighborhood loss.
_OVERRIDES = {
    "vanilla": ["method.loader_partial.batch_strategy.batch_size=64"],
    "dyslim": ["method.loader_partial.batch_strategy.batch_size=64"],
    "neighborhood": ["method.loader_partial.batch_strategy.batch_size=64"],
    "efficient_neighborhood": ["method.loader_partial.batch_strategy.batch_size=2"],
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
    return raw.standardize(Coordinates.of(raw))


@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
def test_two_training_steps_give_a_finite_loss(
    method: str, dataset: TimeSeriesDataset, tmp_path: Path
):
    """The loss of each method is a `Loss` whose check passes on the method's model and
    loader, and the three train for two finite steps."""
    cfg = compose_config(method, tmp_path)
    model = instantiate(cfg.model)
    key_table, key_loader = jax.random.split(jax.random.key(cfg.model.key.seed))
    loader_partial = instantiate(cfg.method.loader_partial)
    if "selection" in cfg.method:
        settings = instantiate(cfg.method.selection)
        table = build_neighbor_table(dataset.u, settings, key=key_table)
        loader = loader_partial(dataset, neighbor_table=table)
    else:
        loader = loader_partial(dataset)
    loss_fn = instantiate(cfg.method.loss_fn)
    assert isinstance(loss_fn, Loss)
    loss_fn.check(model, loader)
    trainer: VanillaTrainer = instantiate(cfg.training)
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(config, dict)
    _, losses = trainer.train(
        model, loss_fn, loader, None, key=key_loader, config=config
    )
    assert losses.shape == (2,)
    assert bool(np.all(np.isfinite(losses)))


def test_efficient_batch_matches_vanilla():
    """The efficient method solves as many trajectories per step as vanilla: its
    centers times one more than its neighbors, as the method files are written."""
    efficient = OmegaConf.load(_CONFIGS / "method" / "efficient_neighborhood.yaml")
    vanilla = OmegaConf.load(_CONFIGS / "method" / "vanilla.yaml")
    centers = efficient.loader_partial.batch_strategy.batch_size
    neighbors = efficient.loader_partial.num_neighbors
    assert centers * (neighbors + 1) == vanilla.loader_partial.batch_strategy.batch_size
