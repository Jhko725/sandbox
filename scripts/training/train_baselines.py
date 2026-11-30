from pathlib import Path

import hydra
import jax
from neighborwatch.data.identity import apply_view, load_view
from neighborwatch.losses import Loss
from neighborwatch.neighborhood.cache import load_or_build_table, validation_table
from neighborwatch.training.vanilla import VanillaTrainer
from omegaconf import DictConfig, OmegaConf


jax.config.update("jax_enable_x64", True)


@hydra.main(config_path="./configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    # Manually select gpu to run on
    if cfg.gpu_id != "auto":
        jax.config.update("jax_default_device", jax.devices("gpu")[cfg.gpu_id])

    model = hydra.utils.instantiate(cfg.model)
    dataset_train, view = load_view(
        cfg.data.dataset.loadpath.train,
        num_trajectories=None,
        noise_level=cfg.data.noise_std_relative,
        noise_seed=cfg.data.noise_seed,
    )
    dataset_valid = apply_view(cfg.data.dataset.loadpath.validation, view).noisy

    # One key per use, all from the seed of the model's key.
    key_table, key_validation_table, key_loader = jax.random.split(
        jax.random.key(cfg.model.key.seed), 3
    )
    loader_partial = hydra.utils.instantiate(cfg.method.loader_partial)
    if "selection" in cfg.method:
        settings = hydra.utils.instantiate(cfg.method.selection)
        cache_dir = Path(cfg.data.dataset.loadpath.train).parent / "neighbor_tables"
        table_train = load_or_build_table(
            dataset_train.u, view, settings, cache_dir, key=key_table
        )
        table_valid = validation_table(
            dataset_valid.u, table_train, settings, key=key_validation_table
        )
        loader_train = loader_partial(dataset_train, neighbor_table=table_train)
        loader_valid = loader_partial(dataset_valid, neighbor_table=table_valid)
    else:
        loader_train = loader_partial(dataset_train)
        loader_valid = loader_partial(dataset_valid)

    trainer: VanillaTrainer = hydra.utils.instantiate(cfg.training)
    trainer.savedir = trainer.savedir / cfg.method.subsavedir
    config_dict = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    loss_fn: Loss = hydra.utils.instantiate(cfg.method.loss_fn)
    # Fail before training, naming the term, when the model or a loader does not
    # give a term what it needs.
    loss_fn.check(model, loader_train)
    loss_fn.check(model, loader_valid)

    model, _ = trainer.train(
        model, loss_fn, loader_train, loader_valid, key=key_loader, config=config_dict
    )


if __name__ == "__main__":
    main()
