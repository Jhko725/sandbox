from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.view import DatasetView
from neighborwatch.io import load_experiment
from neighborwatch.metrics import sinkhorn
from neighborwatch.transforms import Standardization
from omegaconf import DictConfig


@eqx.filter_jit
def predict_batch(model, t, u0_batch, *, batch_size: int | None):
    def _predict(u0_):
        return model.predict(t[:1], u0_[None], t)

    return jax.lax.map(_predict, u0_batch, batch_size=batch_size)


@hydra.main(
    config_path="./configs_analysis", config_name="config_sinkhorn", version_base=None
)
def main(cfg: DictConfig) -> None:
    jax.config.update("jax_enable_x64", True)

    # The statistics of the clean training set, then noise in the standardized
    # coordinates, as in train_baselines.py; the noise seed is the 0 of the
    # submission.
    dataset_train = TimeSeriesDataset.from_hdf5(cfg.data.trainpath).downsample(
        cfg.downsample_factor
    )
    view_train = DatasetView(
        dataset=dataset_train,
        standardization=Standardization.compute(dataset_train.u),
        num_trajectories=None,
        noise_level=cfg.noise_std_relative,
        noise_seed=0,
    )
    view_test = DatasetView(
        dataset=TimeSeriesDataset.from_hdf5(cfg.data.testpath),
        standardization=view_train.standardization,
        num_trajectories=None,
        noise_level=cfg.noise_std_relative,
        noise_seed=0,
    )
    idx_long = np.asarray([1, 10, 100, 1000, 10000]) - 1
    t_long = view_test.t[idx_long]
    u_long_batch = view_test.noisy[:, idx_long]
    del view_test

    model = load_experiment(
        cfg.experiment,
        cfg.key,
        cfg.downsample_factor,
        cfg.train_length,
        cfg.noise_std_relative,
        cfg.data.checkpointpath,
    )

    u_long_pred = predict_batch(model, t_long, u_long_batch[:, 0], batch_size=5000)
    metric = []
    for i in range(1, len(idx_long)):
        metric.append(sinkhorn(u_long_batch[:, i], u_long_pred[:, i]))

    savedir = Path(cfg.savedir)
    savedir.mkdir(parents=True, exist_ok=True)

    jnp.save(savedir / cfg.savename, np.asarray(metric))


if __name__ == "__main__":
    main()
