from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from neighborwatch.data.dataset import Coordinates, TimeSeriesDataset
from neighborwatch.metrics import sinkhorn
from neighborwatch.misc import load_experiment, predict_batch
from omegaconf import DictConfig


@hydra.main(
    config_path="./configs_analysis", config_name="config_sinkhorn", version_base=None
)
def main(cfg: DictConfig) -> None:
    jax.config.update("jax_enable_x64", True)

    # Noise relative to each split's own standard deviation, then the statistics of
    # the noisy training set: the order of the submission, kept until `runner`.
    dataset_train = TimeSeriesDataset.from_hdf5(cfg.data.trainpath).downsample(
        cfg.downsample_factor
    )
    dataset_train = dataset_train.add_noise(
        cfg.noise_std_relative * np.std(dataset_train.u, axis=(0, 1)), seed=0
    )
    coordinates = Coordinates.of(dataset_train)

    dataset_test = TimeSeriesDataset.from_hdf5(cfg.data.testpath)
    dataset_test = dataset_test.add_noise(
        cfg.noise_std_relative * np.std(dataset_test.u, axis=(0, 1)), seed=0
    ).standardize(coordinates)
    idx_long = np.asarray([1, 10, 100, 1000, 10000]) - 1
    t_long = dataset_test.t[0, idx_long]
    u_long_batch = dataset_test.u[:, idx_long]
    del dataset_test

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
