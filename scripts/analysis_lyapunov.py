from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from neighborwatch.analysis.lyapunov import calculate_lyapunov
from neighborwatch.data.dataset import Coordinates, TimeSeriesDataset
from neighborwatch.misc import load_experiment
from omegaconf import DictConfig


@hydra.main(
    config_path="./configs_analysis", config_name="config_lyapunov", version_base=None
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
    u0 = dataset_test.u[:, 0]
    del dataset_test

    lya_true_dict = jnp.load(cfg.data.testpath_lyapunov)
    t = lya_true_dict["t"][::1]

    model = load_experiment(
        cfg.experiment,
        cfg.key,
        cfg.downsample_factor,
        cfg.train_length,
        cfg.noise_std_relative,
        cfg.data.checkpointpath,
    )
    lyapunovs = calculate_lyapunov(model, t, u0, batch_size=5000)

    savedir = Path(cfg.savedir)
    savedir.mkdir(parents=True, exist_ok=True)

    jnp.save(savedir / cfg.savename, np.asarray(lyapunovs))


if __name__ == "__main__":
    main()
