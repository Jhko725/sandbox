from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from neighborwatch.analysis.lyapunov import calculate_lyapunov
from neighborwatch.continuous import SolverConfig
from neighborwatch.data.dataset import TimeSeriesDataset
from neighborwatch.data.view import DatasetView
from neighborwatch.misc import load_experiment
from neighborwatch.transforms import Standardization
from omegaconf import DictConfig


@hydra.main(
    config_path="./configs_analysis", config_name="config_lyapunov", version_base=None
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
    u0 = view_test.noisy[:, 0]
    del view_test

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
    # The tolerances of scripts/data_generation/configs/system, so that the spectrum
    # of the model is computed at the settings of the stored spectrum of the system.
    solver_config = SolverConfig(rtol=1e-8, atol=1e-10, max_steps=None)
    lyapunovs = calculate_lyapunov(model, t, u0, solver_config, batch_size=5000)

    savedir = Path(cfg.savedir)
    savedir.mkdir(parents=True, exist_ok=True)

    jnp.save(savedir / cfg.savename, np.asarray(lyapunovs))


if __name__ == "__main__":
    main()
