from collections.abc import Mapping, Sequence
from copy import replace
from pathlib import Path
from typing import cast

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from hydra.core.hydra_config import HydraConfig
from neighborwatch.analysis import period_from_average_power_spectrum
from neighborwatch.analysis.lyapunov import calculate_lyapunov
from neighborwatch.continuous import AbstractVectorField, solve_ode_batch, SolverConfig
from neighborwatch.data.dataset import (
    generate_ode_dataset,
    LyapunovSettings,
    TimeSeriesDataset,
)
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


def generate_datasets(
    ode: AbstractVectorField,
    num_trajectories: Mapping[str, int],
    *,
    key: int,
    solver_config: SolverConfig,
    init_mean: float | Sequence[float],
    init_std: float,
    burnin_time: float,
    period_t_max: float,
    period_dt: float,
    period_smoothing: int,
    lyapunov_t_max: float,
    lyapunov_dt: float,
    num_periods: int,
    pts_per_period: int,
    batch_size: int,
) -> dict[str, TimeSeriesDataset]:
    """Trajectories of `ode` for each split, with the period and the Lyapunov spectrum
    that the stored files carry.

    The initial states of the split at position `i` of `num_trajectories` are drawn
    with the key `jax.random.fold_in(jax.random.key(key), i)` from a normal of mean
    `init_mean` and standard deviation `init_std`, then run for `burnin_time` so that
    they reach the attractor. The period is estimated once, from the split named
    `train`, and sets the times of every split. The Lyapunov spectrum of a split is the
    mean over its initial states of `calculate_lyapunov`. Each dataset records the
    span, the step and the tolerances of that estimate as `lyapunov_settings`.

    **Arguments:**

    - `ode`: the vector field.
    - `num_trajectories`: the number of trajectories of each split, by split name.
    - `key`: the seed of the key that draws the initial states.
    - `solver_config`: the solver settings of the burn-in, the period estimation, the
        trajectories and the Lyapunov spectrum.
    - `init_mean`, `init_std`: the mean and the standard deviation of the initial
        states before the burn-in.
    - `burnin_time`: the time each initial state is run before it is used.
    - `period_t_max`, `period_dt`: the span and the step of the trajectories from
        which the period is estimated.
    - `period_smoothing`: the smoothing of `period_from_average_power_spectrum`.
    - `lyapunov_t_max`, `lyapunov_dt`: the span and the step of the Lyapunov
        estimate.
    - `num_periods`: the length of each trajectory, in periods.
    - `pts_per_period`: the number of time points in one period.
    - `batch_size`: the number of solves run at once, by the convention of
        `jax.lax.map`. The content hash of a dataset depends on it.

    **Returns:**

    The dataset of each split, by split name.

    **Raises:**

    `ValueError` when `num_trajectories` has no split named `train`.
    """
    if "train" not in num_trajectories:
        raise ValueError(
            "the period is estimated on the split named 'train', and the splits are "
            f"{list(num_trajectories)}"
        )
    seed_key = jax.random.key(key)
    u0s = {}
    for i, (split, num_trajs) in enumerate(num_trajectories.items()):
        u0 = jax.random.normal(jax.random.fold_in(seed_key, i), (num_trajs, ode.dim))
        u0 = u0 * jnp.asarray(init_std) + jnp.asarray(init_mean)
        u0s[split] = solve_ode_batch(
            ode,
            jnp.asarray([0, burnin_time]),
            u0,
            solver_config,
            batch_size=batch_size,
        )[:, -1]

    t_period = jnp.arange(0, period_t_max, period_dt)
    u_period = solve_ode_batch(
        ode, t_period, u0s["train"], solver_config, batch_size=batch_size
    )
    period = period_from_average_power_spectrum(
        t_period, u_period, smoothing=period_smoothing
    )
    t_data = jnp.arange(0, num_periods * period, period / pts_per_period)
    t_lyapunov = jnp.arange(0, lyapunov_t_max, lyapunov_dt)
    # `rtol` and `atol` are floats for the adaptive controller that the Lyapunov solve
    # needs; the cast is type-level only.
    lyapunov_settings = LyapunovSettings(
        t_max=lyapunov_t_max,
        dt=lyapunov_dt,
        rtol=cast(float, solver_config.rtol),
        atol=cast(float, solver_config.atol),
    )

    datasets = {}
    for split, u0 in u0s.items():
        dataset = generate_ode_dataset(
            ode, t_data, u0, solver_config, batch_size=batch_size
        )
        lyapunovs = calculate_lyapunov(
            ode, t_lyapunov, u0, solver_config, batch_size=batch_size
        )
        datasets[split] = replace(
            dataset,
            period=float(period),
            lyapunovs=np.asarray(lyapunovs),
            lyapunov_settings=lyapunov_settings,
        )
    return datasets


@hydra.main(config_path="./configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    system_name = hydra_cfg.runtime.choices["system"]
    system_name = system_name.rstrip(".yaml")
    if cfg.gpu_id != "auto":
        jax.config.update("jax_default_device", jax.devices("gpu")[cfg.gpu_id])

    datasets = generate_datasets(
        hydra.utils.instantiate(cfg.system.ode),
        dict(cfg.num_trajectories),
        key=cfg.key,
        solver_config=SolverConfig(
            rtol=cfg.system.rtol, atol=cfg.system.atol, max_steps=None
        ),
        init_mean=cfg.system.init_mean,
        init_std=cfg.system.init_std,
        burnin_time=cfg.system.burnin_time,
        period_t_max=cfg.system.period_estimation.t_max,
        period_dt=cfg.system.period_estimation.dt,
        period_smoothing=cfg.system.period_estimation.smoothing,
        lyapunov_t_max=cfg.system.lyapunov_estimation.t_max,
        lyapunov_dt=cfg.system.lyapunov_estimation.dt,
        num_periods=cfg.num_periods,
        pts_per_period=cfg.pts_per_period,
        batch_size=cfg.batch_size,
    )
    savedir = Path(cfg.savedir)
    for split, dataset in datasets.items():
        dataset.to_hdf5(savedir / f"{system_name}_{split}.hdf5")


if __name__ == "__main__":
    main()
