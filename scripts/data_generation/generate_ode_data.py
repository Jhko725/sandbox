from functools import partial
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from hydra.core.hydra_config import HydraConfig
from jaxtyping import Array, Float
from neighborwatch.analysis import lyapunov_gr, period_from_average_power_spectrum
from neighborwatch.continuous import solve_ode, SolverConfig
from neighborwatch.data.dataset import hash_trajectories
from omegaconf import DictConfig


jax.config.update("jax_enable_x64", True)


def to_xarray(
    ts: Float[Array, " time"],
    us: Float[Array, "traj time dim"],
    lyapunovs: Float[Array, " dim"],
    period: Float[Array, ""],
) -> xr.Dataset:
    # The content hash is of the arrays that TimeSeriesDataset.from_hdf5 reads back:
    # the times repeated for each trajectory, and the states.
    times = np.tile(np.asarray(ts), (us.shape[0], 1))
    content_hash = hash_trajectories(times, np.asarray(us))
    trajectories = xr.DataArray(
        data=us, dims=["traj", "time", "dim"], coords={"time": ts}
    )
    dataset = xr.Dataset(
        data_vars={
            "trajectories": trajectories,
            "lyapunovs": (["dim"], lyapunovs),
        },
        attrs={"period": float(period), "content_hash": content_hash},
    )
    return dataset


@hydra.main(config_path="./configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    system_name = hydra_cfg.runtime.choices["system"]
    system_name = system_name.rstrip(".yaml")
    if cfg.gpu_id != "auto":
        jax.config.update("jax_default_device", jax.devices("gpu")[cfg.gpu_id])

    ode = hydra.utils.instantiate(cfg.system.ode)

    @partial(eqx.filter_vmap, in_axes=(None, 0))
    def solve_ode_batch(
        _ts: Float[Array, " T"], _u0: Float[Array, "B D"]
    ) -> Float[Array, "B T D"]:
        return solve_ode(
            ode,
            _ts,
            _u0,
            SolverConfig(rtol=cfg.system.rtol, atol=cfg.system.atol, max_steps=None),
        )

    def get_on_attractor_points(
        _key, num_points: int
    ) -> Float[Array, "{num_points} {ode.dim}"]:
        # Sample off-attractor initial points from an isotropic gaussian
        u0_ = jax.random.normal(_key, shape=(num_points, ode.dim))
        u0_ = u0_ * jnp.asarray(cfg.system.init_std) + jnp.asarray(cfg.system.init_mean)
        return solve_ode_batch(jnp.asarray([0, cfg.system.burnin_time]), u0_)[:, -1]

    def estimate_lyapunov_spectrum(
        _ts: Float[Array, " T_lya"], _u0: Float[Array, "B D"]
    ) -> Float[Array, " D"]:
        lyas: Float[Array, "B T_lya D"] = eqx.filter_vmap(
            lambda _u0: lyapunov_gr(
                ode,
                _u0,
                _ts,
                SolverConfig(rtol=cfg.system.rtol, atol=cfg.system.atol),
            )[0]
        )(u0)
        return jnp.mean(lyas[:, -1], axis=0)

    key = jax.random.key(cfg.key)

    for i, (dataset_type, num_trajs) in enumerate(cfg.num_trajectories.items()):
        key_data = jax.random.fold_in(key, i)

        # Generate initial conditions on the attractor
        u0 = get_on_attractor_points(key_data, num_trajs)

        # Estimate period by generating & analyzing an initial batch of trajectories
        print("Estimating period...")
        ts = jnp.arange(
            0, cfg.system.period_estimation.t_max, cfg.system.period_estimation.dt
        )
        us = solve_ode_batch(ts, u0)
        period = period_from_average_power_spectrum(
            ts, us, smoothing=cfg.system.period_estimation.smoothing
        )
        print(f"Period estimated: {period=}")

        # Perform actual trajectory generation
        print("Generating trajectories...")
        t_data = jnp.arange(0, cfg.num_periods * period, period / cfg.pts_per_period)
        u_data = solve_ode_batch(t_data, u0)
        print("Trajectories generated!")

        # Additionally, estimate the Lyapunov exponents
        print("Estimating Lyapunov spectrum...")
        t_lya = jnp.arange(
            0, cfg.system.lyapunov_estimation.t_max, cfg.system.lyapunov_estimation.dt
        )
        lyapunovs = estimate_lyapunov_spectrum(t_lya, u0)
        print("Spectrum estimated!")

        dataset: xr.Dataset = to_xarray(t_data, u_data, lyapunovs, period)

        savedir = Path(cfg.savedir)
        filename = f"{system_name}_{dataset_type}.hdf5"

        dataset.to_netcdf(savedir / filename, engine="h5netcdf")


if __name__ == "__main__":
    main()
