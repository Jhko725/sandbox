"""The trajectories of one dataset as stored in its file, and their content hash.

Also contains utility function to simulate a dataset from a vector field."""

from copy import replace
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import ArrayLike, Float

from ..continuous import AbstractVectorField, solve_ode_batch, SolverConfig
from ..utils.hashing import hash_arrays


@dataclass(frozen=True, eq=False, kw_only=True)
class TimeSeriesDataset:
    """The trajectories of a dynamical system as stored in a file, in the coordinates
    of the system, as NumPy arrays that no JAX transform sees.

    A `DatasetView` turns a dataset into training data: it chooses the trajectories,
    the standardization and the noise.

    **Fields:**

    - `t`: the times of each trajectory.
    - `u`: the states of each trajectory.
    - `period`: the period estimated when the data were generated, or `None` when
        none was.
    - `lyapunovs`: the Lyapunov spectrum estimated when the data were generated, or
        `None` when none was.
    - `content_hash`: `hash_arrays(t, u)`, computed at construction.
    """

    t: Float[np.ndarray, "samples time"]
    u: Float[np.ndarray, "samples time dim"]
    period: float | None
    lyapunovs: Float[np.ndarray, " dim"] | None
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        """Check the shapes and compute the content hash."""
        if self.t.shape != self.u.shape[:2]:
            raise ValueError(
                f"t of shape {self.t.shape} does not match u of shape {self.u.shape}"
            )
        # The one write to a frozen field, at construction.
        object.__setattr__(self, "content_hash", hash_arrays(self.t, self.u))

    @property
    def dt(self) -> float:
        """The time step of the first trajectory, which every trajectory is assumed to
        share."""
        return float(self.t[0, 1] - self.t[0, 0])

    @property
    def trajectory_length(self) -> int:
        """The number of time points of each trajectory."""
        return self.t.shape[1]

    def __len__(self) -> int:
        """The number of trajectories."""
        return self.t.shape[0]

    def __getitem__(
        self, index: int
    ) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, "time dim"]]:
        """The times and the states of trajectory `index`."""
        return self.t[index], self.u[index]

    def downsample(self, downsample_factor: int) -> "TimeSeriesDataset":
        """Every `downsample_factor`-th time point of each trajectory."""
        return replace(
            self, t=self.t[:, ::downsample_factor], u=self.u[:, ::downsample_factor]
        )

    def to_hdf5(self, filepath: str | Path) -> None:
        """Write the dataset to `filepath` in the layout that `from_hdf5` reads.

        The file holds the variable `trajectories` of the dimensions `traj`, `time`
        and `dim`, with the coordinate `time`, the variable `lyapunovs` of the
        dimension `dim`, and the attributes `period` and `content_hash`.

        **Arguments:**

        - `filepath`: the HDF5 file.

        **Raises:**

        `ValueError` when the trajectories have different times, since the file stores
        one time axis, or when the period or the Lyapunov spectrum is `None`, since
        the file stores both.
        """
        if not np.array_equal(self.t, np.broadcast_to(self.t[0], self.t.shape)):
            raise ValueError("the trajectories have different times")
        if self.period is None or self.lyapunovs is None:
            raise ValueError(
                "the file stores a period and a Lyapunov spectrum, and this dataset "
                f"has period={self.period} and lyapunovs={self.lyapunovs}"
            )
        xr.Dataset(
            data_vars={
                "trajectories": xr.DataArray(
                    self.u, dims=["traj", "time", "dim"], coords={"time": self.t[0]}
                ),
                "lyapunovs": (["dim"], self.lyapunovs),
            },
            attrs={"period": float(self.period), "content_hash": self.content_hash},
        ).to_netcdf(filepath, engine="h5netcdf")

    @classmethod
    def from_hdf5(
        cls, filepath: str | Path, time_slice: slice | None = None
    ) -> "TimeSeriesDataset":
        """Load the dataset stored at `filepath` in the layout of `to_hdf5`.

        **Arguments:**

        - `filepath`: the HDF5 file.
        - `time_slice`: the time points to keep, after the hash check; all when `None`.

        **Returns:**

        The dataset.

        **Raises:**

        `ValueError` when the file stores no content hash, or one that differs from the
        hash of its arrays.
        """
        stored = xr.load_dataset(filepath, engine="h5netcdf")
        times = stored.coords["time"].to_numpy()
        u = stored["trajectories"].transpose("traj", "time", "dim").to_numpy()
        dataset = cls(
            t=np.tile(times, (u.shape[0], 1)),
            u=u,
            period=float(stored.attrs["period"]),
            lyapunovs=stored["lyapunovs"].to_numpy(),
        )
        stored_hash = stored.attrs.get("content_hash")
        if stored_hash is None:
            raise ValueError(f"{filepath} stores no content hash")
        if stored_hash != dataset.content_hash:
            raise ValueError(
                f"{filepath} stores the content hash {stored_hash}, but its arrays "
                f"hash to {dataset.content_hash}"
            )
        if time_slice is None:
            return dataset
        return replace(dataset, t=dataset.t[:, time_slice], u=dataset.u[:, time_slice])


def generate_ode_dataset(
    ode: AbstractVectorField,
    t_burnin: float,
    t_span: tuple[float, float],
    dt: float,
    n_data: int | None,
    u0: Float[ArrayLike, "n_data dim"] | None = None,
    *,
    seed: int,
    batch_size: int | None = None,
    solver_config: SolverConfig,
) -> TimeSeriesDataset:
    """Trajectories of `ode`, from initial states that are first run for `t_burnin`
    so that a chaotic system reaches its attractor.

    **Arguments:**

    - `ode`: the vector field.
    - `t_burnin`: the time each initial state is run before the recorded trajectory.
    - `t_span`: the start and the end of the recorded times.
    - `dt`: the step between recorded times.
    - `n_data`: the number of trajectories from standard normal initial states, or
        `None` when `u0` is given.
    - `u0`: the initial states, or `None` when `n_data` is given.
    - `seed`: the seed of the key that draws the standard normal initial states.
    - `batch_size`: the number of trajectories solved at once, according to the
        convention of `jax.lax.map`. 0 indicates full batching (i.e., vmap).
    - `solver_config`: the solver settings.

    **Returns:**

    The dataset in the coordinates of the system, without period or Lyapunov spectrum.
    """
    if (n_data is None) == (u0 is None):
        raise ValueError("Expected exactly one of n_data and u0, the other None")
    if n_data is not None:
        u0 = jax.random.normal(jax.random.key(seed), shape=(n_data, ode.dim))

    u0_burnedin = solve_ode_batch(
        ode,
        jnp.asarray([0, t_burnin]),
        jnp.asarray(u0),
        solver_config,
        batch_size=batch_size,
    )[:, -1]
    t_data = np.asarray(jnp.arange(*t_span, dt))
    u_data = np.asarray(
        solve_ode_batch(
            ode,
            jnp.asarray(t_data),
            u0_burnedin,
            solver_config,
            batch_size=batch_size,
        )
    )
    return TimeSeriesDataset(
        t=np.tile(t_data, (u_data.shape[0], 1)),
        u=u_data,
        period=None,
        lyapunovs=None,
    )
