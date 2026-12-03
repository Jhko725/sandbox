"""The trajectories of one dataset as stored in its file, their content hash, and
`generate_ode_dataset`, which simulates a dataset from a vector field."""

from copy import replace
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import ArrayLike, Float

from ..continuous import AbstractVectorField, solve_ode_batch, SolverConfig
from ..utils.hashing import hash_arrays


@dataclass(frozen=True)
class LyapunovSettings:
    """The span, the step and the tolerances with which a Lyapunov spectrum was
    computed, so that the spectrum of a model can be computed alike.

    **Fields:**

    - `t_max`: the span of the estimate.
    - `dt`: the step of the estimate.
    - `rtol`, `atol`: the relative and the absolute tolerance of the solves.
    """

    t_max: float
    dt: float
    rtol: float
    atol: float


_LYAPUNOV_ATTRIBUTES = (
    "lyapunov_t_max",
    "lyapunov_dt",
    "lyapunov_rtol",
    "lyapunov_atol",
)


@dataclass(frozen=True, eq=False, kw_only=True)
class TimeSeriesDataset:
    """The trajectories of a dynamical system as stored in a file, in the coordinates
    of the system, as NumPy arrays that no JAX transform sees.

    A `DatasetView` turns a dataset into training data: it chooses the trajectories,
    the standardization and the noise.

    The trajectories share one time axis. `len(dataset)` is the number of
    trajectories and `dataset[index]` is one of them, so the class is a map-style
    dataset in the sense of grain and PyTorch. The dataset holds read-only views of
    `t` and `u`, so that no write through it invalidates the content hash.

    **Fields:**

    - `t`: the times, which every trajectory shares.
    - `u`: the states of each trajectory.
    - `period`: the period estimated when the data were generated, or `None` when
        none was.
    - `lyapunovs`: the Lyapunov spectrum estimated when the data were generated, or
        `None` when none was.
    - `lyapunov_settings`: the settings with which `lyapunovs` was computed, `None`
        when `lyapunovs` is `None`.
    - `content_hash`: `hash_arrays(t, u)`, computed at construction.
    """

    t: Float[np.ndarray, " time"]
    u: Float[np.ndarray, "samples time dim"]
    period: float | None
    lyapunovs: Float[np.ndarray, " dim"] | None
    lyapunov_settings: LyapunovSettings | None
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        """Check the shapes, make the arrays read-only and compute the content
        hash."""
        if self.t.shape != self.u.shape[1:2]:
            raise ValueError(
                f"t of shape {self.t.shape} does not match u of shape {self.u.shape}"
            )
        # The writes to frozen fields, at construction. A view leaves the write flag
        # of the caller's array as it was.
        for name in ("t", "u"):
            array = getattr(self, name).view()
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "content_hash", hash_arrays(self.t, self.u))

    @property
    def dt(self) -> float:
        """The step between the first two times."""
        return float(self.t[1] - self.t[0])

    @property
    def trajectory_length(self) -> int:
        """The number of time points of each trajectory."""
        return self.t.shape[0]

    def __len__(self) -> int:
        """The number of trajectories."""
        return self.u.shape[0]

    def __getitem__(
        self, index: int
    ) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, "time dim"]]:
        """The shared times and the states of trajectory `index`."""
        return self.t, self.u[index]

    def downsample(self, downsample_factor: int) -> "TimeSeriesDataset":
        """Every `downsample_factor`-th time point of each trajectory."""
        return replace(
            self, t=self.t[::downsample_factor], u=self.u[:, ::downsample_factor]
        )

    def to_hdf5(self, filepath: str | Path) -> None:
        """Write the dataset to `filepath` in the layout that `from_hdf5` reads.

        The file holds the variable `trajectories` of the dimensions `traj`, `time`
        and `dim`, with the coordinate `time`, the variable `lyapunovs` of the
        dimension `dim`, and the attributes `period`, `content_hash`,
        `lyapunov_t_max`, `lyapunov_dt`, `lyapunov_rtol` and `lyapunov_atol`.

        **Arguments:**

        - `filepath`: the HDF5 file.

        **Raises:**

        `ValueError` when the period, the Lyapunov spectrum or its settings is `None`,
        since the file stores all three.
        """
        settings = self.lyapunov_settings
        if self.period is None or self.lyapunovs is None or settings is None:
            raise ValueError(
                "the file stores a period, a Lyapunov spectrum and its settings, and "
                f"this dataset has period={self.period}, lyapunovs={self.lyapunovs} "
                f"and lyapunov_settings={settings}"
            )
        xr.Dataset(
            data_vars={
                "trajectories": xr.DataArray(
                    self.u, dims=["traj", "time", "dim"], coords={"time": self.t}
                ),
                "lyapunovs": (["dim"], self.lyapunovs),
            },
            attrs={
                "period": float(self.period),
                "content_hash": self.content_hash,
                "lyapunov_t_max": settings.t_max,
                "lyapunov_dt": settings.dt,
                "lyapunov_rtol": settings.rtol,
                "lyapunov_atol": settings.atol,
            },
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

        `ValueError` when the file lacks one of the attributes `lyapunov_t_max`,
        `lyapunov_dt`, `lyapunov_rtol` and `lyapunov_atol`, stores no content hash, or
        stores one that differs from the hash of its arrays.
        """
        stored = xr.load_dataset(filepath, engine="h5netcdf")
        for name in _LYAPUNOV_ATTRIBUTES:
            if name not in stored.attrs:
                raise ValueError(f"{filepath} lacks the attribute {name}")
        dataset = cls(
            t=stored.coords["time"].to_numpy(),
            u=stored["trajectories"].transpose("traj", "time", "dim").to_numpy(),
            period=float(stored.attrs["period"]),
            lyapunovs=stored["lyapunovs"].to_numpy(),
            lyapunov_settings=LyapunovSettings(
                t_max=float(stored.attrs["lyapunov_t_max"]),
                dt=float(stored.attrs["lyapunov_dt"]),
                rtol=float(stored.attrs["lyapunov_rtol"]),
                atol=float(stored.attrs["lyapunov_atol"]),
            ),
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
        return replace(dataset, t=dataset.t[time_slice], u=dataset.u[:, time_slice])


def generate_ode_dataset(
    ode: AbstractVectorField,
    ts: Float[ArrayLike, " time"],
    u0: Float[ArrayLike, "samples dim"],
    solver_config: SolverConfig,
    *,
    batch_size: int | None,
) -> TimeSeriesDataset:
    """The trajectories of `ode` from the initial states `u0`, recorded at the times
    `ts`.

    The function does not run a burn-in: for a chaotic system the caller passes states
    that are already on the attractor.

    **Arguments:**

    - `ode`: the vector field.
    - `ts`: the recorded times, increasing; the solve starts at `ts[0]`.
    - `u0`: the state of each trajectory at `ts[0]`.
    - `solver_config`: the solver settings.
    - `batch_size`: the number of trajectories solved at once, by the convention of
        `jax.lax.map`: `None` for one at a time, 0 for all in one `vmap`.

    **Returns:**

    The dataset in the coordinates of the system, without period, Lyapunov spectrum
    or Lyapunov settings.
    """
    ts = jnp.asarray(ts)
    u = solve_ode_batch(ode, ts, jnp.asarray(u0), solver_config, batch_size=batch_size)
    return TimeSeriesDataset(
        t=np.asarray(ts),
        u=np.asarray(u),
        period=None,
        lyapunovs=None,
        lyapunov_settings=None,
    )
