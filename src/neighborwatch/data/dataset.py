"""The trajectories of one dataset, their content hash and their coordinates."""

from collections.abc import Sequence
from copy import replace
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr
from jaxtyping import Float

from ..utils.hashing import hash_arrays


@dataclass(frozen=True, eq=False)
class Coordinates:
    """The affine coordinates of a standardized dataset: a state `x` of the system is
    `(x - mean) / scale` in them.

    **Fields:**

    - `mean`: the mean of each coordinate of the set the statistics come from.
    - `scale`: the standard deviation of each coordinate of that set.
    - `source`: the content hash of that set.
    """

    mean: Float[np.ndarray, " dim"]
    scale: Float[np.ndarray, " dim"]
    source: str

    @classmethod
    def of(cls, dataset: "TimeSeriesDataset") -> "Coordinates":
        """The coordinates in which `dataset` has zero mean and unit standard deviation
        per coordinate, over every trajectory and time.

        **Arguments:**

        - `dataset`: a dataset in the coordinates of its system.

        **Returns:**

        The coordinates, with `source` the content hash of `dataset`.

        **Raises:**

        `ValueError` when `dataset` is already standardized.
        """
        if dataset.coordinates is not None:
            raise ValueError("the dataset is already standardized")
        return cls(
            mean=np.mean(dataset.u, axis=(0, 1)),
            scale=np.std(dataset.u, axis=(0, 1)),
            source=dataset.content_hash,
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class TimeSeriesDataset:
    """The trajectories of a dynamical system, as NumPy arrays that no JAX transform
    sees.

    **Fields:**

    - `t`: the times of each trajectory.
    - `u`: the states of each trajectory.
    - `period`: the period estimated when the data were generated, or `None` when
        none was.
    - `lyapunovs`: the Lyapunov spectrum estimated when the data were generated, or
        `None` when none was.
    - `coordinates`: the coordinates of `u`, or `None` for the coordinates of the
        system.
    - `content_hash`: `hash_arrays(t, u)`, computed at construction.
    """

    t: Float[np.ndarray, "samples time"]
    u: Float[np.ndarray, "samples time dim"]
    period: float | None
    lyapunovs: Float[np.ndarray, " dim"] | None
    coordinates: Coordinates | None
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

    def add_noise(
        self,
        noise_std: float | Float[np.ndarray, " dim"],
        *,
        seed: int | Sequence[int],
    ) -> "TimeSeriesDataset":
        """The dataset with independent Gaussian noise added to every state.

        **Arguments:**

        - `noise_std`: the standard deviation of the noise, one for all coordinates or
            one per coordinate, in the coordinates of `u`.
        - `seed`: the seed of NumPy's default generator, one integer or several. The
            generator draws the noise of the whole array in C order; the noise of the
            first `n` trajectories is then the same for every number of trajectories
            after them.

        **Returns:**

        A new dataset; this one is unchanged.
        """
        if np.any(np.asarray(noise_std) < 0):
            raise ValueError(f"noise_std must be nonnegative, got {noise_std}")
        noise = np.random.default_rng(seed).normal(size=self.u.shape) * noise_std
        return replace(self, u=self.u + noise)

    def standardize(self, coordinates: Coordinates) -> "TimeSeriesDataset":
        """The dataset in `coordinates`.

        **Raises:**

        `ValueError` when the dataset is already standardized.
        """
        if self.coordinates is not None:
            raise ValueError("the dataset is already standardized")
        return replace(
            self,
            u=(self.u - coordinates.mean) / coordinates.scale,
            coordinates=coordinates,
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

        The dataset in the coordinates of its system.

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
            coordinates=None,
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
