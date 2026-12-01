"""Dataset views: which data a run trains on, in which standardization, with which
noise.

A training set is fixed by two layers. The dataset is a file, identified by its content
hash. The view names how many of its trajectories are used, the standardization, the
noise level and the noise seed, and hands out the arrays that follow from them. Two runs
train on the same data when their views have the same digest.
"""

import hashlib
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Shaped

from ..transforms import Standardization
from ..utils.hashing import hash_arrays
from .dataset import TimeSeriesDataset


@dataclass(frozen=True, eq=False)
class DatasetView:
    """A dataset under a choice of trajectories, standardization and noise.

    The arrays `t`, `clean` and `noisy` hold the first `num_trajectories` trajectories
    of the dataset. They are computed once, on first access, and are read-only.

    The noise is drawn by NumPy's default generator, seeded with `noise_seed` and the
    first 64 bits of the dataset's content hash, for the whole array of the file in C
    order, and then cut to the trajectories of the view. Two files of the same shape
    therefore get different noise under one seed, and the noise of the first `n`
    trajectories does not depend on how many trajectories the view uses.

    **Fields:**

    - `dataset`: the dataset as loaded from its file.
    - `standardization`: the standardization of the states, usually computed from the
        unstandardized states of a training view.
    - `num_trajectories`: the number of trajectories used, the first ones, or `None`
        for all.
    - `noise_level`: the standard deviation of the noise in the standardized
        coordinates, which is its ratio to the standard deviation of the data that the
        standardization was computed from.
    - `noise_seed`: the seed of the noise, fixed across model seeds.
    """

    dataset: TimeSeriesDataset
    standardization: Standardization
    num_trajectories: int | None
    noise_level: float
    noise_seed: int

    def __post_init__(self) -> None:
        """**Raises:**

        `ValueError` when `num_trajectories` is not between 1 and the number of
        trajectories of the dataset, or when `noise_level` is negative.
        """
        if not 1 <= self._count <= len(self.dataset):
            raise ValueError(
                f"num_trajectories must be between 1 and {len(self.dataset)}, got "
                f"{self.num_trajectories}"
            )
        if self.noise_level < 0:
            raise ValueError(f"noise_level must be nonnegative, got {self.noise_level}")

    @property
    def _count(self) -> int:
        """The number of trajectories used: `num_trajectories`, resolved."""
        if self.num_trajectories is None:
            return len(self.dataset)
        return self.num_trajectories

    @cached_property
    def t(self) -> Float[np.ndarray, "samples time"]:
        """The times of each trajectory of the view."""
        return _read_only(self.dataset.t[: self._count])

    @cached_property
    def clean(self) -> Float[np.ndarray, "samples time dim"]:
        """The standardized states of each trajectory of the view, without noise.

        **Raises:**

        `RuntimeError` when `jax_enable_x64` is off, since the standardization would
        then round the states to float32.
        """
        if not jax.config.read("jax_enable_x64"):
            raise RuntimeError("A dataset view needs jax_enable_x64.")
        states = self.standardization(jnp.asarray(self.dataset.u[: self._count]))
        return _read_only(np.asarray(states))

    @cached_property
    def noisy(self) -> Float[np.ndarray, "samples time dim"]:
        """The standardized states of each trajectory of the view, with noise of the
        standard deviation `noise_level` added to each coordinate."""
        entropy = (self.noise_seed, int(self.dataset.content_hash[:16], 16))
        noise = np.random.default_rng(entropy).normal(size=self.dataset.u.shape)
        return _read_only(self.clean + noise[: self._count] * self.noise_level)

    @property
    def is_statistics_source(self) -> bool:
        """Whether the standardization was computed from the unstandardized states of
        this view."""
        return self.standardization.source == hash_arrays(self.dataset.u[: self._count])

    def digest(self) -> str:
        """A 16-character hexadecimal digest of the dataset's content hash, the
        resolved trajectory count, the noise level and seed, and the source, the mean
        and the scale of the standardization, exact in the floats."""
        digest = hashlib.sha256()
        for part in (
            self.dataset.content_hash,
            str(self._count),
            float(self.noise_level).hex(),
            str(self.noise_seed),
            self.standardization.source,
        ):
            digest.update(part.encode())
            digest.update(b"\0")
        for array in (self.standardization.mean, self.standardization.scale):
            digest.update(f"{array.dtype.str}{array.shape}".encode())
            digest.update(array.tobytes())
        return digest.hexdigest()[:16]


def _read_only(array: Shaped[np.ndarray, "*shape"]) -> Shaped[np.ndarray, "*shape"]:
    """`array` as a contiguous copy that cannot be written."""
    copied = np.array(array, order="C")
    copied.setflags(write=False)
    return copied
