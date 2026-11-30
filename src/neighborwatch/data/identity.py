"""Dataset views: which clean data a run trains on, and how they were noised.

A training set is fixed by two layers. The clean dataset is a file, identified by its
content hash. The view names how many of its trajectories are used, the noise level and
the noise seed, and the coordinates. Two runs train on the same data when their views
have the same digest.
"""

import hashlib
from copy import replace
from dataclasses import dataclass
from pathlib import Path

from .dataset import Coordinates, TimeSeriesDataset


@dataclass(frozen=True, eq=False)
class DatasetView:
    """The clean dataset and the choices that turn it into a training set.

    **Fields:**

    - `content_hash`: the content hash of the clean training file.
    - `num_trajectories`: the number of its trajectories used, the first ones.
    - `noise_level`: the standard deviation of the noise in the standardized
        coordinates, which is its ratio to the standard deviation of the clean training
        data in the coordinates of the system.
    - `noise_seed`: the seed of the noise, fixed across model seeds.
    - `coordinates`: the standardization, computed from the clean trajectories used.
    """

    content_hash: str
    num_trajectories: int
    noise_level: float
    noise_seed: int
    coordinates: Coordinates

    def digest(self) -> str:
        """A 16-character hexadecimal digest of every field, exact in the floats."""
        digest = hashlib.sha256()
        for part in (
            self.content_hash,
            str(self.num_trajectories),
            float(self.noise_level).hex(),
            str(self.noise_seed),
            self.coordinates.source,
        ):
            digest.update(part.encode())
            digest.update(b"\0")
        for array in (self.coordinates.mean, self.coordinates.scale):
            digest.update(f"{array.dtype.str}{array.shape}".encode())
            digest.update(array.tobytes())
        return digest.hexdigest()[:16]


@dataclass(frozen=True, eq=False)
class ViewedSplit:
    """One split of a dataset under a view, standardized in the view's coordinates.

    **Fields:**

    - `clean`: the split without noise.
    - `noisy`: the split with the view's noise.
    """

    clean: TimeSeriesDataset
    noisy: TimeSeriesDataset


def load_view(
    train_path: str | Path,
    *,
    num_trajectories: int | None,
    noise_level: float,
    noise_seed: int,
) -> tuple[TimeSeriesDataset, DatasetView]:
    """The training set of a view, and the view.

    The first `num_trajectories` clean trajectories are standardized by their own
    statistics, and then noise of standard deviation `noise_level` is added to each
    coordinate.

    **Arguments:**

    - `train_path`: the clean training file.
    - `num_trajectories`: how many of its trajectories to use, or `None` for all.
    - `noise_level`: the standard deviation of the noise in the standardized
        coordinates.
    - `noise_seed`: the seed of the noise.

    **Returns:**

    The noisy standardized training set and its `DatasetView`.

    **Raises:**

    `ValueError` when `num_trajectories` is not between 1 and the number of
    trajectories in the file.
    """
    clean = TimeSeriesDataset.from_hdf5(train_path)
    count = len(clean) if num_trajectories is None else num_trajectories
    if not 1 <= count <= len(clean):
        raise ValueError(
            f"num_trajectories must be between 1 and {len(clean)}, got {count}"
        )
    used = replace(clean, t=clean.t[:count], u=clean.u[:count])
    view = DatasetView(
        content_hash=clean.content_hash,
        num_trajectories=count,
        noise_level=noise_level,
        noise_seed=noise_seed,
        coordinates=Coordinates.of(used),
    )
    standardized = used.standardize(view.coordinates)
    return standardized.add_noise(noise_level, seed=noise_seed), view


def apply_view(path: str | Path, view: DatasetView) -> ViewedSplit:
    """Every trajectory of another split, in the coordinates of `view` and with its
    noise.

    The noise has the standard deviation `view.noise_level` in every coordinate and is
    drawn with `view.noise_seed`, as in `load_view`.

    **Arguments:**

    - `path`: the clean file of the split, such as the validation or the test file.
    - `view`: the view of the training set.

    **Returns:**

    The split, clean and noisy.
    """
    clean = TimeSeriesDataset.from_hdf5(path).standardize(view.coordinates)
    noisy = clean.add_noise(view.noise_level, seed=view.noise_seed)
    return ViewedSplit(clean=clean, noisy=noisy)
