"""The neighbor table: a fixed number of stored neighbors for every center."""

import equinox as eqx
import numpy as np
from jaxtyping import Array, Float, Int


class NeighborTable(eqx.Module):
    """The stored neighbors of every point of a training set, with the radii and the
    noise estimates they were selected with.

    The centers are the points of the flattened training set, `u.reshape(-1, dim)` of
    `u` of shape `[trajectories, time, dim]`, in that order. Every array is a JAX array
    with a fixed dtype, so that `numpy.asarray` of each field can be written to an
    `.npz` file and read back unchanged.

    **Fields:**

    - `indices`: int32, `[centers, max_neighbors]`. Row `c` holds indices into the
        flattened training set; its first `counts[c]` slots are the neighbors of
        center `c`. Every other slot holds `c` itself and is never read.
    - `counts`: int32, `[centers]`. The number of valid slots of each row.
    - `inner_radius`: float64 scalar. The inner radius of the annulus.
    - `outer_radius`: float64 scalar. The outer radius of the annulus.
    - `noise_second_order`: float64 scalar. The noise estimate from second
        differences, which the inner radius is a multiple of.
    - `noise_third_order`: float64 scalar. The noise estimate from third differences,
        kept as a check.
    """

    indices: Int[Array, "centers max_neighbors"]
    counts: Int[Array, " centers"]
    inner_radius: Float[Array, ""]
    outer_radius: Float[Array, ""]
    noise_second_order: Float[Array, ""]
    noise_third_order: Float[Array, ""]

    def stored(self, center: int) -> Int[np.ndarray, " count"]:
        """The stored neighbors of `center`: the first `counts[center]` slots of its
        row, as a NumPy array.

        It reads the table's arrays whether they are JAX or NumPy arrays. A caller that
        reads many rows converts the table once, `jax.tree.map(numpy.asarray, table)`,
        since indexing a JAX array costs a dispatch per call.
        """
        return np.asarray(self.indices[center, : int(self.counts[center])])
