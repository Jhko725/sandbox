"""The neighbor table: a fixed number of stored neighbors for every center."""

from dataclasses import fields
from pathlib import Path
from typing import cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int


class NeighborTable(eqx.Module):
    """The stored neighbors of every point of a training set, with the radii and the
    noise estimates they were selected with.

    The centers are the points of the flattened training set, `u.reshape(-1, dim)` of
    `u` of shape `[trajectories, time, dim]`, in that order. Every array is a JAX array
    with a fixed dtype, so that `save` writes `numpy.asarray` of each field to an
    `.npz` file and `load` reads it back unchanged.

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

    def save(self, path: Path, *, u_hash: str):
        """Store the table at `path`, an `.npz` file, with the hash of the array it was
        built from.

        The file holds a NumPy copy of each field under the field's name, and `u_hash`
        under `"u_hash"`. It is written to a temporary file first and then renamed, so
        that an interrupted write leaves no table behind.

        **Arguments:**

        - `path`: the file to write; its directory is created if it does not exist.
        - `u_hash`: the hash of the array the table was built from, by
            `neighborwatch.utils.hashing.hash_arrays`.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial.npz")
        arrays = {
            field.name: np.asarray(getattr(self, field.name)) for field in fields(self)
        }
        # No field is an object array, so `allow_pickle=False` changes nothing in the
        # file; passed explicitly, it keeps ty from matching `**arrays` to it.
        np.savez(temporary, allow_pickle=False, u_hash=np.asarray(u_hash), **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, *, u_hash: str) -> "NeighborTable":
        """The table stored at `path` by `save`, after checking that it was built from
        the array of hash `u_hash`.

        **Arguments:**

        - `path`: the file written by `save`.
        - `u_hash`: the hash of the array that the caller will use the table with.

        **Returns:**

        The stored table, each field a JAX array of the stored dtype.

        **Raises:**

        `ValueError` when the stored hash differs from `u_hash` (rule R11): the table
        was built from other data, and the caller does not use it silently.
        """
        with np.load(path) as stored:
            stored_hash = str(stored["u_hash"])
            if stored_hash != u_hash:
                raise ValueError(
                    f"The neighbor table at {path} was built from an array of hash "
                    f"{stored_hash}, but the array passed in has hash {u_hash}."
                )
            arrays = {
                field.name: jnp.asarray(stored[field.name]) for field in fields(cls)
            }
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(NeighborTable, cls(**arrays))
