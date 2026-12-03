"""Batches of trajectory segments, with the neighbors of each segment's first point.

`SegmentData` holds the trajectories of one data set as device arrays and, for a method
with a neighbor table, a `NeighborData` with the table's eligible slots. Its draws are
jitted methods that take the record as an argument, so the data are never constants of
a compiled program. `draw_batch` draws a `Batch` of centers uniformly with replacement,
and `training_batches` gives one such batch per training step; `validation_batches`
gives the fixed batches of validation. Without a neighbor table a batch holds the
segments of its centers. With one, it also holds the segments of `num_neighbors`
neighbors of each center, drawn without replacement from the center's stored neighbors
whose trajectories continue for the neighbor rollout length.
"""

import itertools
from collections.abc import Iterator
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from neighborwatch.neighborhood.table import NeighborTable


class Batch(eqx.Module):
    """One batch of segments, the same record for every method.

    **Fields:**

    - `ts`: the times of each center's segment.
    - `centers`: the states of each center's segment; the center is its first point.
    - `neighbors`: the segments of the drawn neighbors of each center, over the
        neighbor rollout length, or `None` when the data have no neighbor table.
        `neighbors[b, :, k]` is the segment of the `k`-th neighbor of center `b`.
    - `valid`: whether each center has `num_neighbors` eligible neighbors. The
        neighbors of a center that is not valid hold the center's own segment and are
        not to be read. Without a neighbor table every center is valid.
    """

    ts: Float[Array, "batch time"]
    centers: Float[Array, "batch time dim"]
    neighbors: Float[Array, "batch neighbor_time neighbors dim"] | None
    valid: Bool[Array, " batch"]


class NeighborData(eqx.Module):
    """The slots of a neighbor table from which the neighbors of a center are drawn.

    A stored neighbor of a center is eligible when its own trajectory has
    `neighbor_rollout_steps` later points, so that its segment over the neighbor
    rollout exists (decision 10.22 of `contracts`). A center is valid when it has at
    least `num_neighbors` eligible neighbors. Build a record with `build`, which
    validates the arguments and computes `eligible`.

    **Fields:**

    - `indices`: the `indices` of the neighbor table: the stored neighbors of each
        point, as indices into the flattened trajectories.
    - `eligible`: whether each slot of the table holds an eligible neighbor of its
        center.
    - `num_neighbors`: the number of neighbors drawn for each center.
    - `neighbor_rollout_steps`: the number of time steps of a neighbor's segment, one
        less than its number of points.
    """

    indices: Int[Array, "centers max_neighbors"]
    eligible: Bool[Array, "centers max_neighbors"]
    num_neighbors: int = eqx.field(static=True)
    neighbor_rollout_steps: int = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        u: Float[Array | np.ndarray, "trajectories time dim"],
        neighbor_table: NeighborTable,
        num_neighbors: int,
        neighbor_rollout_steps: int,
    ) -> "NeighborData":
        """The record of `neighbor_table`, the neighbor table of the trajectories `u`.

        **Arguments:**

        - `u`: the states of each trajectory.
        - `neighbor_table`: the neighbor table of `u`.
        - `num_neighbors`: the number of neighbors drawn for each center.
        - `neighbor_rollout_steps`: the number of time steps of a neighbor's segment.

        **Raises:**

        `ValueError` when the table does not have one row per point of `u`; when
        `num_neighbors` exceeds the slots of a row; or when `neighbor_rollout_steps`
        is below 1.
        """
        indices = np.asarray(neighbor_table.indices)
        counts = np.asarray(neighbor_table.counts)
        num_trajectories, num_times, _ = u.shape
        num_centers, max_neighbors = indices.shape
        if num_centers != num_trajectories * num_times:
            raise ValueError(
                f"The neighbor table has {num_centers} centers, but the trajectories "
                f"have {num_trajectories * num_times} points."
            )
        if num_neighbors > max_neighbors:
            raise ValueError(
                f"num_neighbors {num_neighbors} exceeds the {max_neighbors} slots of a "
                "row of the neighbor table."
            )
        if neighbor_rollout_steps < 1:
            raise ValueError(
                "neighbor_rollout_steps must be at least 1, got "
                f"{neighbor_rollout_steps}."
            )
        in_use = np.arange(max_neighbors) < counts[:, None]
        has_future = indices % num_times + neighbor_rollout_steps < num_times
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(
            NeighborData,
            cls(
                indices=jnp.asarray(indices),
                eligible=jnp.asarray(in_use & has_future),
                num_neighbors=num_neighbors,
                neighbor_rollout_steps=neighbor_rollout_steps,
            ),
        )


class SegmentData(eqx.Module):
    """The trajectories of one data set, with the neighbors that its batches draw, as
    one record that the jitted draws take as an argument.

    A segment starts at any point of a trajectory that has `rollout_steps` later
    points; that point is the segment's center, and the segment has
    `rollout_steps + 1` points.

    The arrays are leaves and the counts are static fields, so two records of the same
    shapes and counts run the same compiled draw, and the data are never constants of
    a compiled program (decision 10.5 of `runner`). Build a record with `build`, which
    validates the arguments.

    **Fields:**

    - `t`: the times, which the trajectories share.
    - `u`: the states of each trajectory.
    - `neighbors`: the eligible slots of the neighbor table of `u`, or `None` for a
        method without neighbors.
    - `rollout_steps`: the number of time steps of a center's segment, one less than
        its number of points.
    """

    t: Float[Array, " time"]
    u: Float[Array, "trajectories time dim"]
    neighbors: NeighborData | None
    rollout_steps: int = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        t: Float[Array | np.ndarray, " time"],
        u: Float[Array | np.ndarray, "trajectories time dim"],
        rollout_steps: int,
        neighbors: NeighborData | None = None,
    ) -> "SegmentData":
        """The record of `t` and `u`, with `neighbors` when the method draws them.

        **Arguments:**

        - `t`: the times, which the trajectories share.
        - `u`: the states of each trajectory.
        - `rollout_steps`: the number of time steps of a center's segment.
        - `neighbors`: the `NeighborData` of the neighbor table of `u`, or `None`.

        **Raises:**

        `ValueError` when `t` does not have one time per point of a trajectory of `u`;
        when `rollout_steps` is below 1; when `neighbors` has another number of
        centers than `u` has points; or when its `neighbor_rollout_steps` exceeds
        `rollout_steps`.
        """
        if t.shape != u.shape[1:2]:
            raise ValueError(
                f"t of shape {t.shape} does not match u of shape {u.shape}"
            )
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be at least 1, got {rollout_steps}.")
        if neighbors is not None:
            num_points = u.shape[0] * u.shape[1]
            if neighbors.indices.shape[0] != num_points:
                raise ValueError(
                    f"The neighbors have {neighbors.indices.shape[0]} centers, but "
                    f"the trajectories have {num_points} points."
                )
            # The bound keeps the segment of a center, which stands in for the
            # neighbors of an invalid center, inside its trajectory.
            if neighbors.neighbor_rollout_steps > rollout_steps:
                raise ValueError(
                    f"neighbor_rollout_steps must lie in [1, {rollout_steps}], got "
                    f"{neighbors.neighbor_rollout_steps}."
                )
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(
            SegmentData,
            cls(
                t=jnp.asarray(t),
                u=jnp.asarray(u),
                neighbors=neighbors,
                rollout_steps=rollout_steps,
            ),
        )

    @property
    def num_segments_per_trajectory(self) -> int:
        """The number of segments that start in one trajectory."""
        return self.u.shape[1] - self.rollout_steps

    @eqx.filter_jit
    def draw_batch(self, key: PRNGKeyArray, batch_size: int) -> Batch:
        """A batch of `batch_size` centers drawn uniformly with replacement among all
        segments, with their neighbors drawn by `gather_batch`.

        **Arguments:**

        - `key`: the key of the draw, split into one key for the centers and one for
            the neighbors.
        - `batch_size`: the number of centers.

        **Returns:**

        The batch.
        """
        key_centers, key_neighbors = jax.random.split(key)
        per_trajectory = self.num_segments_per_trajectory
        segment_indices = jax.random.randint(
            key_centers, (batch_size,), 0, self.u.shape[0] * per_trajectory
        )
        trajectory_index, time_index = jnp.divmod(segment_indices, per_trajectory)
        return self.gather_batch(trajectory_index, time_index, key_neighbors)

    @eqx.filter_jit
    def gather_batch(
        self,
        trajectory_index: Int[Array, " batch"],
        time_index: Int[Array, " batch"],
        key: PRNGKeyArray,
    ) -> Batch:
        """The batch of the centers at `time_index` of the trajectories
        `trajectory_index`, with `num_neighbors` neighbors of each center drawn by
        `key` when the record has `neighbors`.

        A draw scores every slot of the center's row with a uniform random number,
        sets the score of an unused or ineligible slot to minus infinity, and takes
        the `num_neighbors` slots of the highest scores. The drawn neighbors of a
        valid center are then a uniform random subset of its eligible neighbors,
        without repeats. Every drawn neighbor of a center that is not valid is
        replaced by the center itself. Without `neighbors`, `key` is not read and
        every center is valid.

        **Arguments:**

        - `trajectory_index`: the trajectory of each center.
        - `time_index`: the step of each center in its trajectory, at most
            `num_segments_per_trajectory - 1`.
        - `key`: the key of the neighbor draws.

        **Returns:**

        The batch.
        """
        steps = jnp.arange(self.rollout_steps + 1)
        times = time_index[:, None] + steps
        ts = self.t[times]
        centers = self.u[trajectory_index[:, None], times]
        if self.neighbors is None:
            neighbor_segments = None
            valid = jnp.ones(ts.shape[0], dtype=bool)
        else:
            num_times = self.u.shape[1]
            center_points = trajectory_index * num_times + time_index
            neighbor_points, valid = _draw_neighbor_points(
                self.neighbors, center_points, key
            )
            neighbor_trajectory, neighbor_time = jnp.divmod(neighbor_points, num_times)
            neighbor_steps = jnp.arange(self.neighbors.neighbor_rollout_steps + 1)
            neighbor_segments = self.u[
                neighbor_trajectory[:, None, :],
                neighbor_time[:, None, :] + neighbor_steps[:, None],
            ]
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(
            Batch,
            Batch(ts=ts, centers=centers, neighbors=neighbor_segments, valid=valid),
        )

    def training_batches(
        self, key: PRNGKeyArray, batch_size: int, *, start_step: int = 0
    ) -> Iterator[Batch]:
        """The training batches, one per step, without end.

        Batch `i` is `draw_batch(jax.random.fold_in(key, i), batch_size)`, for `i`
        from `start_step` on, so a run resumed at step `k` continues the batches of an
        uninterrupted run.

        **Arguments:**

        - `key`: the key of the run's batches.
        - `batch_size`: the number of centers of a batch.
        - `start_step`: the index of the first batch.

        **Returns:**

        An endless iterator of batches.
        """
        for step in itertools.count(start_step):
            yield self.draw_batch(jax.random.fold_in(key, step), batch_size)

    def validation_batches(self, key: PRNGKeyArray, batch_size: int) -> list[Batch]:
        """The fixed validation batches: the segments that start at the steps `0, S,
        2S, ...` of every trajectory, with `S` equal to `rollout_steps`, as long as a
        full segment fits.

        Consecutive segments share one point, the last of one and the first of the
        next, so every point after the first of a trajectory is a prediction target at
        most once (decision 10.6 of `runner`). The segments are taken trajectory by
        trajectory and, within a trajectory, in order of their start, and cut into
        batches of `batch_size`; the last batch may be smaller. With `neighbors`, the
        neighbors of batch `j` are drawn once by `gather_batch` with
        `jax.random.fold_in(key, j)`.

        **Arguments:**

        - `key`: the key of the neighbor draws.
        - `batch_size`: the largest number of centers of a batch.

        **Returns:**

        The batches, in order.

        **Raises:**

        `ValueError` when `batch_size` is below 1.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
        num_trajectories, num_times, _ = self.u.shape
        starts = np.arange(0, num_times - self.rollout_steps, self.rollout_steps)
        trajectory_index = np.repeat(np.arange(num_trajectories), starts.size)
        time_index = np.tile(starts, num_trajectories)
        return [
            self.gather_batch(
                jnp.asarray(trajectory_index[first : first + batch_size]),
                jnp.asarray(time_index[first : first + batch_size]),
                jax.random.fold_in(key, j),
            )
            for j, first in enumerate(range(0, trajectory_index.size, batch_size))
        ]


def _draw_neighbor_points(
    neighbors: NeighborData, center_points: Int[Array, " batch"], key: PRNGKeyArray
) -> tuple[Int[Array, "batch neighbors"], Bool[Array, " batch"]]:
    """The points of `num_neighbors` neighbors of each center, drawn from the eligible
    slots of its row, and whether the center is valid.

    `center_points` and the returned points are indices into the flattened
    trajectories. Every drawn neighbor of an invalid center is replaced by the center
    itself.
    """
    eligible = neighbors.eligible[center_points]
    scores = jnp.where(eligible, jax.random.uniform(key, eligible.shape), -jnp.inf)
    _, slots = jax.lax.top_k(scores, neighbors.num_neighbors)
    rows = neighbors.indices[center_points]
    neighbor_points = jnp.take_along_axis(rows, slots, axis=1)
    # A valid center draws only eligible slots, whose scores are finite.
    valid = jnp.sum(eligible, axis=1) >= neighbors.num_neighbors
    return jnp.where(valid[:, None], neighbor_points, center_points[:, None]), valid
