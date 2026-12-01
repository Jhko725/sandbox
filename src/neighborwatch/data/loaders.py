"""Batches of trajectory segments, with the neighbors of each segment's first point.

`SegmentData` holds the trajectories of one data set and the eligible slots of its
neighbor table as device arrays, and the draws take it as an argument, so that the data
are never constants of a compiled program. `draw_batch` draws a `Batch` of centers
uniformly with replacement, and `training_batches` gives one such batch per training
step; `validation_batches` gives the fixed batches of validation. Without a neighbor
table a batch holds the segments of its centers. With one, it also holds the segments
of `num_neighbors` neighbors of each center, drawn without replacement from the
center's stored neighbors whose trajectories continue for the neighbor rollout length.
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


def get_trajectory_segments(
    t: Float[Array | np.ndarray, " time"],
    u: Float[Array | np.ndarray, "samples time dim"],
    sample_idx: Int[Array, ""],
    time_idx: Int[Array, ""],
    num_points: int,
) -> tuple[Float[Array, " segment"], Float[Array, "segment dim"]]:
    """The times and the states of trajectory `sample_idx` from step `time_idx` on,
    for `num_points` points. The trajectories share the times `t`."""
    t_segment = jax.lax.dynamic_slice_in_dim(t, time_idx, num_points)

    u_segment = jax.lax.dynamic_index_in_dim(u, sample_idx, keepdims=False)
    u_segment = jax.lax.dynamic_slice_in_dim(u_segment, time_idx, num_points)
    return t_segment, u_segment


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


class SegmentData(eqx.Module):
    """The trajectories of one data set, with the eligible slots of its neighbor table,
    as one record that the jitted draws take as an argument.

    A segment starts at any point of a trajectory that has `rollout_steps` later
    points; that point is the segment's center, and the segment has
    `rollout_steps + 1` points. A stored neighbor of a center is eligible when its own
    trajectory has `neighbor_rollout_steps` later points, so that its segment over the
    neighbor rollout exists (decision 10.22 of `contracts`). A center is valid when it
    has at least `num_neighbors` eligible neighbors.

    The arrays are leaves and the counts are static fields, so two records of the same
    shapes and counts run the same compiled draw, and the data are never constants of
    a compiled program (decision 10.5 of `runner`). Build a record with `build`, which
    validates the arguments and computes `eligible`.

    **Fields:**

    - `t`: the times, which the trajectories share.
    - `u`: the states of each trajectory.
    - `table_indices`: the `indices` of the neighbor table of `u`, or `None` without
        a table.
    - `eligible`: whether each slot of the table holds an eligible neighbor of its
        center, or `None` without a table.
    - `rollout_steps`: the number of time steps of a center's segment, one less than
        its number of points.
    - `num_neighbors`: the number of neighbors drawn for each center, or `None`
        without a table.
    - `neighbor_rollout_steps`: the number of time steps of a neighbor's segment, one
        less than its number of points, at most `rollout_steps`, or `None` without a
        table.
    """

    t: Float[Array, " time"]
    u: Float[Array, "trajectories time dim"]
    table_indices: Int[Array, "centers max_neighbors"] | None
    eligible: Bool[Array, "centers max_neighbors"] | None
    rollout_steps: int = eqx.field(static=True)
    num_neighbors: int | None = eqx.field(static=True)
    neighbor_rollout_steps: int | None = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        t: Float[Array | np.ndarray, " time"],
        u: Float[Array | np.ndarray, "trajectories time dim"],
        rollout_steps: int,
        *,
        neighbor_table: NeighborTable | None = None,
        num_neighbors: int | None = None,
        neighbor_rollout_steps: int | None = None,
    ) -> "SegmentData":
        """The record of `t` and `u`, with the eligible slots of `neighbor_table` when
        one is given.

        **Arguments:**

        - `t`: the times, which the trajectories share.
        - `u`: the states of each trajectory.
        - `rollout_steps`: the number of time steps of a center's segment.
        - `neighbor_table`: the neighbor table of `u`, or `None`.
        - `num_neighbors`: the number of neighbors drawn for each center, given with
            the table.
        - `neighbor_rollout_steps`: the number of time steps of a neighbor's segment,
            given with the table.

        **Raises:**

        `ValueError` when `t` does not have one time per point of a trajectory of `u`;
        when `rollout_steps` is below 1; when only some of `neighbor_table`,
        `num_neighbors` and `neighbor_rollout_steps` are given; when the table has
        another number of centers than `u` has points; when `num_neighbors` exceeds the
        slots of a row; or when `neighbor_rollout_steps` is not between 1 and
        `rollout_steps`.
        """
        if t.shape != u.shape[1:2]:
            raise ValueError(
                f"t of shape {t.shape} does not match u of shape {u.shape}"
            )
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be at least 1, got {rollout_steps}.")
        given = [
            value is not None
            for value in (neighbor_table, num_neighbors, neighbor_rollout_steps)
        ]
        if any(given) and not all(given):
            raise ValueError(
                "neighbor_table, num_neighbors and neighbor_rollout_steps are given "
                "together or not at all."
            )
        table_indices = eligible = None
        if (
            neighbor_table is not None
            and num_neighbors is not None
            and neighbor_rollout_steps is not None
        ):
            # The bound keeps the segment of a center, which stands in for the
            # neighbors of an invalid center, inside its trajectory.
            if not 1 <= neighbor_rollout_steps <= rollout_steps:
                raise ValueError(
                    f"neighbor_rollout_steps must lie in [1, {rollout_steps}], got "
                    f"{neighbor_rollout_steps}."
                )
            eligible = jnp.asarray(
                _eligible_slots(
                    u, neighbor_table, num_neighbors, neighbor_rollout_steps
                )
            )
            table_indices = jnp.asarray(neighbor_table.indices)
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        return cast(
            SegmentData,
            cls(
                t=jnp.asarray(t),
                u=jnp.asarray(u),
                table_indices=table_indices,
                eligible=eligible,
                rollout_steps=rollout_steps,
                num_neighbors=num_neighbors,
                neighbor_rollout_steps=neighbor_rollout_steps,
            ),
        )

    @property
    def num_segments_per_trajectory(self) -> int:
        """The number of segments that start in one trajectory."""
        return self.u.shape[1] - self.rollout_steps


def draw_batch(data: SegmentData, key: PRNGKeyArray, batch_size: int) -> Batch:
    """A batch of `batch_size` centers drawn uniformly with replacement among all
    segments of `data`, with their neighbors drawn by `gather_batch`.

    **Arguments:**

    - `data`: the data.
    - `key`: the key of the draw, split into one key for the centers and one for the
        neighbors.
    - `batch_size`: the number of centers.

    **Returns:**

    The batch.
    """
    key_centers, key_neighbors = jax.random.split(key)
    per_trajectory = data.num_segments_per_trajectory
    segment_indices = jax.random.randint(
        key_centers, (batch_size,), 0, data.u.shape[0] * per_trajectory
    )
    trajectory_index, time_index = jnp.divmod(segment_indices, per_trajectory)
    return gather_batch(data, trajectory_index, time_index, key_neighbors)


def gather_batch(
    data: SegmentData,
    trajectory_index: Int[Array, " batch"],
    time_index: Int[Array, " batch"],
    key: PRNGKeyArray,
) -> Batch:
    """The batch of the centers at `time_index` of the trajectories `trajectory_index`,
    with `num_neighbors` neighbors of each center drawn by `key` when `data` has a
    neighbor table.

    A draw scores every slot of the center's row with a uniform random number, sets
    the score of an unused or ineligible slot to minus infinity, and takes the
    `num_neighbors` slots of the highest scores. The drawn neighbors of a valid center
    are then a uniform random subset of its eligible neighbors, without repeats.
    Without a table, `key` is not read and every center is valid.

    **Arguments:**

    - `data`: the data.
    - `trajectory_index`: the trajectory of each center.
    - `time_index`: the step of each center in its trajectory, at most
        `num_segments_per_trajectory - 1`.
    - `key`: the key of the neighbor draws.

    **Returns:**

    The batch.
    """
    ts, centers = _segments(
        data.t, data.u, trajectory_index, time_index, data.rollout_steps + 1
    )
    if data.table_indices is None:
        neighbors = None
        valid = jnp.ones(ts.shape[0], dtype=bool)
    else:
        center_points = trajectory_index * data.u.shape[1] + time_index
        neighbors, valid = _draw_neighbors(data, center_points, key)
    # The cast is type-level only: ty reads equinox's metaclass as returning `Module`.
    return cast(Batch, Batch(ts=ts, centers=centers, neighbors=neighbors, valid=valid))


# The jitted draws: `data` is an argument, so one program serves every record of the
# same shapes, and `batch_size` is static.
_jitted_draw_batch = eqx.filter_jit(draw_batch)
_jitted_gather_batch = eqx.filter_jit(gather_batch)


def training_batches(
    data: SegmentData, key: PRNGKeyArray, batch_size: int, *, start_step: int = 0
) -> Iterator[Batch]:
    """The training batches, one per step, without end.

    Batch `i` is `draw_batch(data, jax.random.fold_in(key, i), batch_size)`, for `i`
    from `start_step` on, so a run resumed at step `k` continues the batches of an
    uninterrupted run.

    **Arguments:**

    - `data`: the training data.
    - `key`: the key of the run's batches.
    - `batch_size`: the number of centers of a batch.
    - `start_step`: the index of the first batch.

    **Returns:**

    An endless iterator of batches.
    """
    for step in itertools.count(start_step):
        yield _jitted_draw_batch(data, jax.random.fold_in(key, step), batch_size)


def validation_batches(
    data: SegmentData, key: PRNGKeyArray, batch_size: int
) -> list[Batch]:
    """The fixed validation batches: the segments that start at the steps `0, S, 2S,
    ...` of every trajectory, with `S` equal to `rollout_steps`, as long as a full
    segment fits.

    Consecutive segments share one point, the last of one and the first of the next,
    so every point after the first of a trajectory is a prediction target at most once
    (decision 10.6 of `runner`). The segments are taken trajectory by trajectory and,
    within a trajectory, in order of their start, and cut into batches of
    `batch_size`; the last batch may be smaller. With a neighbor table, the neighbors
    of batch `j` are drawn once by `gather_batch` with `jax.random.fold_in(key, j)`.

    **Arguments:**

    - `data`: the validation data.
    - `key`: the key of the neighbor draws.
    - `batch_size`: the largest number of centers of a batch.

    **Returns:**

    The batches, in order.

    **Raises:**

    `ValueError` when `batch_size` is below 1.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    num_trajectories, num_times, _ = data.u.shape
    starts = np.arange(0, num_times - data.rollout_steps, data.rollout_steps)
    trajectory_index = np.repeat(np.arange(num_trajectories), starts.size)
    time_index = np.tile(starts, num_trajectories)
    return [
        _jitted_gather_batch(
            data,
            jnp.asarray(trajectory_index[first : first + batch_size]),
            jnp.asarray(time_index[first : first + batch_size]),
            jax.random.fold_in(key, j),
        )
        for j, first in enumerate(range(0, trajectory_index.size, batch_size))
    ]


def _draw_neighbors(
    data: SegmentData, center_points: Int[Array, " batch"], key: PRNGKeyArray
) -> tuple[Float[Array, "batch neighbor_time neighbors dim"], Bool[Array, " batch"]]:
    """The segments of `num_neighbors` neighbors of each center, drawn from the
    eligible slots of its row, and whether the center is valid.

    `center_points` are indices into the flattened trajectories. Every drawn neighbor
    of an invalid center is replaced by the center itself.
    """
    # The asserts narrow the optional fields, which `SegmentData.build` sets together.
    assert data.table_indices is not None and data.eligible is not None
    assert data.num_neighbors is not None
    assert data.neighbor_rollout_steps is not None
    num_points = data.neighbor_rollout_steps + 1
    eligible = data.eligible[center_points]
    scores = jnp.where(eligible, jax.random.uniform(key, eligible.shape), -jnp.inf)
    _, slots = jax.lax.top_k(scores, data.num_neighbors)
    rows = data.table_indices[center_points]
    neighbor_points = jnp.take_along_axis(rows, slots, axis=1)
    # A valid center draws only eligible slots, whose scores are finite.
    valid = jnp.sum(eligible, axis=1) >= data.num_neighbors
    neighbor_points = jnp.where(valid[:, None], neighbor_points, center_points[:, None])
    neighbor_traj, neighbor_time = jnp.divmod(neighbor_points, data.u.shape[1])
    _, neighbors = jax.vmap(
        lambda traj, time: _segments(data.t, data.u, traj, time, num_points)
    )(neighbor_traj, neighbor_time)
    return jnp.swapaxes(neighbors, 1, 2), valid


def _segments(
    t: Float[Array | np.ndarray, " time"],
    u: Float[Array | np.ndarray, "samples time dim"],
    traj_idx: Int[Array, " batch"],
    time_idx: Int[Array, " batch"],
    num_points: int,
) -> tuple[Float[Array, "batch segment"], Float[Array, "batch segment dim"]]:
    """The segments of `get_trajectory_segments` for a batch of starting points."""
    return jax.vmap(get_trajectory_segments, in_axes=(None, None, 0, 0, None))(
        t, u, traj_idx, time_idx, num_points
    )


def _eligible_slots(
    u: Float[Array | np.ndarray, "samples time dim"],
    neighbor_table: NeighborTable,
    num_neighbors: int,
    neighbor_rollout_steps: int,
) -> Bool[np.ndarray, "centers max_neighbors"]:
    """Whether each slot of `neighbor_table` holds a neighbor whose trajectory has
    `neighbor_rollout_steps` later points, computed in NumPy.

    **Raises:**

    `ValueError` when the table does not have one row per point of `u`, or when
    `num_neighbors` exceeds its slots.
    """
    indices = np.asarray(neighbor_table.indices)
    counts = np.asarray(neighbor_table.counts)
    num_points = u.shape[0] * u.shape[1]
    num_centers, max_neighbors = indices.shape
    if num_centers != num_points:
        raise ValueError(
            f"The neighbor table has {num_centers} centers, but the trajectories have "
            f"{num_points} points."
        )
    if num_neighbors > max_neighbors:
        raise ValueError(
            f"num_neighbors {num_neighbors} exceeds the {max_neighbors} slots of a "
            "row of the neighbor table."
        )
    in_use = np.arange(max_neighbors) < counts[:, None]
    time_length = u.shape[1]
    has_future = indices % time_length + neighbor_rollout_steps < time_length
    return in_use & has_future
