"""Batches of trajectory segments, with the neighbors of each segment's first point.

`SegmentLoader` yields one `Batch` for every method. Without a neighbor table a batch
holds the segments of its centers. With one, it also holds the segments of
`num_neighbors` neighbors of each center, drawn without replacement from the center's
stored neighbors whose trajectories continue for the neighbor rollout length.
"""

import abc
import math
from typing import Any, cast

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


BatchState = Any


class AbstractBatching(eqx.Module):
    """How the segments of a batch are chosen, as indices into all segments."""

    @property
    @abc.abstractmethod
    def batch_size(self) -> int | None:
        """The number of segments of a batch, or `None` when a batch holds them
        all."""

    @abc.abstractmethod
    def init(self, num_total_data: int) -> BatchState:
        """The state of the first batch, given the number of segments."""

    @abc.abstractmethod
    def generate_batch(
        self, batch_state: BatchState
    ) -> tuple[Int[Array, " batch"], BatchState]:
        """The segment indices of one batch, and the state of the next batch."""


class FullBatching(AbstractBatching):
    """Every segment in every batch."""

    @property
    def batch_size(self) -> None:
        """No fixed batch size: a batch holds every segment."""
        return None

    def init(self, num_total_data: int) -> BatchState:
        """The state: the number of segments."""
        return num_total_data

    def generate_batch(
        self, batch_state: BatchState
    ) -> tuple[Int[Array, " batch"], BatchState]:
        """Every segment index, in order."""
        num_total_data = batch_state_next = batch_state
        batch_data_indices = jnp.arange(num_total_data)
        return batch_data_indices, batch_state_next


class RandomSampleBatching(AbstractBatching):
    """`batch_size` segments drawn uniformly with replacement for every batch."""

    _batch_size: int = eqx.field(static=True)
    random_seed: int = eqx.field(static=True)

    def __init__(self, batch_size: int, *, random_seed: int):
        self._batch_size = batch_size
        self.random_seed = random_seed

    @property
    def batch_size(self) -> int:
        """The number of segments of a batch."""
        return self._batch_size

    def init(self, num_total_data: int) -> BatchState:
        """The state: the number of segments and a key from `random_seed`."""
        return num_total_data, jax.random.key(self.random_seed)

    def generate_batch(
        self, batch_state: BatchState
    ) -> tuple[Int[Array, " batch"], BatchState]:
        """`batch_size` uniform segment indices."""
        num_total_data, key = batch_state
        key, key_next = jax.random.split(key)
        batch_data_indices = jax.random.randint(
            key, (self.batch_size,), 0, num_total_data
        )
        batch_state_next = (num_total_data, key_next)
        return batch_data_indices, batch_state_next


class MiniBatching(AbstractBatching):
    """Consecutive slices of a permutation of the segments, epoch after epoch."""

    _batch_size: int = eqx.field(static=True)
    permute_initial: bool = eqx.field(static=True)
    permute_every_epoch: bool = eqx.field(static=True)
    drop_last: bool = eqx.field(static=True)
    random_seed: int = eqx.field(static=True)

    def __init__(
        self,
        batch_size: int,
        permute_initial: bool = True,
        permute_every_epoch: bool = False,
        drop_last: bool = True,
        *,
        random_seed: int,
    ):
        self._batch_size = batch_size
        self.permute_initial = permute_initial
        self.permute_every_epoch = permute_every_epoch
        self.drop_last = drop_last
        self.random_seed = random_seed

    @property
    def batch_size(self) -> int:
        """The number of segments of a batch."""
        return self._batch_size

    def init(self, num_total_data: int) -> BatchState:
        """The state: the order of the segments, the batch index and a key."""
        key, key_permute = jax.random.split(jax.random.key(self.random_seed))
        data_inds = (
            jax.random.permutation(key_permute, num_total_data)
            if self.permute_initial
            else jnp.arange(num_total_data)
        )
        minibatch_ind = 0
        return data_inds, minibatch_ind, key

    def batches_per_epoch(self, num_data_total: int) -> int:
        """The number of batches of one epoch."""
        round_fn = math.floor if self.drop_last else math.ceil
        return round_fn(num_data_total / self.batch_size)

    def generate_batch(
        self, batch_state: BatchState
    ) -> tuple[Int[Array, " batch"], BatchState]:
        """The next slice of the order, which is permuted again after the last one
        when `permute_every_epoch`."""
        data_inds, minibatch_ind, key = batch_state

        batch_data_indices = jax.lax.dynamic_slice_in_dim(
            data_inds,
            minibatch_ind,
            self.batch_size,
        )

        # Handle permutation and drop_last
        num_total_data = len(data_inds)
        if minibatch_ind + 1 == self.batches_per_epoch(num_total_data):
            if not self.drop_last:
                batch_data_indices = data_inds[minibatch_ind * self.batch_size :]
            minibatch_ind = 0
            if self.permute_every_epoch:
                key, key_permute = jax.random.split(key)
                data_inds = jax.random.permutation(key_permute, num_total_data)

        batch_state_next = (data_inds, minibatch_ind + 1, key)

        return batch_data_indices, batch_state_next


class Batch(eqx.Module):
    """One batch of segments, the same record for every method.

    **Fields:**

    - `ts`: the times of each center's segment.
    - `centers`: the states of each center's segment; the center is its first point.
    - `neighbors`: the segments of the drawn neighbors of each center, over the
        neighbor rollout length, or `None` when the loader has no neighbor table.
        `neighbors[b, :, k]` is the segment of the `k`-th neighbor of center `b`.
    - `valid`: whether each center has `num_neighbors` eligible neighbors. The
        neighbors of a center that is not valid hold the center's own segment and are
        not to be read. Without a neighbor table every center is valid.
    """

    ts: Float[Array, "batch time"]
    centers: Float[Array, "batch time dim"]
    neighbors: Float[Array, "batch neighbor_time neighbors dim"] | None
    valid: Bool[Array, " batch"]


class SegmentLoader(eqx.Module):
    """Batches of trajectory segments of fixed length, with the neighbors of each
    center when a neighbor table is given.

    A segment starts at any point of a trajectory that has `rollout_steps` later
    points; that point is the segment's center, and the segment has
    `rollout_steps + 1` points. A stored neighbor of a center is eligible when its own
    trajectory has `neighbor_rollout_steps` later points, so that its segment over the
    neighbor rollout exists (decision 10.22). A center is
    valid when it has at least `num_neighbors` eligible neighbors. A draw scores every
    slot of the center's row with a uniform random number, sets the score of an unused
    or ineligible slot to minus infinity, and takes the `num_neighbors` slots of the
    highest scores. The drawn neighbors of a valid center are then a uniform random
    subset of its eligible neighbors, without repeats.

    The loader state is the batching state and a key, which `init(key)` takes and
    every batch splits.

    **Fields:**

    - `t`: the times, which the trajectories share.
    - `u`: the states of each trajectory.
    - `rollout_steps`: the number of time steps of a center's segment, one less than
        its number of points.
    - `batch_strategy`: how the centers of a batch are chosen.
    - `neighbor_table`: the neighbor table of `u`, or `None`.
    - `num_neighbors`: the number of neighbors drawn for each center, or `None`
        without a table.
    - `neighbor_rollout_steps`: the number of time steps of a neighbor's segment,
        one less than its number of points, at most `rollout_steps`, or `None` without
        a table.
    - `eligible`: whether each slot of the table holds an eligible neighbor of its
        center, computed at construction; `None` without a table.
    """

    t: Float[np.ndarray, " time"]
    u: Float[np.ndarray, "samples time dim"]
    rollout_steps: int
    batch_strategy: AbstractBatching
    neighbor_table: NeighborTable | None
    num_neighbors: int | None
    neighbor_rollout_steps: int | None
    eligible: Bool[np.ndarray, "centers max_neighbors"] | None

    def __init__(
        self,
        t: Float[np.ndarray, " time"],
        u: Float[np.ndarray, "samples time dim"],
        rollout_steps: int,
        batch_strategy: AbstractBatching,
        *,
        neighbor_table: NeighborTable | None = None,
        num_neighbors: int | None = None,
        neighbor_rollout_steps: int | None = None,
    ):
        """**Raises:**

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
        self.t = t
        self.u = u
        self.rollout_steps = rollout_steps
        self.batch_strategy = batch_strategy
        self.neighbor_table = neighbor_table
        self.num_neighbors = num_neighbors
        self.neighbor_rollout_steps = neighbor_rollout_steps
        self.eligible = None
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
            self.eligible = _eligible_slots(
                u, neighbor_table, num_neighbors, neighbor_rollout_steps
            )

    @property
    def num_segments_per_traj(self) -> int:
        """The number of segments that start in one trajectory."""
        return self.u.shape[1] - self.rollout_steps

    @property
    def num_total_segments(self) -> int:
        """The number of segments of all trajectories."""
        return self.u.shape[0] * self.num_segments_per_traj

    @property
    def batch_size(self) -> int:
        """The number of centers of a batch."""
        batch_size = self.batch_strategy.batch_size
        if batch_size is None:
            return self.num_total_segments
        else:
            return batch_size

    @property
    def num_batches(self) -> int:
        """Number of batches required to cover (on average) the entire dataset.

        This number is always rounded up to the nearest integer."""
        return math.ceil(self.num_total_segments / self.batch_size)

    def linear_to_sample_indices(
        self, linear_indices: Int[Array, " batch"]
    ) -> tuple[Int[Array, " batch"], Int[Array, " batch"]]:
        """The trajectory and the starting step of each segment index."""
        return jnp.divmod(linear_indices, self.num_segments_per_traj)

    def init(self, key: PRNGKeyArray) -> tuple[BatchState, PRNGKeyArray]:
        """The loader state of the first batch: the batching state and `key`, which the
        neighbor draws split."""
        return self.batch_strategy.init(self.num_total_segments), key

    def load_batch(
        self, loader_state: tuple[BatchState, PRNGKeyArray]
    ) -> tuple[Batch, tuple[BatchState, PRNGKeyArray]]:
        """One batch, and the loader state of the next one.

        **Arguments:**

        - `loader_state`: the state from `init` or from the previous call.

        **Returns:**

        The batch and the next state.
        """
        batch_state, key = loader_state
        linear_indices, batch_state_next = self.batch_strategy.generate_batch(
            batch_state
        )
        key_draw, key_next = jax.random.split(key)
        traj_idx, time_idx = self.linear_to_sample_indices(linear_indices)
        ts, centers = _segments(
            self.t, self.u, traj_idx, time_idx, self.rollout_steps + 1
        )
        if self.neighbor_table is None:
            neighbors = None
            valid = jnp.ones(ts.shape[0], dtype=bool)
        else:
            center_points = traj_idx * self.u.shape[1] + time_idx
            neighbors, valid = self._draw_neighbors(center_points, key_draw)
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        batch = cast(
            Batch, Batch(ts=ts, centers=centers, neighbors=neighbors, valid=valid)
        )
        return batch, (batch_state_next, key_next)

    def _draw_neighbors(
        self, center_points: Int[Array, " batch"], key: PRNGKeyArray
    ) -> tuple[
        Float[Array, "batch neighbor_time neighbors dim"], Bool[Array, " batch"]
    ]:
        """The segments of `num_neighbors` neighbors of each center, drawn from the
        eligible slots of its row, and whether the center is valid.

        `center_points` are indices into the flattened trajectories. Every drawn
        neighbor of an invalid center is replaced by the center itself.
        """
        # The asserts narrow the optional fields, which __init__ sets together.
        assert self.neighbor_table is not None and self.eligible is not None
        assert self.num_neighbors is not None
        assert self.neighbor_rollout_steps is not None
        num_points = self.neighbor_rollout_steps + 1
        eligible = jnp.asarray(self.eligible)[center_points]
        scores = jnp.where(eligible, jax.random.uniform(key, eligible.shape), -jnp.inf)
        _, slots = jax.lax.top_k(scores, self.num_neighbors)
        rows = self.neighbor_table.indices[center_points]
        neighbor_points = jnp.take_along_axis(rows, slots, axis=1)
        # A valid center draws only eligible slots, whose scores are finite.
        valid = jnp.sum(eligible, axis=1) >= self.num_neighbors
        neighbor_points = jnp.where(
            valid[:, None], neighbor_points, center_points[:, None]
        )
        neighbor_traj, neighbor_time = jnp.divmod(neighbor_points, self.u.shape[1])
        _, neighbors = jax.vmap(
            lambda traj, time: _segments(self.t, self.u, traj, time, num_points)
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
    u: Float[np.ndarray, "samples time dim"],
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
