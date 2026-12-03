"""Metrics that compare a predicted trajectory with the true one state by state."""

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


def cosine_similarity(
    x_true: Float[Array, "batch time dim"],
    x_pred: Float[Array, "batch time dim"],
    axis: int = 0,
) -> Float[Array, " time"]:
    """The cosine similarity of the true and the predicted states at each time,
    averaged over trajectories.

    Both arrays are centered on the mean of the true states over trajectories at each
    time. The cosine similarity of each trajectory's centered states is taken over the
    state dimension, and the mean over trajectories is returned.

    **Arguments:**

    - `x_true`: the true states.
    - `x_pred`: the predicted states.
    - `axis`: not used in the computation, which always centers and averages over the
        first axis; anything other than an `int` raises.

    **Returns:**

    The mean cosine similarity at each time.

    **Raises:**

    `ValueError` when `axis` is not an `int`.
    """
    if not isinstance(axis, int):
        raise ValueError("axis must only be an integer!")
    x_mean = jnp.mean(x_true, axis=0)
    x = x_true - x_mean
    y = x_pred - x_mean
    xy = jnp.vecdot(x, y, axis=-1)
    x_norm = jnp.linalg.norm(x, axis=-1)
    y_norm = jnp.linalg.norm(y, axis=-1)
    return jnp.mean(xy / (x_norm * y_norm), axis=0)


def mean_squared_error(
    x: Float[Array, "..."],
    y: Float[Array, "..."],
    axis: int | tuple[int, ...] = 0,
) -> Float[Array, "..."]:
    """The mean of the squared difference of two arrays along `axis`.

    **Arguments:**

    - `x`, `y`: the two arrays, which broadcast against each other.
    - `axis`: the axis, or the tuple of axes, to average over.

    **Returns:**

    The mean squared difference, with the axes of `axis` removed.
    """
    return jnp.mean((x - y) ** 2, axis=axis)


def root_mean_square_error(
    x_true: Float[Array, "batch time dim"],
    x_pred: Float[Array, "batch time dim"],
) -> Float[Array, " time"]:
    """The root mean square error over the state dimension at each time, averaged over
    trajectories.

    The root mean square over the state dimension of a difference is its Euclidean norm
    over the square root of the dimension, the error that `valid_prediction_time`
    thresholds.

    **Arguments:**

    - `x_true`: the true states.
    - `x_pred`: the predicted states.

    **Returns:**

    The mean over trajectories of the error at each time.
    """
    return jnp.mean(jnp.sqrt(jnp.mean((x_true - x_pred) ** 2, axis=-1)), axis=0)


def valid_prediction_time(
    t: Float[Array, " time"],
    x_true: Float[Array, "batch time dim"],
    x_pred: Float[Array, "batch time dim"],
    threshold: float,
) -> tuple[Float[Array, " batch"], Bool[Array, " batch"]]:
    """The valid prediction time of each trajectory: how long its prediction stays
    within `threshold` of the true states.

    The error of a trajectory at a time is the Euclidean norm of the difference of the
    states over the square root of the dimension. The valid prediction time is the last
    time before the error first exceeds `threshold`, measured from `t[0]`. A trajectory
    whose error never exceeds `threshold` gets the last time, `t[-1] - t[0]`. A
    trajectory whose error exceeds `threshold` already at `t[0]` gets 0.

    **Arguments:**

    - `t`: the times of the states, increasing.
    - `x_true`: the true states.
    - `x_pred`: the predicted states.
    - `threshold`: the largest error that a valid prediction may have.

    **Returns:**

    The valid prediction time of each trajectory, in the units of `t`, and whether the
    error of each trajectory exceeds `threshold` at some time.
    """
    error = jnp.sqrt(jnp.mean((x_true - x_pred) ** 2, axis=-1))
    exceeds = error > threshold
    crossed = jnp.any(exceeds, axis=-1)
    first_exceeding = jnp.argmax(exceeds, axis=-1)
    last_valid = jnp.where(crossed, jnp.maximum(first_exceeding - 1, 0), t.shape[0] - 1)
    return t[last_valid] - t[0], crossed
