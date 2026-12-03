"""The valid prediction time of each trajectory, on arrays whose error is written out
per time."""

import jax
import jax.numpy as jnp
import numpy as np
from neighborwatch.metrics import valid_prediction_time


jax.config.update("jax_enable_x64", True)


def test_valid_prediction_time_on_hand_built_arrays():
    """Of two trajectories of dimension 2, the first exceeds the threshold 0.3 between
    the times 2.5 and 3.0, and the second never exceeds it.

    The error at a time is the Euclidean norm of the difference over the square root of
    the dimension, so a difference `(a, b)` has the error ``sqrt((a**2 + b**2) / 2)``.
    The second trajectory's difference `(0.4, 0.0)` has the norm 0.4 but the error 0.28,
    so a threshold on the plain norm would make it cross. The times start at 1.0, and
    the valid prediction time is measured from there.
    """
    t = jnp.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    differences = jnp.array(
        [
            # Errors 0, 0.1, 0.2, 0.224, 0.354, 0.707: the first above 0.3 is at 3.0.
            [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.1], [0.3, 0.4], [0.6, 0.8]],
            # Errors 0, 0.1, 0.283, 0.2, 0.1, 0: none above 0.3.
            [[0.0, 0.0], [0.1, 0.1], [0.4, 0.0], [0.2, 0.2], [0.1, 0.1], [0.0, 0.0]],
        ]
    )
    x_true = jnp.stack([jnp.stack([t, -2.0 * t], axis=-1)] * 2)
    x_pred = x_true + differences

    times, crossed = valid_prediction_time(t, x_true, x_pred, 0.3)

    # The first trajectory's last time before the crossing is 2.5, which is 1.5 after
    # the first time; the second keeps the last time, 3.5, which is 2.5 after it.
    np.testing.assert_array_equal(np.asarray(times), [1.5, 2.5])
    np.testing.assert_array_equal(np.asarray(crossed), [True, False])
