"""The relative error of a prediction in a vector or a matrix norm."""

import jax.numpy as jnp
from jaxtyping import Array, Float


def relative_error_norm(
    y_pred: Float[Array, " batch *rest"],
    y_true: Float[Array, " batch *rest"],
    axis: int | tuple[int, int] = -1,
    ord: int | None = None,
) -> Float[Array, "..."]:
    """The norm of the error over the norm of the true value, along `axis`.

    **Arguments:**

    - `y_pred`: the predicted values.
    - `y_true`: the true values.
    - `axis`: the axis of a vector norm, or the two axes of a matrix norm.
    - `ord`: the order of the norm, as in `jnp.linalg.norm`.

    **Returns:**

    The relative error, with the axes of `axis` removed.
    """
    norm_true = jnp.linalg.norm(y_true, ord=ord, axis=axis)
    norm_err = jnp.linalg.norm(y_pred - y_true, ord=ord, axis=axis)
    return norm_err / norm_true
