"""Distances between two empirical distributions given by samples."""

import jax
import jax.numpy as jnp
import ott
from jaxtyping import Array, Float


@jax.jit
def maximum_mean_discrepancy(
    x: Float[Array, "batch dim *rest"],
    y: Float[Array, "batch dim *rest"],
    # `jax.jit` passes the bandwidths to the traced function as scalar arrays.
    bandwidth: tuple[float | Float[Array, ""], ...] = (0.2, 0.5, 0.9, 1.3),
) -> Float[Array, ""]:
    """The empirical maximum mean discrepancy (MMD) of two samples of equal size, with
    a multiscale inverse multiquadric kernel.

    The kernel of two points at the squared distance `d` is the sum over the bandwidths
    `a` of ``a**2 / (a**2 + d)``. The result is the V-statistic: the mean of the kernel
    within `x` plus the mean within `y`, minus twice the mean between them, with the
    diagonal terms included. The lower the result, the more the samples support one
    distribution. The implementation is adapted from the DySLIM code of Schiff et al.
    2024 (ICML), at
    https://github.com/google-research/swirl-dynamics/blob/main/swirl_dynamics/projects/ergodic/measure_distances.py.

    **Arguments:**

    - `x`: the first sample; the axes after the first are flattened into one.
    - `y`: the second sample, of the same shape as `x`.
    - `bandwidth`: the bandwidths of the multiscale kernel.

    **Returns:**

    The MMD.
    """
    # Samples x and y are of size `batch_size x state_space_dim`, e.g. for Lorenz
    # system `state_space_dim` is `3`, for KS it is `xspan x 1`, for NS it is
    # `h x w x 1`.
    # These arrays are then reshaped to be order two with shape
    # `batch_size x state_space_dim_flattened`.
    x = x.reshape((x.shape[0], -1))
    y = y.reshape((y.shape[0], -1))
    xx, yy, zz = jnp.matmul(x, x.T), jnp.matmul(y, y.T), jnp.matmul(x, y.T)
    rx = jnp.broadcast_to(jnp.expand_dims(jnp.diag(xx), axis=0), xx.shape)
    ry = jnp.broadcast_to(jnp.expand_dims(jnp.diag(yy), axis=0), yy.shape)

    dxx = rx.T + rx - 2.0 * xx
    dyy = ry.T + ry - 2.0 * yy
    dxy = rx.T + ry - 2.0 * zz

    xx, yy, xy = (jnp.zeros_like(xx), jnp.zeros_like(xx), jnp.zeros_like(xx))

    # Multiscale bandwisth.
    for a in bandwidth:
        xx += a**2 * (a**2 + dxx) ** -1
        yy += a**2 * (a**2 + dyy) ** -1
        xy += a**2 * (a**2 + dxy) ** -1

    # TODO: We may want to use jnp.sqrt here; see [2].
    return jnp.mean(xx + yy - 2.0 * xy)


@jax.jit
def sinkhorn_divergence(
    p: Float[Array, "num_p dim"], q: Float[Array, "num_q dim"]
) -> Float[Array, ""]:
    """The Sinkhorn divergence of two samples, with the default settings of ott-jax.

    The divergence stays well defined for distributions whose supports do not overlap.
    The cost is the squared Euclidean distance of `ott.geometry.pointcloud.PointCloud`,
    and the regularization `epsilon` is ott-jax's default, 0.05 times the standard
    deviation of the cost matrix. The implementation is from the DySLIM code of Schiff
    et al. 2024 (ICML), at
    https://github.com/google-research/swirl-dynamics/blob/main/swirl_dynamics/projects/ergodic/measure_distances.py.

    **Arguments:**

    - `p`: the first sample, one point per row.
    - `q`: the second sample, one point per row.

    **Returns:**

    The Sinkhorn divergence.
    """
    return ott.tools.sinkhorn_divergence.sinkhorn_divergence(
        ott.geometry.pointcloud.PointCloud,  # geom,
        p,  # geom.x,
        q,  # geom.y,
        static_b=False,
    )[0]


@jax.jit
def sinkhorn(
    x: Float[Array, "num_x dim"], y: Float[Array, "num_y dim"]
) -> Float[Array, ""]:
    """The Sinkhorn divergence of two samples, with a regularization relative to the
    spread of the cost.

    The cost is the squared Euclidean distance of `ott.geometry.pointcloud.PointCloud`,
    and the regularization `epsilon` is the standard deviation of the cost matrix. The
    Sinkhorn iterations run in the log domain, for at most 2000 iterations, to the
    threshold 0.001 of ott-jax.

    **Arguments:**

    - `x`: the first sample, one point per row.
    - `y`: the second sample, one point per row.

    **Returns:**

    The Sinkhorn divergence.
    """
    return ott.tools.sinkhorn_divergence.sinkhorn_divergence(
        ott.geometry.pointcloud.PointCloud,
        x=x,
        y=y,
        epsilon=1.0,
        relative_epsilon="std",
        solve_kwargs={"lse_mode": True, "max_iterations": 2000, "threshold": 0.001},
    )[0]
