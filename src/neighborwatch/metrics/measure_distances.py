"""Distances between two empirical distributions given by samples.

`gaussian_mixture_kl_divergence` follows the four stages of
`docs/design/kl-divergence.md` § 3: drawing points from the mixture of `p`, evaluating
the two log densities, flooring the density of `q`, and averaging the log ratio.
"""

import math

import jax
import jax.numpy as jnp
import ott
from jaxtyping import Array, Float, PRNGKeyArray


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


def _log_mixture_density(
    z: Float[Array, " dim"],
    centers: Float[Array, "num_centers dim"],
    variance: float | Float[Array, ""],
) -> Float[Array, ""]:
    """The logarithm of the density at `z` of the mixture of isotropic Gaussians of
    variance `variance`, one of uniform weight at each row of `centers`."""
    num_centers, dim = centers.shape
    squared_distances = jnp.sum((z - centers) ** 2, axis=-1)
    return (
        jax.scipy.special.logsumexp(-squared_distances / (2 * variance))
        - math.log(num_centers)
        - dim / 2 * jnp.log(2 * jnp.pi * variance)
    )


def gaussian_mixture_kl_divergence(
    p: Float[Array, "num_p dim"],
    q: Float[Array, "num_q dim"],
    key: PRNGKeyArray,
    *,
    num_samples: int,
    variance: float | Float[Array, ""],
    floor: float | Float[Array, ""],
) -> Float[Array, ""]:
    """The Monte Carlo estimate of the KL divergence of the Gaussian mixture of `q` from
    that of `p`, as `estimate_kl_divergence` of dysts computes it.

    Each sample becomes a mixture with one isotropic Gaussian of covariance
    `variance * I` and uniform weight at each point. The estimate is the mean, over
    `num_samples` points drawn from the mixture of `p`, of `log p - max(log q,
    log(floor))`, in nats. The port is of `dysts/metrics.py`, lines 639-764, at commit
    `ee0a0e04a4a577773eb59f2e561e50950dead9c1` of dysts (Gilpin 2026), whose docstring
    cites Hess et al. 2023. It differs from dysts in two ways: the draws follow `key`,
    and the densities are evaluated in the log domain with `logsumexp`, so they do not
    underflow far from the samples. The derivation, the floor in the log domain and the
    bounds are in `docs/design/kl-divergence.md`.

    The points are processed one at a time, so the memory is that of one point against
    both samples. The function carries no jit: a caller that jits it marks
    `num_samples` static, since it sets a shape.

    **Arguments:**

    - `p`: the first sample, one point per row; the points are drawn from its mixture.
    - `q`: the second sample, one point per row, of the dimension of `p`.
    - `key`: the PRNG key of the draws.
    - `num_samples`: the number of points drawn from the mixture of `p`.
    - `variance`: the variance of each Gaussian component, not its standard deviation.
    - `floor`: the density below which the density of the mixture of `q` is raised.

    **Returns:**

    The estimated KL divergence.
    """
    component_key, normal_key = jax.random.split(key)
    components = jax.random.randint(component_key, (num_samples,), 0, p.shape[0])
    noise = jax.random.normal(normal_key, (num_samples, p.shape[1]), dtype=p.dtype)
    points = p[components] + jnp.sqrt(variance) * noise

    def log_ratio(z: Float[Array, " dim"]) -> Float[Array, ""]:
        log_p = _log_mixture_density(z, p, variance)
        log_q = _log_mixture_density(z, q, variance)
        return log_p - jnp.maximum(log_q, jnp.log(floor))

    return jnp.mean(jax.lax.map(log_ratio, points))
