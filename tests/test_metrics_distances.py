"""The Gaussian-mixture KL divergence: the closed form of two single points, a sample
against itself, the key, and the floor (`docs/design/kl-divergence.md` § 5)."""

import jax
import jax.numpy as jnp
import numpy as np
from helpers import TOL
from neighborwatch.metrics import gaussian_mixture_kl_divergence


jax.config.update("jax_enable_x64", True)


def test_kl_divergence_of_two_points_matches_the_closed_form():
    """For one point `a` in `p` and one point `b` in `q`, the divergence is
    `sum((a - b)**2) / (2 * variance)`; the estimate from 20,000 samples agrees with it
    within four standard errors of the log ratio."""
    a = np.array([0.3, -1.2, 0.5])
    b = np.array([1.1, 0.4, -0.2])
    # A variance other than 1 tells the variance from the standard deviation.
    variance = 0.7
    num_samples = 20_000
    estimate = gaussian_mixture_kl_divergence(
        jnp.asarray(a[None]),
        jnp.asarray(b[None]),
        jax.random.key(0),
        num_samples=num_samples,
        variance=variance,
        floor=1e-10,
    )
    expected = np.sum((a - b) ** 2) / (2 * variance)
    # The log ratio of two Gaussians at points drawn from the first, written out:
    # (|x - b|**2 - |x - a|**2) / (2 * variance).
    rng = np.random.default_rng(0)
    x = a + np.sqrt(variance) * rng.standard_normal((num_samples, a.size))
    log_ratios = (np.sum((x - b) ** 2, -1) - np.sum((x - a) ** 2, -1)) / (2 * variance)
    standard_error = np.std(log_ratios) / np.sqrt(num_samples)
    assert abs(float(estimate) - expected) < TOL["kl_sampling_sigmas"] * standard_error


def test_kl_divergence_of_a_sample_with_itself_is_zero():
    """The divergence of a sample of 50 points with itself is 0."""
    p = jnp.asarray(np.random.default_rng(1).standard_normal((50, 3)))
    divergence = gaussian_mixture_kl_divergence(
        p, p, jax.random.key(1), num_samples=1000, variance=1.0, floor=1e-10
    )
    assert abs(float(divergence)) < TOL["kl_self"]


def test_kl_divergence_is_a_function_of_the_key():
    """Two calls with one key agree exactly, and two keys give different estimates."""
    rng = np.random.default_rng(2)
    p = jnp.asarray(rng.standard_normal((40, 3)))
    q = jnp.asarray(rng.standard_normal((30, 3)) + 0.5)

    def divergence(key: jax.Array) -> float:
        return float(
            gaussian_mixture_kl_divergence(
                p, q, key, num_samples=1000, variance=1.0, floor=1e-10
            )
        )

    assert divergence(jax.random.key(3)) == divergence(jax.random.key(3))
    assert divergence(jax.random.key(3)) != divergence(jax.random.key(4))


def test_floor_bounds_the_divergence_of_samples_far_apart():
    """For one point `a` in `p` and one point `b` in `q` far apart, the density of `q`
    is the floor at every sample, so the divergence is finite and equals the mean log
    density of `p` minus `log(floor)`: in dimension `d`, its expectation is
    `-d / 2 * (log(2 * pi * variance) + 1) - log(floor)`, and the log density of `p`
    is a constant minus half a chi-squared variable of `d` degrees of freedom, whose
    standard deviation is `sqrt(d / 2)`."""
    dim, variance, floor, num_samples = 3, 1.0, 1e-10, 1000
    a = jnp.zeros((1, dim))
    b = jnp.full((1, dim), 1000.0)
    divergence = float(
        gaussian_mixture_kl_divergence(
            a,
            b,
            jax.random.key(5),
            num_samples=num_samples,
            variance=variance,
            floor=floor,
        )
    )
    expected = -dim / 2 * (np.log(2 * np.pi * variance) + 1) - np.log(floor)
    standard_error = np.sqrt(dim / 2 / num_samples)
    assert np.isfinite(divergence)
    assert abs(divergence - expected) < TOL["kl_sampling_sigmas"] * standard_error
