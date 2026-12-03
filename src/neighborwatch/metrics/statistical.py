"""The smoothed power spectrum of a scalar signal and the spectral Hellinger distance
of two time series."""

import jax
import jax.numpy as jnp
from jax.scipy.signal import correlate
from jaxtyping import Array, Float


def gaussian_kernel_1d(sigma: float | int, radius: int) -> Float[Array, " width"]:
    """The normalized Gaussian kernel of `gaussian_filter1d`, at the integer offsets
    from `-radius` to `radius`.

    The implementation parallels that of `scipy.ndimage` at
    https://github.com/scipy/scipy/blob/v1.16.2/scipy/ndimage/_filters.py#L656.

    **Arguments:**

    - `sigma`: the standard deviation of the Gaussian, in samples.
    - `radius`: the largest offset of the kernel.

    **Returns:**

    The kernel, of length ``2 * radius + 1``, summing to 1.
    """
    x = jnp.arange(-radius, radius + 1)
    sigma2 = sigma * sigma
    phi_x = jnp.exp(-0.5 * x**2 / sigma2)
    return phi_x / jnp.sum(phi_x)


def gaussian_filter1d(
    x: Float[Array, " N"], sigma: float | int, truncate: float = 4.0
) -> Float[Array, " N"]:
    """The signal `x` smoothed by a Gaussian kernel, as
    `scipy.ndimage.gaussian_filter1d` smooths it with `order=0` and `mode="reflect"`.

    `jax.scipy.signal.correlate` has no reflecting padding, so the signal is padded by
    `jnp.pad` before the correlation.

    **Arguments:**

    - `x`: the signal.
    - `sigma`: the standard deviation of the kernel, in samples.
    - `truncate`: the radius of the kernel in units of `sigma`.

    **Returns:**

    The smoothed signal, of the length of `x`.
    """
    radius = int(truncate * sigma + 0.5)
    weights = gaussian_kernel_1d(sigma, radius)[::-1]
    x_padded = jnp.pad(x, (radius, radius), mode="reflect")

    return correlate(x_padded, weights, mode="valid", method="fft")


def power_spectrum1d(
    x: Float[Array, " N"], standardize: bool = True, smoothing: int | None = 20
) -> Float[Array, " N//2+1"]:
    """The power spectrum of a real signal, smoothed and normalized to sum to 1.

    The power at each frequency of `jnp.fft.rfft` is ``2 * abs(X)**2 / N``. The
    spectrum is smoothed by `gaussian_filter1d` and divided by its sum.

    **Arguments:**

    - `x`: the signal.
    - `standardize`: whether to subtract the mean of `x` and divide by its standard
        deviation first.
    - `smoothing`: the standard deviation of the smoothing kernel, in frequency bins;
        no smoothing when `None`.

    **Returns:**

    The normalized power at each frequency of `jnp.fft.rfft`.
    """
    if standardize:
        x = (x - jnp.mean(x)) / jnp.std(x)
    x_fft = jnp.fft.rfft(x)
    ps = 2 * jnp.abs(x_fft) ** 2 / len(x)
    if smoothing is not None:
        ps = gaussian_filter1d(ps, smoothing)
    return ps / jnp.sum(ps)


def hellinger_distance(
    p: Float[Array, " N"], q: Float[Array, " N"]
) -> Float[Array, ""]:
    """The Hellinger distance ``sqrt(1 - sum(sqrt(p * q)))`` of two discrete
    distributions.

    The argument of the outer square root is clamped at 0: rounding can make the sum
    of a normalized distribution against itself exceed 1 by an ulp, as the nine
    weights `1/9` do in float64, and the square root of the negative remainder would
    be NaN.

    **Arguments:**

    - `p`: the first distribution, nonnegative and summing to 1.
    - `q`: the second distribution, on the same support.

    **Returns:**

    The Hellinger distance.
    """
    return jnp.sqrt(jnp.maximum(1 - jnp.sum(jnp.sqrt(p * q)), 0))


def mean_spectral_hellinger_distance(
    x1: Float[Array, "time dim"],
    x2: Float[Array, "time dim"],
    standardize: bool = True,
    smoothing: int | None = 20,
) -> Float[Array, ""]:
    """The Hellinger distance of the power spectra of two time series, averaged over
    the state dimensions.

    Each dimension of each series gets the power spectrum of `power_spectrum1d`, and
    the Hellinger distance of the two spectra of a dimension is averaged over the
    dimensions. For a batch of series, `jax.vmap` this function over the batch axis and
    average the result.

    The power spectrum is smoothed before the distance, as in the code of the
    Durstewitz group ([1], [2]). The `dysts` library [3] estimates the spectrum with
    `scipy.signal.welch` instead; the smoothed spectrum has fewer parameters and is
    simpler to write in JAX.

    [1] https://github.com/DurstewitzLab/DynaMix-python/blob/main/src/dynamix/metrics/metrics.py#L83
    [2] https://github.com/DurstewitzLab/ChaosRNN/blob/main/evaluation/pse.py#L65
    [3] https://github.com/GilpinLab/dysts/blob/master/dysts/metrics.py#L922

    **Arguments:**

    - `x1`: the first time series.
    - `x2`: the second time series.
    - `standardize`: passed to `power_spectrum1d`.
    - `smoothing`: passed to `power_spectrum1d`.

    **Returns:**

    The mean spectral Hellinger distance.
    """

    def _spectral_hellinger_1d(
        x1_: Float[Array, " time"], x2_: Float[Array, " time"]
    ) -> Float[Array, ""]:
        """The Hellinger distance of the power spectra of two scalar series."""
        ps1 = power_spectrum1d(x1_, standardize=standardize, smoothing=smoothing)
        ps2 = power_spectrum1d(x2_, standardize=standardize, smoothing=smoothing)
        return hellinger_distance(ps1, ps2)

    return jnp.mean(jax.vmap(_spectral_hellinger_1d, in_axes=-1)(x1, x2), axis=0)
