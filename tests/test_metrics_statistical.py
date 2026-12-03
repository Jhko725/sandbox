"""The Gaussian filter behind the smoothed power spectrum, and the standardized power
spectrum."""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.ndimage as scimage
from neighborwatch.metrics.statistical import gaussian_filter1d, power_spectrum1d
from scipy.signal import square


jax.config.update("jax_enable_x64", True)


def test_gaussian_filter1d():
    """`gaussian_filter1d` smooths a square wave as SciPy's filter of that name does."""
    t = np.linspace(0, 1, 500, endpoint=False)
    waveform = square(2 * np.pi * 2 * t)
    waveform_scipy = scimage.gaussian_filter1d(waveform, 20)
    waveform_jax = gaussian_filter1d(jnp.asarray(waveform), 20)
    assert np.allclose(waveform_scipy, waveform_jax)


def test_standardized_power_spectrum_ignores_an_offset():
    """A sine of 5 cycles plus a constant offset has no power at the zero frequency
    after standardization, and its maximum is at the bin of 5 cycles."""
    t = np.arange(500) / 500
    signal = 3.0 + np.sin(2 * np.pi * 5 * t)
    spectrum = np.asarray(
        power_spectrum1d(jnp.asarray(signal), standardize=True, smoothing=None)
    )
    # The normalization by the sum divides by a total of order 1, so 1e-12 bounds the
    # zero-frequency power in the same units.
    assert spectrum[0] < 1e-12
    assert np.argmax(spectrum) == 5
