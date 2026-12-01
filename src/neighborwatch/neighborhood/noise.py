"""The noise level of a training set, estimated from differences along time.

A difference of order k along time removes a polynomial trend of degree k - 1 from a
trajectory and leaves the noise, scaled by the norm of the difference's coefficients.
Dividing by that norm gives a series whose standard deviation is the noise's where the
signal is smooth on the scale of a step. A robust scale of that series is the estimate.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float


# The factor that makes the median absolute deviation a consistent estimate of the
# standard deviation of a Gaussian: 1 / Phi^{-1}(3/4), since half of the mass of a
# standard Gaussian lies within Phi^{-1}(3/4) = 0.6745 of its median.
_MAD_TO_STANDARD_DEVIATION = 1.4826


@dataclass(frozen=True)
class NoiseLevel:
    """The noise standard deviation of a set of trajectories, estimated twice.

    **Fields:**

    - `second_order`: the estimate from second differences, which the inner radius
        uses.
    - `third_order`: the estimate from third differences, kept as a check. The two
        agree where the signal is smooth on the scale of a step.
    """

    second_order: float
    third_order: float

    def relative_spread(self) -> float:
        """The difference of the two estimates relative to the third-order one."""
        return abs(self.second_order - self.third_order) / self.third_order


def _robust_scale(
    differences: Float[np.ndarray, "trajectories time dim"],
) -> float:
    """The median absolute deviation of each trajectory and coordinate along time,
    times 1.4826, averaged over coordinates and trajectories.

    The median absolute deviation is a robust estimate of scale (Hampel 1974).
    """
    median = np.median(differences, axis=1, keepdims=True)
    deviation = np.median(np.abs(differences - median), axis=1)
    return float(np.mean(_MAD_TO_STANDARD_DEVIATION * deviation))


def estimate_noise_level(u: Float[np.ndarray, "trajectories time dim"]) -> NoiseLevel:
    """Estimate the standard deviation of additive noise on trajectories.

    The second difference `(u[i-1] - 2 u[i] + u[i+1]) / sqrt(6)` and the third
    difference `(-u[i-1] + 3 u[i] - 3 u[i+1] + u[i+2]) / sqrt(20)` along time have the
    noise's standard deviation for independent noise of equal variance and a signal
    that is locally a polynomial of degree one or two. The scale of each is the median
    absolute deviation of each trajectory and coordinate, times 1.4826, averaged over
    coordinates and trajectories. The estimate assumes a uniform time step.

    The estimate of a noise variance from second differences of an equally spaced
    series is that of Gasser et al. 1986. Dai et al. 2017 use difference sequences of
    higher order for the same estimate, and the third-order sequence here is one of
    them.

    **Arguments:**

    - `u`: the trajectories, with at least four time points.

    **Returns:**

    The two estimates as a `NoiseLevel`.
    """
    u = np.asarray(u)
    if u.shape[1] < 4:
        raise ValueError(
            f"A third difference needs at least 4 time points, got {u.shape[1]}."
        )
    second = (u[:, :-2] - 2 * u[:, 1:-1] + u[:, 2:]) / np.sqrt(6)
    third = (-u[:, :-3] + 3 * u[:, 1:-2] - 3 * u[:, 2:-1] + u[:, 3:]) / np.sqrt(20)
    return NoiseLevel(
        second_order=_robust_scale(second), third_order=_robust_scale(third)
    )
