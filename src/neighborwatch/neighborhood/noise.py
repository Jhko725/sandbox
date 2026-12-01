"""The noise level of a training set, estimated from differences along time.

A difference of order k along time removes a polynomial trend of degree k - 1 from a
trajectory and leaves the noise, scaled by the norm of the difference's coefficients.
Dividing by that norm gives a series whose standard deviation is the noise's where the
signal is smooth on the scale of a step. A robust scale of that series is the estimate.
"""

import math

import numpy as np
from jaxtyping import Float


# The factor that makes the median absolute deviation a consistent estimate of the
# standard deviation of a Gaussian: 1 / Phi^{-1}(3/4), since half of the mass of a
# standard Gaussian lies within Phi^{-1}(3/4) = 0.6745 of its median.
_MAD_TO_STANDARD_DEVIATION = 1.4826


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


def estimate_noise_level(
    u: Float[np.ndarray, "trajectories time dim"], *, order: int
) -> float:
    """Estimate the standard deviation of additive noise on trajectories from their
    differences of order `order` along time.

    The difference of order `k` has the binomial coefficients of `(1 - x)**k`, such
    as `u[i] - 2 u[i+1] + u[i+2]` at order 2, and the sum of their squares is the
    central binomial coefficient `C(2 k, k)`: 6 at order 2 and 20 at order 3. Divided
    by its square root, the difference has the noise's standard deviation for
    independent noise of equal variance and a signal that is locally a polynomial of
    degree `k - 1`. The estimate is the median absolute deviation of each trajectory
    and coordinate of that series, times 1.4826, averaged over coordinates and
    trajectories. It assumes a uniform time step.

    The estimate of a noise variance from second differences of an equally spaced
    series is that of Gasser et al. 1986. Dai et al. 2017 use difference sequences of
    higher order for the same estimate, and the binomial sequence of order 3 is one of
    them. Two orders agree where the signal is smooth on the scale of a step.

    **Arguments:**

    - `u`: the trajectories, with more than `order` time points.
    - `order`: the order of the difference, at least 1.

    **Returns:**

    The estimate of the noise standard deviation.

    **Raises:**

    `ValueError` when `order` is below 1, or when the trajectories have too few time
    points for one difference of that order.
    """
    u = np.asarray(u)
    if order < 1:
        raise ValueError(
            f"The order of the difference must be at least 1, got {order}."
        )
    if u.shape[1] <= order:
        raise ValueError(
            f"A difference of order {order} needs at least {order + 1} time points, "
            f"got {u.shape[1]}."
        )
    differences = np.diff(u, n=order, axis=1) / math.sqrt(math.comb(2 * order, order))
    return _robust_scale(differences)
