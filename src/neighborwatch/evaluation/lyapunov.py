"""The Lyapunov error: the model's Lyapunov spectrum against the one stored in the test
file, computed alike."""

from copy import replace
from typing import ClassVar

import jax.numpy as jnp
import numpy as np
import xarray as xr

from ..analysis.lyapunov import calculate_lyapunov
from ..models import AbstractDynamicsModel, AbstractVectorFieldModel
from .metric import AbstractMetric
from .reference import EvaluationReference
from .rollouts import Rollouts


class LyapunovError(AbstractMetric):
    """The mean absolute difference between the model's Lyapunov spectrum and the
    stored one, both sorted in decreasing order.

    The model's spectrum is that of `analysis.lyapunov.calculate_lyapunov`, from the
    first clean state of each test trajectory, at the times
    ``arange(0, t_max, dt)`` and with the tolerances of
    `reference.lyapunov_settings`, the settings with which the stored spectrum was
    computed. The other settings of the solves are those of `reference.solver`, so the
    model's field is solved as the true system is. The spectra are compared in the
    standardized coordinates that the model was trained in, against the stored
    spectrum of the data file's coordinates: a diagonal scaling of the state and a
    shift leave the exponents unchanged, so no conversion is needed.

    The dataset holds the scalar `lyapunov_error` and the details
    `lyapunov_error_model` and `lyapunov_error_reference`, the two sorted spectra, over
    the dimension `exponent`.

    **Fields:**

    - `batch_size`: the number of trajectories solved at once, by the convention of
        `jax.lax.map`.
    """

    name: ClassVar[str] = "lyapunov_error"
    required_model_type: ClassVar[type[AbstractDynamicsModel]] = (
        AbstractVectorFieldModel
    )
    batch_size: int | None

    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The Lyapunov error of `model` against the spectrum of `reference`.

        **Raises:**

        `TypeError` when `model` is not an `AbstractVectorFieldModel`. `ValueError`
        when the reference stores no spectrum or no settings of the spectrum.
        """
        if not isinstance(model, AbstractVectorFieldModel):
            raise TypeError(f"{self.name} needs an AbstractVectorFieldModel")
        settings = reference.lyapunov_settings
        if reference.lyapunovs is None or settings is None:
            raise ValueError(
                f"{self.name} needs a stored Lyapunov spectrum and its settings."
            )
        solver = replace(reference.solver, rtol=settings.rtol, atol=settings.atol)
        modeled = calculate_lyapunov(
            model,
            jnp.arange(0.0, settings.t_max, settings.dt),
            jnp.asarray(reference.clean[:, 0]),
            solver,
            batch_size=self.batch_size,
        )
        modeled = np.sort(np.asarray(modeled))[::-1]
        stored = np.sort(reference.lyapunovs)[::-1]
        return xr.Dataset(
            {
                self.name: ((), float(np.mean(np.abs(modeled - stored)))),
                f"{self.name}_model": (["exponent"], modeled),
                f"{self.name}_reference": (["exponent"], stored),
            }
        )
