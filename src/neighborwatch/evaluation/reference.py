"""The reference of an evaluation: the clean test states and the true system, both in
the training coordinates."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from jaxtyping import Float

from ..continuous import AbstractVectorField, SolverConfig
from ..data.dataset import LyapunovSettings
from ..data.view import DatasetView
from ..transforms import TransformedODE


@dataclass(frozen=True, eq=False, kw_only=True)
class EvaluationReference:
    """What a model is evaluated against: the clean states of the test view and the
    true system, both in the standardized coordinates that the model was trained in.

    Every metric reads the clean states, and every forecast starts from a clean state
    (decision 10.2 of the plan of `evaluation`). The reference stays out of tracing:
    its arrays are NumPy, and `system` holds the standardization's NumPy leaves.

    **Fields:**

    - `t`: the times of the test view.
    - `clean`: the clean standardized states of each test trajectory.
    - `system`: the true system in the standardized coordinates.
    - `solver`: the settings of every solve of `system`.
    - `lyapunovs`: the Lyapunov spectrum stored in the test file, or `None`.
    - `lyapunov_settings`: the settings with which `lyapunovs` was computed, or
        `None`.
    - `long_run`: `None`; a later unit of the branch `evaluation` adds the long run.
    """

    t: Float[np.ndarray, " time"]
    clean: Float[np.ndarray, "trajectories time dim"]
    system: TransformedODE
    solver: SolverConfig
    lyapunovs: Float[np.ndarray, " dim"] | None
    lyapunov_settings: LyapunovSettings | None
    long_run: None = None

    @classmethod
    def build(
        cls,
        test_view: DatasetView,
        system: AbstractVectorField,
        solver: SolverConfig,
    ) -> "EvaluationReference":
        """The reference of a test view, with the true system wrapped in the view's
        standardization.

        **Arguments:**

        - `test_view`: the test set, in the standardization of the training set.
        - `system`: the true system in its own coordinates, those of the data file.
        - `solver`: the settings of every solve of the true system.

        **Returns:**

        The reference, with the clean states of `test_view` and the spectrum of its
        dataset.
        """
        dataset = test_view.dataset
        # The cast is type-level only: ty reads equinox's metaclass as returning
        # `Module`.
        transformed = cast(
            TransformedODE, TransformedODE(system, test_view.standardization)
        )
        return cls(
            t=test_view.t,
            clean=test_view.clean,
            system=transformed,
            solver=solver,
            lyapunovs=dataset.lyapunovs,
            lyapunov_settings=dataset.lyapunov_settings,
        )
