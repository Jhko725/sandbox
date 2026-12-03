"""The metric contract, and `evaluate_model`, which runs a list of metrics on one model
over shared rollouts."""

import abc
import json
import time
from collections import Counter
from collections.abc import Sequence
from typing import ClassVar

import equinox as eqx
import numpy as np
import xarray as xr

from ..models import AbstractDynamicsModel
from .reference import EvaluationReference
from .rollouts import forecast, long_run, Rollouts


class AbstractMetric(eqx.Module):
    """One metric of a model against an evaluation reference, with the needs that it
    declares.

    A metric names the model class that it reads (`required_model_type`) and the shared
    rollouts that it reads (`needs_forecast`, `needs_long_run`). `evaluate_model` skips
    a metric whose model class the model is not an instance of, and solves each needed
    rollout once for every metric (decision 10.5 of the plan of `evaluation`). A metric
    is an `eqx.Module`, since a metric that draws random numbers holds its key, a JAX
    array.

    **Class attributes:**

    - `name`: the name of the metric's scalar in the returned dataset.
    - `required_model_type`: the model class that the metric reads;
        `AbstractDynamicsModel` by default.
    - `needs_forecast`: whether the metric reads `Rollouts.forecast`; false by
        default.
    - `needs_long_run`: whether the metric reads `Rollouts.long_run`; false by
        default.
    """

    name: eqx.AbstractClassVar[str]
    required_model_type: ClassVar[type[AbstractDynamicsModel]] = AbstractDynamicsModel
    needs_forecast: ClassVar[bool] = False
    needs_long_run: ClassVar[bool] = False

    @abc.abstractmethod
    def __call__(
        self,
        model: AbstractDynamicsModel,
        reference: EvaluationReference,
        rollouts: Rollouts,
    ) -> xr.Dataset:
        """The metric of `model`.

        **Arguments:**

        - `model`: the model, an instance of `required_model_type`.
        - `reference`: the reference.
        - `rollouts`: the shared rollouts, holding every rollout that the metric
            declares a need for.

        **Returns:**

        A dataset of NumPy values with the scalar variable `name`, and any detail
        variables called `<name>_<detail>`.
        """
        ...


def evaluate_model(
    model: AbstractDynamicsModel,
    reference: EvaluationReference,
    metrics: Sequence[AbstractMetric],
    *,
    batch_size: int | None,
) -> xr.Dataset:
    """Every metric of `metrics` that `model` can supply, over rollouts solved once.

    A metric whose `required_model_type` the model is not an instance of is skipped,
    and the skip is recorded. The forecast and the model's long run are each solved
    once when a remaining metric needs them. Each metric's call is timed with
    `time.perf_counter`, and the results are merged into one dataset.

    **Arguments:**

    - `model`: the model.
    - `reference`: the reference; with its long run when a metric needs one.
    - `metrics`: the metrics, of distinct names.
    - `batch_size`: the number of trajectories solved at once, as in `forecast`.

    **Returns:**

    The merged datasets of the metrics that ran, with the variable `seconds` over the
    dimension `metric`, the time of each call; the variable `rollout_seconds` over the
    dimension `rollout`, whose coordinate holds ``forecast`` and ``long_run`` for the
    rollouts solved, in that order, and is empty when none is; and the attribute
    `skipped`, a JSON list of `{"metric": name, "reason": text}`. Both times are
    measured with `time.perf_counter` and include the compilation of the first call.

    **Raises:**

    `ValueError` when two metrics have one name, or when a metric that runs needs the
    long run and the reference holds none.
    """
    repeated = [
        name for name, count in Counter(m.name for m in metrics).items() if count > 1
    ]
    if repeated:
        raise ValueError(f"Two metrics of one name: {repeated}")
    skipped = [
        {
            "metric": metric.name,
            "reason": (
                f"needs a {metric.required_model_type.__name__}, got a "
                f"{type(model).__name__}"
            ),
        }
        for metric in metrics
        if not isinstance(model, metric.required_model_type)
    ]
    running = [m for m in metrics if isinstance(model, m.required_model_type)]
    rollout_seconds: dict[str, float] = {}
    forecast_states = long_run_states = None
    if any(m.needs_forecast for m in running):
        start = time.perf_counter()
        forecast_states = forecast(model, reference, batch_size=batch_size)
        rollout_seconds["forecast"] = time.perf_counter() - start
    if any(m.needs_long_run for m in running):
        start = time.perf_counter()
        long_run_states = long_run(model, reference, batch_size=batch_size)
        rollout_seconds["long_run"] = time.perf_counter() - start
    rollouts = Rollouts(forecast=forecast_states, long_run=long_run_states)
    results = []
    seconds = []
    for metric in running:
        start = time.perf_counter()
        results.append(metric(model, reference, rollouts))
        seconds.append(time.perf_counter() - start)
    timing = xr.Dataset(
        {
            "seconds": (["metric"], np.asarray(seconds, dtype=np.float64)),
            "rollout_seconds": (
                ["rollout"],
                np.asarray(list(rollout_seconds.values()), dtype=np.float64),
            ),
        },
        coords={
            "metric": [m.name for m in running],
            "rollout": np.asarray(list(rollout_seconds), dtype=str),
        },
    )
    # An exact join raises when two metrics give one dimension different coordinates,
    # where an outer join would fill the gaps with NaN.
    merged = xr.merge([*results, timing], join="exact", combine_attrs="drop")
    merged.attrs["skipped"] = json.dumps(skipped)
    return merged
