"""Tables of the evaluations under a results directory: one row per run, and one row
per configuration with the statistics over its seeds."""

from pathlib import Path

import pandas as pd

from ..experiment.run import Run
from .evaluate import EVALUATION_FILE, read_evaluation


CONFIGURATION_COLUMNS = ["dataset", "noise_level", "method", "tag"]
"""The columns that identify a configuration; the seeds of one configuration are
summarized together."""

NON_SCALAR_COLUMNS = [
    *CONFIGURATION_COLUMNS,
    "seed",
    "step",
    "train_call_seconds",
    "peak_bytes_at_end",
    "run_dir",
]
"""The columns of `collect_runs` that are not scalars of the evaluation file."""


def collect_runs(results_dir: str | Path) -> pd.DataFrame:
    """One row per run directory under `results_dir` that holds ``evaluation.nc``.

    The directories are searched recursively and taken in sorted order, so the table is
    deterministic. The columns are `dataset` (``data.name`` of the run's
    ``config.yaml``), `noise_level` (``data.noise_level``), `method` (``method.name``),
    `tag`, `seed`, `step` (the attribute of the evaluation file), every scalar of the
    file (each zero-dimensional data variable, the ``_baseline`` ones included),
    `train_call_seconds` (the sum over the entries of the metadata list ``costs``),
    `peak_bytes_at_end` (the largest value that is not ``None`` in ``costs``) and
    `run_dir`. A scalar that a run's file lacks, and a cost that the run did not
    record, are NaN in its row.

    **Arguments:**

    - `results_dir`: the directory to search.

    **Returns:**

    The table, with the scalars in the order in which the sorted runs first have them.
    """
    rows = []
    scalar_names: list[str] = []
    for path in sorted(Path(results_dir).rglob(EVALUATION_FILE)):
        run_dir = path.parent
        run = Run.open(run_dir)
        evaluation = read_evaluation(run_dir)
        costs = run.metadata.get("costs", [])
        peaks = [
            cost["peak_bytes_at_end"]
            for cost in costs
            if cost.get("peak_bytes_at_end") is not None
        ]
        row = {
            "dataset": run.cfg["data"]["name"],
            "noise_level": run.cfg["data"]["noise_level"],
            "method": run.cfg["method"]["name"],
            "tag": run.cfg["tag"],
            "seed": run.cfg["seed"],
            "step": int(evaluation.attrs["step"]),
        }
        for name, variable in evaluation.data_vars.items():
            if variable.ndim == 0:
                row[str(name)] = float(variable)
                if str(name) not in scalar_names:
                    scalar_names.append(str(name))
        row["train_call_seconds"] = (
            sum(cost["train_call_seconds"] for cost in costs) if costs else None
        )
        row["peak_bytes_at_end"] = max(peaks) if peaks else None
        row["run_dir"] = str(run_dir)
        rows.append(row)
    columns = [
        *NON_SCALAR_COLUMNS[: NON_SCALAR_COLUMNS.index("step") + 1],
        *scalar_names,
        *NON_SCALAR_COLUMNS[NON_SCALAR_COLUMNS.index("train_call_seconds") :],
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize_seeds(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration, with the statistics of every scalar over its seeds.

    A configuration is one value of `dataset`, `noise_level`, `method` and `tag`. For
    each scalar of `runs` (each column that is not in `NON_SCALAR_COLUMNS`) the row has
    `<scalar>_mean`, `<scalar>_std` and `<scalar>_count`: the mean, the sample standard
    deviation (``ddof=1``, NaN for a single value) and the number of runs with a value,
    over the runs that have one.

    **Arguments:**

    - `runs`: the table of `collect_runs`.

    **Returns:**

    The table, sorted by the configuration columns, which are its first four columns.
    """
    scalar_names = [name for name in runs.columns if name not in NON_SCALAR_COLUMNS]
    grouped = runs.groupby(CONFIGURATION_COLUMNS, sort=True, dropna=False)
    columns = {}
    for name in scalar_names:
        columns[f"{name}_mean"] = grouped[name].mean()
        columns[f"{name}_std"] = grouped[name].std(ddof=1)
        columns[f"{name}_count"] = grouped[name].count()
    summary = pd.DataFrame(columns)
    if not columns:
        summary = grouped.size().to_frame("runs").drop(columns="runs")
    return summary.reset_index()
