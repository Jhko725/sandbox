"""The tables of `collect_runs` and `summarize_seeds`.

Three run directories are written by hand, each with a ``config.yaml``, a
``metadata.json`` and an ``evaluation.nc`` of two scalars; two of them are seeds of one
configuration. `collect_runs` returns three rows with the values written, a directory
without ``evaluation.nc`` is left out, a run without a cost record has empty cost
columns, and `summarize_seeds` returns two rows with the mean, sample standard deviation
and count written out in the test.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from neighborwatch.evaluation import collect_runs, summarize_seeds


def _write_run(
    run_dir: Path,
    *,
    method: str,
    seed: int,
    scalars: dict[str, float],
    costs: list[dict[str, float | None]] | None,
) -> None:
    """Write the three files of a run directory by hand."""
    run_dir.mkdir(parents=True)
    config = {
        "data": {"name": "lorenz63", "noise_level": 0.1},
        "method": {"name": method},
        "tag": "default",
        "seed": seed,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    metadata = {} if costs is None else {"costs": costs}
    (run_dir / "metadata.json").write_text(json.dumps(metadata))
    evaluation = xr.Dataset(
        {name: ((), value) for name, value in scalars.items()}
        | {"seconds": (("metric",), np.array([1.0, 2.0]))},
        coords={"metric": ["a", "b"]},
        attrs={"step": 7},
    )
    evaluation.to_netcdf(run_dir / "evaluation.nc", engine="h5netcdf")


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Two seeds of one method with costs, and a run of another method without."""
    _write_run(
        tmp_path / "a" / "seed=0",
        method="vanilla",
        seed=0,
        scalars={"sinkhorn": 1.0, "sinkhorn_baseline": 0.5},
        costs=[
            {"train_call_seconds": 10.0, "peak_bytes_at_end": None},
            {"train_call_seconds": 5.0, "peak_bytes_at_end": 300},
            {"train_call_seconds": 1.0, "peak_bytes_at_end": 200},
        ],
    )
    _write_run(
        tmp_path / "a" / "seed=1",
        method="vanilla",
        seed=1,
        scalars={"sinkhorn": 3.0, "sinkhorn_baseline": 0.5},
        costs=[{"train_call_seconds": 2.0, "peak_bytes_at_end": None}],
    )
    _write_run(
        tmp_path / "b" / "seed=0",
        method="efficient_neighborhood",
        seed=0,
        scalars={"sinkhorn": 4.0},
        costs=None,
    )
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "config.yaml").write_text("seed: 0\n")
    return tmp_path


def test_collect_runs_has_a_row_per_evaluation(results: Path) -> None:
    """One row per evaluation file, in the order of the sorted directories."""
    runs = collect_runs(results)
    assert len(runs) == 3
    assert list(runs["seed"]) == [0, 1, 0]
    assert list(runs["method"]) == ["vanilla", "vanilla", "efficient_neighborhood"]
    assert set(runs["dataset"]) == {"lorenz63"}
    assert set(runs["noise_level"]) == {0.1}
    assert set(runs["step"]) == {7}
    assert list(runs["sinkhorn"]) == [1.0, 3.0, 4.0]
    assert "seconds" not in runs.columns
    assert runs["run_dir"].iloc[0] == str(results / "a" / "seed=0")


def test_collect_runs_leaves_a_missing_value_empty(results: Path) -> None:
    """A missing scalar and a missing cost record are NaN."""
    runs = collect_runs(results)
    assert math.isnan(runs["sinkhorn_baseline"].iloc[2])
    assert list(runs["train_call_seconds"].iloc[:2]) == [16.0, 2.0]
    assert runs["peak_bytes_at_end"].iloc[0] == 300
    assert math.isnan(runs["peak_bytes_at_end"].iloc[1])
    assert math.isnan(runs["train_call_seconds"].iloc[2])
    assert math.isnan(runs["peak_bytes_at_end"].iloc[2])


def test_summarize_seeds_groups_a_configuration(results: Path) -> None:
    """The mean, standard deviation and count over the seeds of a configuration."""
    seeds = summarize_seeds(collect_runs(results))
    assert len(seeds) == 2
    efficient, vanilla = (seeds.iloc[0], seeds.iloc[1])
    assert efficient["method"] == "efficient_neighborhood"
    assert vanilla["sinkhorn_mean"] == 2.0
    assert vanilla["sinkhorn_std"] == pytest.approx(math.sqrt(2.0))
    assert vanilla["sinkhorn_count"] == 2
    assert vanilla["sinkhorn_baseline_mean"] == 0.5
    assert vanilla["sinkhorn_baseline_std"] == 0.0
    assert efficient["sinkhorn_mean"] == 4.0
    assert math.isnan(efficient["sinkhorn_std"])
    assert efficient["sinkhorn_count"] == 1
    assert efficient["sinkhorn_baseline_count"] == 0
    assert math.isnan(efficient["sinkhorn_baseline_mean"])
