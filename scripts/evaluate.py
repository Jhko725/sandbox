"""Evaluate trained runs, and write each evaluation to ``<run_dir>/evaluation.nc``.

    uv run python scripts/evaluate.py results/lorenz63/noise=0.1/vanilla/default/seed=0
    uv run python scripts/evaluate.py results/lorenz63/*/*/default/seed=* --step 5000
    uv run python scripts/evaluate.py RUN_DIR --metrics jacobian_error --overwrite

The settings are ``configs/evaluate.yaml`` unless ``--config`` names another file. For
each run directory the script evaluates the metrics against the clean test view, which
checks the digest of the training view, writes ``evaluation.nc`` and prints the
scalars and the seconds of each metric. A directory that already holds
``evaluation.nc`` is refused unless ``--overwrite`` is given. A run that fails is
reported with its error and the script goes on to the next; it exits with code 1 when
any run failed (decision 10.6 of the plan of `evaluation`).
"""

import argparse
import logging
import sys
from pathlib import Path

import jax
from neighborwatch.evaluation.evaluate import (
    evaluate_run,
    evaluation_path,
    EvaluationSettings,
    write_evaluation,
)


jax.config.update("jax_enable_x64", True)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "evaluate.yaml"


def _step(value: str) -> int | str:
    """A step of the command line: ``best`` or an integer."""
    return value if value == "best" else int(value)


def _parser() -> argparse.ArgumentParser:
    """The command line of the script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="the settings file (default: configs/evaluate.yaml)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        metavar="NAME",
        help="the metrics to evaluate (default: the list `default` of the settings)",
    )
    parser.add_argument(
        "--step",
        type=_step,
        help="'best' or an integer step (default: `step` of the settings)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing evaluation.nc",
    )
    return parser


def main() -> int:
    """Evaluate each run directory of the command line; the exit code."""
    arguments = _parser().parse_args()
    for name in ("absl", "jax", "orbax"):
        logging.getLogger(name).setLevel(logging.WARNING)
    settings = EvaluationSettings.from_yaml(arguments.config)
    failed = []
    for run_dir in arguments.run_dirs:
        print(f"== {run_dir}", flush=True)
        try:
            # Refuse before the evaluation, which may take minutes.
            evaluation_path(run_dir, overwrite=arguments.overwrite)
            result = evaluate_run(
                run_dir, settings, metric_names=arguments.metrics, step=arguments.step
            )
            path = write_evaluation(result, run_dir, overwrite=arguments.overwrite)
        # Any error of one run is reported, and the next run goes on.
        except Exception as error:
            print(f"failed: {type(error).__name__}: {error}", flush=True)
            failed.append(run_dir)
            continue
        print(f"step {result.attrs['step']}, written to {path}")
        for name, variable in result.data_vars.items():
            if variable.ndim == 0:
                print(f"{name}: {float(variable):.6g}")
        for metric, seconds in zip(
            result["metric"].values, result["seconds"].values, strict=True
        ):
            print(f"seconds {metric}: {seconds:.3f}")
        if result.attrs["skipped"] != "[]":
            print(f"skipped: {result.attrs['skipped']}")
    if failed:
        print(f"{len(failed)} of {len(arguments.run_dirs)} runs failed: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
