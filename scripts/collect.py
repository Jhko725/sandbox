"""Collect the evaluations under a results directory into two tables.

    uv run python scripts/collect.py results
    uv run python scripts/collect.py results/lorenz63 --output tables

The script finds every run directory under RESULTS_DIR that holds ``evaluation.nc``,
writes ``runs.csv`` (one row per run) and ``seeds.csv`` (the mean, the sample standard
deviation and the count of every scalar over the seeds of one dataset, noise level,
method and tag) to ``--output`` (default: RESULTS_DIR), and prints the second table
(decision 10.7 of the plan of `evaluation`).
"""

import argparse
import sys
from pathlib import Path

from neighborwatch.evaluation.collect import collect_runs, summarize_seeds


def _parser() -> argparse.ArgumentParser:
    """The command line of the script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path, metavar="RESULTS_DIR")
    parser.add_argument(
        "--output",
        type=Path,
        help="the directory for runs.csv and seeds.csv (default: RESULTS_DIR)",
    )
    return parser


def main() -> int:
    """Write the two tables of the command line and print the second; the exit code."""
    arguments = _parser().parse_args()
    output = arguments.output or arguments.results_dir
    runs = collect_runs(arguments.results_dir)
    seeds = summarize_seeds(runs)
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "runs.csv", index=False)
    seeds.to_csv(output / "seeds.csv", index=False)
    print(seeds.to_string(index=False))
    print(
        f"{len(runs)} runs, written to {output / 'runs.csv'} and {output / 'seeds.csv'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
