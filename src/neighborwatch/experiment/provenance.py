# `git_state` from deep_isochron src/deep_isochron/utils/provenance.py at f762816.
"""What a run was computed from: its data, its code and its packages.

`run_metadata` gathers the record that `Experiment.from_config` stores with a run: the
resolved configuration, the seeds, the content hash and the view digest of both data
sets, the cache key of the neighbor table, the git state of the checkout and the
versions of the numerical packages.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..data.view import DatasetView


VERSIONED_PACKAGES = ("jax", "equinox", "diffrax", "optax", "orbax-checkpoint")
"""The packages whose installed versions the run's metadata records."""


def run_metadata(
    config: Mapping[str, Any],
    train_view: DatasetView,
    validation_view: DatasetView,
    table_cache_key: str | None,
) -> dict[str, Any]:
    """The run's metadata: the resolved configuration, the run seed and the noise seed,
    the content hash and the view digest of both data sets, the cache key of the
    training table or ``None``, the git state, and the versions of
    `VERSIONED_PACKAGES`."""
    return {
        "config": dict(config),
        "seed": config["seed"],
        "noise_seed": config["data"]["noise_seed"],
        "data": {
            name: {
                "content_hash": view.dataset.content_hash,
                "view_digest": view.digest(),
            }
            for name, view in (("train", train_view), ("validation", validation_view))
        },
        "neighbor_table": table_cache_key,
        "git": git_state(),
        "versions": {
            package: importlib.metadata.version(package)
            for package in VERSIONED_PACKAGES
        },
    }


def git_state() -> dict[str, Any]:
    """``{"commit": sha, "dirty": bool}`` of the checkout that this package is imported
    from, not of the working directory; both ``None`` outside a checkout or without
    git. Untracked files count as dirty."""
    here = Path(__file__).resolve().parent
    try:
        commit = _git(here, "rev-parse", "HEAD")
        status = _git(here, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def _git(directory: Path, *arguments: str) -> str:
    """The output of ``git -C directory *arguments``, stripped.

    **Raises:**

    `OSError` without git, and `subprocess.CalledProcessError` when the command
    fails."""
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
