# From deep_isochron src/deep_isochron/experiment/run.py at f762816, lines 72-245.
"""The run directory as an object.

``Run`` is ``config.yaml``, ``metadata.json`` and ``checkpoints/`` under one path, and
the only place that spells out this layout. Hydra creates the directory before the run
starts, so a run exists once the directory holds its configuration or its checkpoints.
``Run.from_config`` refuses a directory that already holds a run; continuing one is the
explicit ``resume=True``, which records the changes of the configuration in the
metadata. ``Run.open`` reads a run back, and ``run.checkpointer()`` is the
``OrbaxCheckpointer`` of the run, which keeps the best checkpoint by
``val/trajectory_loss`` and the latest one. ``restore`` reads the latest, a given or
the best step.

``Run`` holds the resolved configuration as plain Python, not a Hydra object:
``Experiment.from_config`` resolves it before it creates the run. The metadata are the
caller's, except the times: ``Run`` records when the run started, when it was
resumed, and when each entry of the cost record ``costs`` was added
(``record_cost``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

import equinox as eqx
from omegaconf import OmegaConf

from ..training.checkpoint import OrbaxCheckpointer


S = TypeVar("S", bound=eqx.Module)


@dataclass(frozen=True)
class Run:
    """A run directory.

    **Attributes:**

    - `dir`: the path. Under it, ``config.yaml`` is the resolved configuration,
        ``metadata.json`` the metadata, and ``checkpoints/`` the Orbax directory,
        which carries the metadata as its ``custom_metadata``.
    - `cfg`: the resolved configuration, plain Python.
    - `metadata`: the metadata, which the experiment layer computes. `from_config`
        adds ``started_at``, the time at which the run was created, and with a resume
        the record ``resumed`` of the configuration changes and the time.
        `record_cost` appends to the list ``costs``, which a resume keeps.
    """

    dir: Path
    cfg: dict[str, Any]
    metadata: dict[str, Any]

    CONFIG_FILE: ClassVar[str] = "config.yaml"
    METADATA_FILE: ClassVar[str] = "metadata.json"
    CHECKPOINT_DIR: ClassVar[str] = "checkpoints"

    @property
    def checkpoint_dir(self) -> Path:
        """``dir/checkpoints``."""
        return self.dir / self.CHECKPOINT_DIR

    @staticmethod
    def exists(run_dir: str | Path) -> bool:
        """Whether `run_dir` holds a run: its configuration file or its checkpoints.

        A directory that merely exists is not a run, since Hydra creates it, with
        ``.hydra/``, before the run starts."""
        d = Path(run_dir)
        return (d / Run.CONFIG_FILE).exists() or (d / Run.CHECKPOINT_DIR).exists()

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        run_dir: str | Path,
        metadata: Mapping[str, Any],
        *,
        resume: bool = False,
    ) -> Run:
        """Start a run in `run_dir`, or with `resume` continue the run there.

        The configuration and the metadata are written either way, the metadata with
        ``started_at``, the time in UTC at which the run was first created. With
        `resume`, `cfg` may differ from the stored configuration: the differences and
        the time of the resume go into ``metadata["resumed"]``, with the history of
        earlier resumes, the cost record ``costs`` of the earlier calls is kept, and
        ``config.yaml`` is rewritten.

        **Arguments:**

        - `cfg`: the resolved configuration, plain Python.
        - `run_dir`: the run directory, which may exist without holding a run.
        - `metadata`: the metadata to record.
        - `resume`: whether to continue the run in `run_dir`.

        **Returns:**

        The run.

        **Raises:**

        `FileExistsError` when `run_dir` holds a run and `resume` is false;
        `FileNotFoundError` with `resume` when `run_dir` holds no run or no
        checkpoint to continue from.
        """
        if resume:
            return cls._resume(cfg, run_dir, metadata)
        d = Path(run_dir)
        if cls.exists(d):
            raise FileExistsError(
                f"{d} already holds a run. Continue it with resume=True, or choose "
                "another directory, such as another tag."
            )
        d.mkdir(parents=True, exist_ok=True)
        run = cls(d, dict(cfg), {**metadata, "started_at": _now()})
        run._write()
        return run

    @classmethod
    def _resume(
        cls, cfg: Mapping[str, Any], run_dir: str | Path, metadata: Mapping[str, Any]
    ) -> Run:
        """The run in `run_dir` continued with `cfg`, with the resume record and its
        history added to the metadata."""
        previous = cls.open(run_dir)
        step = previous.latest_step()
        if step is None:
            raise FileNotFoundError(f"no checkpoint to resume under {previous.dir}")
        resume = {
            "from_step": step,
            "at": _now(),
            "config_changes": _config_changes(previous.cfg, dict(cfg)),
        }
        earlier = previous.metadata.get("resumed", {}).get("history", [])
        meta = {
            **metadata,
            "started_at": previous.metadata.get("started_at"),
            "resumed": {**resume, "history": [*earlier, resume]},
            "costs": previous.metadata.get("costs", []),
        }
        run = cls(previous.dir, dict(cfg), meta)
        run._write()
        return run

    @classmethod
    def open(cls, run_dir: str | Path) -> Run:
        """Read the run in `run_dir` back.

        **Raises:**

        `FileNotFoundError` when `run_dir` holds no configuration file."""
        d = Path(run_dir)
        if not (d / cls.CONFIG_FILE).exists():
            raise FileNotFoundError(f"no run under {d}: no {cls.CONFIG_FILE}")
        cfg = OmegaConf.to_container(OmegaConf.load(d / cls.CONFIG_FILE))
        if not isinstance(cfg, dict):
            raise ValueError(f"{d / cls.CONFIG_FILE} does not hold a mapping")
        metadata: dict[str, Any] = {}
        if (d / cls.METADATA_FILE).exists():
            metadata = json.loads((d / cls.METADATA_FILE).read_text())
        return cls(d, {str(k): v for k, v in cfg.items()}, metadata)

    def record_cost(self, cost: Mapping[str, Any]) -> None:
        """Append `cost` to the list ``costs`` of the metadata, with ``at``, the
        current time in UTC, and rewrite ``metadata.json``.

        **Arguments:**

        - `cost`: the cost of one training call, which `Experiment.train` computes.
        """
        self.metadata.setdefault("costs", []).append({"at": _now(), **cost})
        self._write_metadata()

    def _write(self) -> None:
        """Write ``config.yaml`` and ``metadata.json``."""
        (self.dir / self.CONFIG_FILE).write_text(
            OmegaConf.to_yaml(OmegaConf.create(self.cfg))
        )
        self._write_metadata()

    def _write_metadata(self) -> None:
        """Write ``metadata.json``."""
        (self.dir / self.METADATA_FILE).write_text(
            json.dumps(self.metadata, indent=2, default=str)
        )

    def checkpointer(self) -> OrbaxCheckpointer:
        """The ``OrbaxCheckpointer`` in ``checkpoints/``, carrying this run's metadata.

        It selects on ``val/trajectory_loss`` and keeps the best checkpoint and the
        latest. It writes every state that it is offered, since the trainer offers a
        state at each evaluation only. The caller closes it."""
        return OrbaxCheckpointer(self.checkpoint_dir, custom_metadata=self.metadata)

    def latest_step(self) -> int | None:
        """The most recent checkpointed step, or ``None`` when there is none yet."""
        if not self.checkpoint_dir.exists():
            return None
        with OrbaxCheckpointer(self.checkpoint_dir) as checkpointer:
            return checkpointer.latest_step

    def restore(self, template: S, step: int | Literal["best"] | None = None) -> S:
        """The checkpointed state at `step`, in the structure of `template`.

        **Arguments:**

        - `template`: a state of the structure that was saved; its static parts are
            kept.
        - `step`: the step; the latest when ``None``, and with ``"best"`` the step of
            the lowest ``val/trajectory_loss``, which
            ``OrbaxCheckpointer.best_step`` reads from the stored metrics.

        **Returns:**

        The restored state.

        **Raises:**

        `FileNotFoundError` when the run holds no checkpoint; `ValueError` for a
        string other than ``"best"``.
        """
        if isinstance(step, str) and step != "best":
            raise ValueError(f"step must be an integer, None or 'best', got {step!r}")
        if self.latest_step() is None:
            raise FileNotFoundError(f"no checkpoint under {self.checkpoint_dir}")
        with OrbaxCheckpointer(self.checkpoint_dir) as checkpointer:
            if step == "best":
                step = checkpointer.best_step()
            return checkpointer.restore(template, step)


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """`d` with nested keys joined by dots."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _config_changes(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> dict[str, list[Any]]:
    """``{dotted.key: [old, new]}`` for every leaf that differs between `old` and
    `new`, with a missing leaf as ``None``."""
    a, b = _flatten(old), _flatten(new)
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}


def _now() -> str:
    """The current time in UTC, to the second, in ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")
