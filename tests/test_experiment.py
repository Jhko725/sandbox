"""The experiment layer: the configuration's targets, the run keys, the logger and the
run directory.

`instantiate` turns lists into tuples at every depth, instantiates nested targets and
passes its overrides to the target. `run_keys` gives five different keys, the same for
the same seed and others for another seed. `build_logger` with the wandb mode
``disabled`` builds without importing wandb and prints a logged step. A `Run` holds its
configuration and metadata and reopens with `Run.open`; a second `Run.from_config`
in its directory raises `FileExistsError` and one with ``resume=True`` records the
configuration changes; neither an empty directory nor one with only ``.hydra/`` counts
as a run; a state checkpointed through `Run.checkpointer` at two steps restores at the
latest step, at a given step and at the best step.
"""

import sys
from pathlib import Path
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float, Int
from neighborwatch.experiment.instantiate import instantiate
from neighborwatch.experiment.logging import build_logger
from neighborwatch.experiment.run import Run
from neighborwatch.experiment.seeds import run_keys, RunKeys
from omegaconf import OmegaConf


_CONFIG = {"seed": 0, "training": {"num_steps": 4, "eval_every": 2}, "tag": "default"}
_METADATA = {"seed": 0, "git": {"commit": "abc", "dirty": False}}


class _State(eqx.Module):
    """A small state to checkpoint: a linear layer and a step."""

    model: eqx.nn.Linear
    step: Int[Array, ""]


def _state(step: int, key: int = 0) -> _State:
    """The state at `step`, whose layer is initialized with the key `key`."""
    # ty reads an equinox constructor as returning `Module`; type-level only.
    return cast(
        _State, _State(eqx.nn.Linear(2, 3, key=jax.random.key(key)), jnp.asarray(step))
    )


def _scaled(state: _State, factor: float) -> _State:
    """`state` with its layer's weight multiplied by `factor`."""
    weight: Float[Array, "3 2"] = state.model.weight * factor
    return eqx.tree_at(lambda s: s.model.weight, state, weight)


def test_instantiate_makes_lists_tuples_and_passes_overrides():
    """Lists become tuples at every depth, a nested target is instantiated, an
    override reaches the target, and the result is the same from a `DictConfig`."""
    cfg = {
        "_target_": "builtins.dict",
        "flat": [1, 2],
        "nested": {"inner": [[3, 4], [5]]},
        "built": {"_target_": "builtins.dict", "values": [6]},
    }
    expected = {
        "flat": (1, 2),
        "nested": {"inner": ((3, 4), (5,))},
        "built": {"values": (6,)},
        "extra": 7,
    }
    assert instantiate(cfg, extra=7) == expected
    assert instantiate(OmegaConf.create(cfg), extra=7) == expected


def test_instantiate_raises_without_a_target():
    """A mapping without ``_target_`` raises `ValueError`."""
    with pytest.raises(ValueError, match="_target_"):
        instantiate({"value": 1})


def _key_data(keys: RunKeys) -> list[tuple[int, ...]]:
    """The raw data of the five keys, in field order."""
    fields = (
        keys.model,
        keys.table,
        keys.validation_table,
        keys.loader,
        keys.validation_draws,
    )
    return [tuple(jax.random.key_data(k).tolist()) for k in fields]


def test_run_keys_are_distinct_and_follow_the_seed():
    """The five keys of a seed differ, the same seed gives the same keys, and another
    seed gives other keys."""
    first = _key_data(run_keys(0))
    assert len(set(first)) == 5
    assert _key_data(run_keys(0)) == first
    assert set(_key_data(run_keys(1))).isdisjoint(first)


def test_build_logger_with_wandb_disabled_prints_without_wandb(
    tmp_path, monkeypatch, capsys
):
    """With the mode ``disabled`` the logger builds while ``import wandb`` would fail,
    returns no wandb run, and prints a logged step once closed."""
    monkeypatch.setitem(sys.modules, "wandb", None)
    cfg = OmegaConf.create(
        {
            "training": {
                "print_every": 1,
                "wandb": {"mode": "disabled", "project": "p", "entity": None},
            }
        }
    )
    logger, wandb_run = build_logger(cfg, tmp_path)
    assert wandb_run is None
    with logger:
        logger.log({"loss": 0.5}, 3)
    assert capsys.readouterr().out == "step 3 | loss: 0.5\n"


def test_a_run_holds_its_configuration_and_metadata_and_reopens(tmp_path):
    """`Run.from_config` writes the configuration and the metadata, and `Run.open`
    reads back the same."""
    run = Run.from_config(_CONFIG, tmp_path / "run", _METADATA)
    assert Run.exists(run.dir)
    reopened = Run.open(run.dir)
    assert reopened.cfg == _CONFIG
    assert reopened.metadata == _METADATA
    assert reopened.latest_step() is None


def test_a_second_run_raises_and_resume_records_the_changes(tmp_path):
    """A second `from_config` in the directory of a run raises `FileExistsError`;
    with ``resume=True`` it continues the run and records the changed key."""
    run = Run.from_config(_CONFIG, tmp_path, _METADATA)
    with pytest.raises(FileExistsError):
        Run.from_config(_CONFIG, tmp_path, _METADATA)
    with run.checkpointer() as checkpointer:
        checkpointer.save(2, _state(2), {"val/trajectory_loss": 1.0})
    changed = {**_CONFIG, "training": {"num_steps": 6, "eval_every": 2}}
    resumed = Run.from_config(changed, tmp_path, _METADATA, resume=True)
    record = Run.open(tmp_path).metadata["resumed"]
    assert resumed.cfg == changed == Run.open(tmp_path).cfg
    assert record["from_step"] == 2
    assert record["config_changes"] == {"training.num_steps": [4, 6]}
    assert len(record["history"]) == 1


def test_an_empty_or_hydra_only_directory_is_not_a_run(tmp_path):
    """Neither an empty directory nor one holding only ``.hydra/`` counts as a run,
    and `from_config` creates a run in the latter."""
    assert not Run.exists(tmp_path)
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text("seed: 0\n")
    assert not Run.exists(tmp_path)
    Run.from_config(_CONFIG, tmp_path, _METADATA)
    assert Run.exists(tmp_path)


def test_a_run_restores_the_latest_a_given_and_the_best_step(tmp_path):
    """States saved at steps 1 and 2 with the trajectory losses 1 and 2 restore at
    the latest step (2), at step 1, and at the best step (1)."""
    run = Run.from_config(_CONFIG, tmp_path, _METADATA)
    saved = {1: _scaled(_state(1), 2.0), 2: _scaled(_state(2), 3.0)}
    with run.checkpointer() as checkpointer:
        for step, state in saved.items():
            checkpointer.save(step, state, {"val/trajectory_loss": float(step)})
    template = _state(0, key=9)
    assert run.latest_step() == 2
    assert eqx.tree_equal(run.restore(template), saved[2])
    assert eqx.tree_equal(run.restore(template, 1), saved[1])
    assert eqx.tree_equal(run.restore(template, "best"), saved[1])


def test_restore_raises_without_a_checkpoint(tmp_path):
    """A run with no checkpoint raises `FileNotFoundError` on `restore`."""
    run = Run.from_config(_CONFIG, tmp_path, _METADATA)
    with pytest.raises(FileNotFoundError):
        run.restore(_state(0))


def test_open_raises_without_a_run(tmp_path):
    """`Run.open` of a directory without a configuration raises."""
    with pytest.raises(FileNotFoundError):
        Run.open(Path(tmp_path))
