"""The experiment layer: the configuration's targets, the logger, the run directory,
the configuration tree and the experiment built from it.

`instantiate` turns lists into tuples at every depth, instantiates nested targets and
passes its overrides to the target. `build_logger` with the wandb mode ``disabled``
builds without importing wandb and prints a logged step. A `Run` holds its
configuration and metadata and reopens with `Run.open`; a second `Run.from_config`
in its directory raises `FileExistsError` and one with ``resume=True`` records the
configuration changes; neither an empty directory nor one with only ``.hydra/`` counts
as a run; a state checkpointed through `Run.checkpointer` at two steps restores at the
latest step, at a given step and at the best step.

Every method file of ``configs/`` composes with every data file. On a Lorenz63 dataset
of 4 trajectories and 200 points, `Experiment.from_config` refuses a directory that
holds a run, two seeds give different models and first batches, each method trains for
4 steps, records its cost and reopens with `load_model`, and a run resumed at step 2
ends where an uninterrupted run ends, with a cost entry for each call. The efficient
method solves as many trajectories per step as vanilla.
"""

import inspect
import math
import sys
from copy import replace
from datetime import datetime, UTC
from pathlib import Path
from typing import cast

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import lorenz63_dataset, TOL
from jaxtyping import Array, Float, Int
from neighborwatch.data.dataset import LyapunovSettings
from neighborwatch.data.loaders import Batch
from neighborwatch.experiment.experiment import Experiment, load_model
from neighborwatch.experiment.instantiate import instantiate
from neighborwatch.experiment.logging import build_logger
from neighborwatch.experiment.run import Run
from neighborwatch.losses import Loss, rollout
from neighborwatch.models import AbstractDynamicsModel
from neighborwatch.training.loggers import ListLogger
from neighborwatch.training.trainer import TrainerState
from omegaconf import DictConfig, OmegaConf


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
                "wandb": {
                    "mode": "disabled",
                    "project": "p",
                    "entity": None,
                    "group": "g",
                },
            }
        }
    )
    logger, wandb_run = build_logger(cfg, tmp_path)
    assert wandb_run is None
    with logger:
        logger.log({"loss": 0.5}, 3)
    assert capsys.readouterr().out == "step 3 | loss: 0.5\n"


def test_a_run_holds_its_configuration_and_metadata_and_reopens(tmp_path):
    """`Run.from_config` writes the configuration and the metadata with the time of
    the start, and `Run.open` reads back the same."""
    before = datetime.now(UTC).replace(microsecond=0)
    run = Run.from_config(_CONFIG, tmp_path / "run", _METADATA)
    assert Run.exists(run.dir)
    reopened = Run.open(run.dir)
    assert reopened.cfg == _CONFIG
    started_at = reopened.metadata.pop("started_at")
    assert reopened.metadata == _METADATA
    assert before <= datetime.fromisoformat(started_at) <= datetime.now(UTC)
    assert reopened.latest_step() is None


def test_a_second_run_raises_and_resume_records_the_changes(tmp_path):
    """A second `from_config` in the directory of a run raises `FileExistsError`;
    with ``resume=True`` it continues the run, records the changed key and the time
    of the resume, and keeps the time of the start."""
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
    assert resumed.metadata["started_at"] == run.metadata["started_at"]
    started_at = datetime.fromisoformat(run.metadata["started_at"])
    assert datetime.fromisoformat(record["at"]) >= started_at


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


def test_restore_raises_on_a_step_name_other_than_best(tmp_path):
    """`restore` raises `ValueError` for the step ``"worst"``. The call goes to the
    function under the runtime type check of the tests, which rejects the string
    before `restore` runs; a caller outside the tests has no such check."""
    run = Run.from_config(_CONFIG, tmp_path, _METADATA)
    with pytest.raises(ValueError, match="'worst'"):
        inspect.unwrap(Run.restore)(run, _state(0), "worst")


def test_open_raises_without_a_run(tmp_path):
    """`Run.open` of a directory without a configuration raises."""
    with pytest.raises(FileNotFoundError):
        Run.open(Path(tmp_path))


_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_METHODS = ("vanilla", "dyslim", "efficient_neighborhood")
_DATA = tuple(
    sorted(
        path.stem for path in (_CONFIGS / "data").glob("*.yaml") if path.stem != "base"
    )
)
_SPLITS = ("train", "validation", "test")
# The methods whose method file has a `selection` block, and so a neighbor table.
_NEIGHBOR_METHODS = ("efficient_neighborhood",)


def _compose(*overrides: str) -> DictConfig:
    """``configs/train.yaml`` composed with `overrides`, as `scripts/train.py` sees
    it."""
    with hydra.initialize_config_dir(version_base=None, config_dir=str(_CONFIGS)):
        return hydra.compose("train", overrides=list(overrides))


@pytest.mark.parametrize("data", _DATA)
@pytest.mark.parametrize("method", _METHODS)
def test_each_method_composes_with_each_data_file(method: str, data: str):
    """The composed configuration resolves, the model's dimension is the data's, and
    the method's loss instantiates with one default weight per term."""
    cfg = _compose(f"method={method}", f"data={data}")
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    assert resolved["method"]["name"] == method
    assert resolved["model"]["dim"] == resolved["data"]["dim"]
    loss = instantiate(cfg.method.loss)
    assert isinstance(loss, Loss)
    assert set(loss.terms) == set(loss.default_weights)


def test_efficient_batch_matches_vanilla():
    """The efficient method solves as many trajectories per step as vanilla: its
    centers times one more than its neighbors, as the method files are written."""
    efficient = OmegaConf.load(_CONFIGS / "method" / "efficient_neighborhood.yaml")
    vanilla = OmegaConf.load(_CONFIGS / "method" / "vanilla.yaml")
    assert efficient.batch_size * (efficient.num_neighbors + 1) == vanilla.batch_size


@pytest.fixture(scope="module")
def data_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The train, validation and test files of Lorenz63 datasets of 4 trajectories
    and 200 points, one seed per split. The period and the spectrum are placeholders
    that the file layout needs."""
    directory = tmp_path_factory.mktemp("data")
    paths = {}
    for seed, split in enumerate(_SPLITS):
        dataset = lorenz63_dataset(4, 2.0, seed=seed)
        paths[split] = directory / f"lorenz63_{split}.hdf5"
        replace(
            dataset,
            period=1.0,
            lyapunovs=np.zeros(3),
            lyapunov_settings=LyapunovSettings(t_max=4.0, dt=0.2, rtol=1e-8, atol=1e-8),
        ).to_hdf5(paths[split])
    return paths


def _small_config(method: str, files: dict[str, Path], *overrides: str) -> DictConfig:
    """The configuration of `method` on `files`, with 4 steps, an evaluation every 2,
    a small model, small batches and wandb disabled; `overrides` come last."""
    neighbors = ["method.num_neighbors=4"] if method in _NEIGHBOR_METHODS else []
    return _compose(
        f"method={method}",
        *(f"data.files.{split}={files[split]}" for split in _SPLITS),
        "data.noise_level=0.1",
        "model.width=8",
        "model.depth=1",
        "method.batch_size=8",
        *neighbors,
        "training.num_steps=4",
        "training.eval_every=2",
        "training.validation_batch_size=32",
        "training.print_every=1",
        "training.wandb.mode=disabled",
        *overrides,
    )


def _array_leaves(tree: object) -> list[np.ndarray]:
    """The array leaves of `tree`, as NumPy arrays."""
    return [
        np.asarray(leaf) for leaf in jax.tree.leaves(eqx.filter(tree, eqx.is_array))
    ]


def _prediction(
    model: AbstractDynamicsModel, batch: Batch
) -> Float[Array, "batch time dim"]:
    """The predicted segments of the centers of `batch`."""
    return rollout(
        model, batch, None, None, exact_neighbors=False, jacobians=False
    ).centers


def test_a_second_experiment_in_a_run_directory_raises(data_files, tmp_path):
    """A second `from_config` in the directory of a run raises `FileExistsError`."""
    cfg = _small_config("vanilla", data_files)
    Experiment.from_config(cfg, tmp_path)
    with pytest.raises(FileExistsError):
        Experiment.from_config(cfg, tmp_path)


def test_two_seeds_give_different_models_and_batches(data_files, tmp_path):
    """The run seeds 0 and 1 give different initial models and first batches."""
    experiments = [
        Experiment.from_config(
            _small_config("vanilla", data_files, f"seed={seed}"), tmp_path / str(seed)
        )
        for seed in (0, 1)
    ]
    first, second = experiments
    model_leaves = zip(
        _array_leaves(first.state.model), _array_leaves(second.state.model), strict=True
    )
    assert not all(np.array_equal(a, b) for a, b in model_leaves)
    assert not np.array_equal(next(first.batches).centers, next(second.batches).centers)


# The keys of one entry of the cost record ``costs`` (item 1.4 of the plan of
# `evaluation`).
_COST_KEYS = {
    "at",
    "from_step",
    "to_step",
    "train_call_seconds",
    "table_seconds",
    "peak_bytes_after_tables",
    "peak_bytes_at_end",
}


@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
def test_each_method_trains_and_reopens(method: str, data_files, tmp_path):
    """Four steps log finite losses; the run holds its configuration, the metadata
    with both view digests and one cost entry, whose table time is a positive float
    for a method with neighbor tables and ``None`` otherwise, and the best and the
    latest checkpoint; the best step is
    the one of the lowest logged validation trajectory loss; and the reopened final
    model predicts as the model in memory."""
    run_dir = tmp_path / "run"
    experiment = Experiment.from_config(_small_config(method, data_files), run_dir)
    logger = ListLogger()
    final = experiment.train(logger)

    losses = [metrics["loss"] for _, metrics in logger.records if "loss" in metrics]
    assert len(losses) == 4
    assert all(math.isfinite(loss) for loss in losses)
    validation = {
        step: metrics["val/trajectory_loss"]
        for step, metrics in logger.records
        if "val/trajectory_loss" in metrics
    }
    assert sorted(validation) == [2, 4]

    run = Run.open(run_dir)
    assert run.cfg["method"]["name"] == method
    assert set(run.metadata["data"]) == {"train", "validation"}
    assert all(
        len(entry["view_digest"]) == 16 for entry in run.metadata["data"].values()
    )
    assert (run.metadata["neighbor_table"] is not None) == (method in _NEIGHBOR_METHODS)
    (cost,) = run.metadata["costs"]
    assert set(cost) == _COST_KEYS
    assert (cost["from_step"], cost["to_step"]) == (0, 4)
    if method in _NEIGHBOR_METHODS:
        assert isinstance(cost["table_seconds"], float)
        assert cost["table_seconds"] > 0.0
    else:
        assert cost["table_seconds"] is None
    best = min(validation, key=validation.__getitem__)
    with run.checkpointer() as checkpointer:
        assert set(checkpointer.steps) == {best, 4}
    assert eqx.tree_equal(load_model(run_dir, step="best"), load_model(run_dir, best))

    batch = experiment.evaluator.batches[0]
    np.testing.assert_allclose(
        _prediction(load_model(run_dir), batch),
        _prediction(final.model, batch),
        rtol=TOL["restored_prediction"],
    )


@pytest.mark.slow
def test_a_resumed_run_ends_where_an_uninterrupted_run_ends(data_files, tmp_path):
    """A run of 2 of 4 steps, resumed with ``num_steps=4``, starts at step 2, records
    the change and a second cost entry, and ends with the model and the optimizer
    state of an uninterrupted run of 4 steps."""
    whole = Experiment.from_config(
        _small_config("vanilla", data_files), tmp_path / "whole"
    ).train()
    Experiment.from_config(
        _small_config("vanilla", data_files, "training.num_steps=2"), tmp_path / "split"
    ).train()
    resumed = Experiment.from_config(
        _small_config("vanilla", data_files), tmp_path / "split", resume=True
    )
    assert int(resumed.state.step) == 2
    final: TrainerState = resumed.train()

    assert int(final.step) == 4
    metadata = Run.open(tmp_path / "split").metadata
    assert metadata["resumed"]["config_changes"] == {"training.num_steps": [2, 4]}
    steps = [(cost["from_step"], cost["to_step"]) for cost in metadata["costs"]]
    assert steps == [(0, 2), (2, 4)]
    assert all(set(cost) == _COST_KEYS for cost in metadata["costs"])
    pairs = zip(
        _array_leaves((final.model, final.opt_state)),
        _array_leaves((whole.model, whole.opt_state)),
        strict=True,
    )
    for resumed_leaf, whole_leaf in pairs:
        np.testing.assert_allclose(
            resumed_leaf, whole_leaf, rtol=TOL["resumed_state"], atol=0.0
        )
