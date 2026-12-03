# From deep_isochron tests/test_training.py at f762816.
"""The trainer and its service modules: loggers, the checkpointer, the schedule and the
evaluator.

The trainer: a linear neural ODE fitted to exact solutions of a linear system converging
with every step logged, two runs giving the same state, a leaf outside `is_trainable`
staying fixed, the loop stopping when the batches end and evaluating every `eval_every`
steps, the cost of a call logged at its first step and at each evaluation and kept from
the checkpointer, `num_steps` as the final step of a resumed state, a non-finite
validation metric stopping the run before that state is checkpointed, the final step
checkpointed whatever the save policy, and a schedule with other names than the loss
refused. The loggers: `DelayedLogger` forwarding one call late and flushing on
``close``, and `PrintLogger` thinning and formatting. The checkpointer: an Orbax round
trip of a small state with the best and the latest step kept, `best_step` reading the
best step from the stored metrics, and a missing metric raising `KeyError`. The
schedule: `Constant` returning its mapping at every step with no state. The evaluator:
the trajectory loss of a zero vector field as zero on constant data and as the mean of
the squared offset on offset data, the same trajectory loss for a loss whose own
trajectory term counts the neighbors, a term on the centers weighted by all centers of
each batch whatever their validity, the neighborhood term weighted by the valid centers,
and a term that averaged over nothing refused. The peak device memory: ``None`` or a
positive number of bytes.
"""

import io
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import scipy.linalg
from helpers import linear_ode, SOLVER, TOL
from jaxtyping import Array, Float, Int
from neighborwatch.data.loaders import Batch
from neighborwatch.losses import Loss, MMDDiscrepancy, NeighborhoodTerm, TrajectoryTerm
from neighborwatch.models import NeuralODE
from neighborwatch.training.checkpoint import Checkpointer, OrbaxCheckpointer
from neighborwatch.training.cost import peak_memory_bytes
from neighborwatch.training.evaluation import Evaluator
from neighborwatch.training.loggers import DelayedLogger, ListLogger, PrintLogger
from neighborwatch.training.schedules import Constant
from neighborwatch.training.trainer import Trainer


# The linear system that the trainer's tests fit: a slowly damped rotation.
_SYSTEM_MATRIX = np.asarray([[-0.1, 1.0], [-1.0, -0.1]])
_SEGMENT_TIMES = np.linspace(0.0, 1.0, 6)
_CENTERS_PER_BATCH = 8


class ToyState(eqx.Module):
    """A state with a model, an array and a step, as a `TrainerState` has."""

    model: eqx.nn.Linear
    step: Int[Array, ""]
    scale: Float[Array, ""]


def toy_state(step: int, key: int = 0) -> ToyState:
    """A state at `step` whose model depends on `key`."""
    # ty reads an equinox constructor as returning `Module`; type-level only.
    return cast(
        ToyState,
        ToyState(
            eqx.nn.Linear(2, 3, key=jax.random.key(key)),
            jnp.asarray(step),
            jnp.asarray(float(step)),
        ),
    )


def kept_steps(
    directory: Path, metrics: list[float], **options
) -> tuple[list[int], int | None]:
    """The kept steps and `best_step` after offering the states of steps 1 to
    `len(metrics)` with `metrics`."""
    with OrbaxCheckpointer(directory, **options) as checkpointer:
        for step, metric in enumerate(metrics, start=1):
            checkpointer.save(step, toy_state(step), {"val/trajectory_loss": metric})
        return checkpointer.steps, checkpointer.best_step()


def linear_system_batches(num_batches: int, *, seed: int) -> list[Batch]:
    """Batches of exact solutions of `x' = A x` for `_SYSTEM_MATRIX`, without
    neighbors.

    Each center's segment starts at a standard normal draw and is advanced over
    `_SEGMENT_TIMES` by SciPy's matrix exponential, an oracle independent of the
    solver that the model uses.

    **Arguments:**

    - `num_batches`: the number of batches.
    - `seed`: the seed of the generator that draws the initial states.

    **Returns:**

    The batches, each of `_CENTERS_PER_BATCH` valid centers.
    """
    propagators = np.stack(
        [scipy.linalg.expm(_SYSTEM_MATRIX * t) for t in _SEGMENT_TIMES]
    )
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(num_batches):
        x0s = rng.normal(size=(_CENTERS_PER_BATCH, 2))
        centers = np.einsum("tij,bj->bti", propagators, x0s)
        ts = np.tile(_SEGMENT_TIMES, (_CENTERS_PER_BATCH, 1))
        batch = Batch(
            ts=jnp.asarray(ts),
            centers=jnp.asarray(centers),
            neighbors=None,
            valid=jnp.ones(_CENTERS_PER_BATCH, dtype=bool),
        )
        # ty reads an equinox constructor as returning `Module`; type-level only.
        batches.append(cast(Batch, batch))
    return batches


def trajectory_loss() -> Loss:
    """A loss of one plain `TrajectoryTerm`, named ``"trajectory"``, at weight 1."""
    # ty reads an equinox constructor as returning `Module`; type-level only.
    return cast(
        Loss, Loss({"trajectory": TrajectoryTerm()}, {"trajectory": 1.0}, None, None)
    )


def zero_model() -> NeuralODE:
    """A linear neural ODE whose matrix is zero."""
    return linear_ode(jnp.zeros((2, 2)), SOLVER["bounded"])


class RecordingCheckpointer(Checkpointer):
    """A checkpointer that writes nothing and records every step it is offered, and
    the names of the metrics that came with it."""

    def __init__(self) -> None:
        self.saved: list[int] = []
        self.metric_names: list[set[str]] = []

    def save(
        self,
        step: int,
        state: Any,
        metrics: Mapping[str, float],
        *,
        force: bool = False,
    ) -> bool:
        """Record `step` and the names of `metrics`, and report it as written."""
        self.saved.append(step)
        self.metric_names.append(set(metrics))
        return True


def test_delayed_logger_is_one_step_late_and_flushes_on_close():
    """`DelayedLogger` forwards each record on the next `log` call, forwards the last
    one on `close`, and a second `close` forwards nothing."""
    inner = ListLogger()
    logger = DelayedLogger(inner)
    logger.log({"a": jnp.asarray(1.0)}, 1)
    assert inner.records == []
    logger.log({"a": jnp.asarray(2.0)}, 2)
    assert inner.records == [(1, {"a": 1.0})]
    logger.close()
    assert inner.records == [(1, {"a": 1.0}), (2, {"a": 2.0})]
    logger.close()
    assert len(inner.records) == 2


def test_print_logger_thins_and_formats():
    """`PrintLogger(every=2, keys=("loss",))` prints steps 2 and 4 only, each as
    ``step N | loss: value``."""
    out = io.StringIO()
    with redirect_stdout(out):
        logger = PrintLogger(every=2, keys=("loss",))
        for step in range(1, 5):
            logger.log({"loss": jnp.asarray(step / 10), "other": 1.0}, step)
    assert out.getvalue().strip().split("\n") == [
        "step 2 | loss: 0.2",
        "step 4 | loss: 0.4",
    ]


def test_orbax_checkpointer_round_trip(tmp_path):
    """Four offered states with the metrics 3, 1, 2 and 4 leave the best (2) and the
    latest (4); restoring either gives `tree_equal` on the array leaves of the state
    that was saved, and a call without the metric raises `KeyError`."""
    with OrbaxCheckpointer(tmp_path / "ckpt") as checkpointer:
        for step, metric in enumerate([3.0, 1.0, 2.0, 4.0], start=1):
            checkpointer.save(step, toy_state(step), {"val/trajectory_loss": metric})
        template = toy_state(0, key=9)
        for step in (2, 4):
            restored = checkpointer.restore(template, step)
            assert eqx.tree_equal(restored, toy_state(step))
        assert eqx.tree_equal(checkpointer.restore(template), toy_state(4))
        assert checkpointer.latest_step == 4
        with pytest.raises(KeyError):
            checkpointer.save(5, toy_state(5), {"other": 1.0})


@pytest.mark.parametrize(
    ("metrics", "steps", "best"),
    [([3.0, 1.0, 2.0, 4.0], [2, 4], 2), ([4.0, 3.0, 2.0, 1.0], [4], 4)],
)
def test_checkpointer_keeps_the_best_and_the_latest(tmp_path, metrics, steps, best):
    """The directory holds the best and the latest step, one step when they are the
    same, and `best_step` is the step of the lowest metric."""
    assert kept_steps(tmp_path, metrics) == (steps, best)


def test_best_step_reads_the_stored_metrics(tmp_path):
    """With two best steps kept, the best is not the smallest kept step; with
    `maximize`, it is the step of the highest metric."""
    assert kept_steps(tmp_path / "a", [2.0, 1.0, 3.0], keep_best=2) == ([1, 2, 3], 2)
    assert kept_steps(tmp_path / "b", [1.0, 3.0, 2.0], maximize=True) == ([2, 3], 2)


def test_best_step_is_none_without_a_checkpoint(tmp_path):
    """`best_step` returns ``None`` for an empty directory."""
    with OrbaxCheckpointer(tmp_path) as checkpointer:
        assert checkpointer.best_step() is None


def test_best_step_raises_without_a_metric(tmp_path):
    """`best_step` raises `ValueError` for ``metric=None``."""
    with OrbaxCheckpointer(tmp_path, metric=None) as checkpointer:
        with pytest.raises(ValueError, match="metric"):
            checkpointer.best_step()


def test_constant_returns_its_mapping_at_every_step_with_no_state():
    """`Constant` returns the mapping it holds at steps 0 and 7, and its state is
    ``None``."""
    values = {"trajectory": jnp.asarray(1.0), "neighbor": jnp.asarray(0.5)}
    # ty reads an equinox constructor as returning `Module`; type-level only.
    schedule = cast(Constant, Constant(values))
    state = schedule.init()
    assert state is None
    for step in (0, 7):
        assert dict(schedule.weights(state, jnp.asarray(step))) == values
    assert (
        schedule.update(state, jnp.asarray(0), {"trajectory": jnp.asarray(2.0)}) is None
    )


def test_linear_fit_converges_and_logs_every_step():
    """200 Adam steps from the zero matrix recover `_SYSTEM_MATRIX` to
    `TOL["trainer_fit"]`, the logger receives one record per step with the loss, the
    term and its weight, and a longer iterable stops at `num_steps`."""
    logger = ListLogger()
    state = Trainer(optax.adam(0.05), trajectory_loss()).train(
        zero_model(),
        linear_system_batches(210, seed=0),
        num_steps=200,
        logger=DelayedLogger(logger),
    )
    assert int(state.step) == 200
    assert [step for step, _ in logger.records] == list(range(1, 201))
    last = logger.records[-1][1]
    assert set(last) == {"loss", "trajectory", "w/trajectory"}
    assert last["loss"] == last["trajectory"]
    assert last["w/trajectory"] == 1.0
    weight = cast(eqx.nn.Linear, state.model.network).weight
    np.testing.assert_allclose(weight, _SYSTEM_MATRIX, rtol=0, atol=TOL["trainer_fit"])


def test_two_runs_agree_and_a_frozen_leaf_stays():
    """Two runs from the same model and batches end in equal states; with only the
    matrix of a linear layer trainable, its bias stays as it was while the matrix
    moves."""
    batches = linear_system_batches(3, seed=1)
    trainer = Trainer(optax.adam(0.05), trajectory_loss())
    first, second = (
        trainer.train(zero_model(), batches, num_steps=3) for _ in range(2)
    )
    assert eqx.tree_equal(first, second)

    # ty reads an equinox constructor as returning `Module`; type-level only.
    layer = cast(eqx.nn.Linear, eqx.nn.Linear(2, 2, key=jax.random.key(0)))
    model = cast(NeuralODE, NeuralODE(network=layer, solver=SOLVER["bounded"], dim=2))

    def matrices_only(leaf: Any) -> bool:
        """Whether `leaf` is an inexact array of two axes."""
        return eqx.is_inexact_array(leaf) and leaf.ndim == 2

    frozen = Trainer(optax.adam(0.05), trajectory_loss(), is_trainable=matrices_only)
    state = frozen.train(model, batches, num_steps=3)
    network = cast(eqx.nn.Linear, state.model.network)
    assert eqx.tree_equal(network.bias, layer.bias)
    assert not eqx.tree_equal(network.weight, layer.weight)


def test_loop_stops_when_the_batches_end_and_evaluates_on_schedule():
    """Seven batches under ``num_steps=100`` end the run at step 7 with a warning, and
    `evaluate` runs at steps 3 and 6 and at the final step 7."""
    evaluated: list[int] = []

    def evaluate(model: NeuralODE) -> dict[str, float]:
        """Count the call, and return a constant metric."""
        evaluated.append(1)
        return {"val/trajectory_loss": 0.5}

    logger = ListLogger()
    with pytest.warns(UserWarning, match="ended at step 7 of 100"):
        state = Trainer(optax.adam(0.05), trajectory_loss()).train(
            zero_model(),
            linear_system_batches(7, seed=2),
            num_steps=100,
            logger=logger,
            evaluate=evaluate,
            eval_every=3,
        )
    assert int(state.step) == 7
    assert len(evaluated) == 3
    steps = [
        step for step, metrics in logger.records if "val/trajectory_loss" in metrics
    ]
    assert steps == [3, 6, 7]


def test_the_cost_of_a_call_is_logged_at_the_first_step_and_each_evaluation():
    """A run of 7 steps evaluated every 3 logs ``time/first_step_seconds`` at step 1
    only, and the training and evaluation times at steps 3, 6 and 7, each
    nonnegative and the training time nondecreasing; the peak memory is logged when
    the device reports it; and the checkpointer receives the validation metrics
    alone."""
    logger = ListLogger()
    checkpointer = RecordingCheckpointer()
    Trainer(optax.adam(0.05), trajectory_loss()).train(
        zero_model(),
        linear_system_batches(7, seed=2),
        num_steps=7,
        logger=logger,
        checkpointer=checkpointer,
        evaluate=lambda model: {"val/trajectory_loss": 0.5},
        eval_every=3,
    )
    first = [
        (step, metrics["time/first_step_seconds"])
        for step, metrics in logger.records
        if "time/first_step_seconds" in metrics
    ]
    assert [step for step, _ in first] == [1]
    assert first[0][1] >= 0.0
    costs = {
        step: metrics
        for step, metrics in logger.records
        if "time/train_seconds" in metrics
    }
    assert sorted(costs) == [3, 6, 7]
    train_seconds = [costs[step]["time/train_seconds"] for step in sorted(costs)]
    assert all(seconds >= 0.0 for seconds in train_seconds)
    assert train_seconds == sorted(train_seconds)
    assert all(cost["time/eval_seconds"] >= 0.0 for cost in costs.values())
    peak_reported = peak_memory_bytes() is not None
    assert all(
        ("memory/peak_bytes" in cost) == peak_reported for cost in costs.values()
    )
    assert checkpointer.saved == [3, 6, 7]
    assert checkpointer.metric_names == [{"val/trajectory_loss"}] * 3


def test_peak_memory_is_none_or_a_positive_number_of_bytes():
    """`peak_memory_bytes` returns ``None``, as on the CPU, or a positive integer."""
    peak = peak_memory_bytes()
    assert peak is None or (isinstance(peak, int) and peak > 0)


def test_num_steps_is_the_final_step_of_a_resumed_state():
    """A state at step 2 trained to ``num_steps=4`` takes two steps and equals an
    uninterrupted run of four; at step 4 it is returned without reading a batch; and
    ``num_steps=3`` raises `ValueError`, since the state is past it."""
    batches = linear_system_batches(4, seed=3)
    trainer = Trainer(optax.adam(0.05), trajectory_loss())
    whole = trainer.train(zero_model(), batches, num_steps=4)
    half = trainer.train(zero_model(), batches[:2], num_steps=2)
    resumed = trainer.train(half, batches[2:], num_steps=4)
    assert int(resumed.step) == 4
    assert eqx.tree_equal(resumed, whole)
    assert trainer.train(resumed, iter(()), num_steps=4) is resumed
    with pytest.raises(ValueError, match="past num_steps=3"):
        trainer.train(resumed, batches, num_steps=3)


def test_a_nonfinite_validation_metric_stops_the_run_before_saving():
    """A metric that is ``nan`` from the second evaluation on raises
    `FloatingPointError` at step 4, and only the state of step 2 was offered to the
    checkpointer."""
    evaluated: list[int] = []

    def evaluate(model: NeuralODE) -> dict[str, float]:
        """A finite metric at the first call, ``nan`` afterward."""
        evaluated.append(1)
        return {"val/trajectory_loss": 1.0 if len(evaluated) == 1 else float("nan")}

    checkpointer = RecordingCheckpointer()
    with pytest.raises(FloatingPointError, match="step 4"):
        Trainer(optax.adam(0.05), trajectory_loss()).train(
            zero_model(),
            linear_system_batches(8, seed=4),
            num_steps=8,
            checkpointer=checkpointer,
            evaluate=evaluate,
            eval_every=2,
        )
    assert checkpointer.saved == [2]


def test_the_final_step_is_checkpointed_whatever_the_save_policy(tmp_path):
    """With ``save_every=2``, a run of 3 steps evaluated at every step ends with step
    3 on disk, and restoring the latest checkpoint gives the final state. Without
    `evaluate`, a run of 4 steps under ``save_every=3`` leaves the final step alone."""
    trainer = Trainer(optax.adam(0.05), trajectory_loss())
    with OrbaxCheckpointer(tmp_path / "evaluated", save_every=2) as checkpointer:
        state = trainer.train(
            zero_model(),
            linear_system_batches(3, seed=5),
            num_steps=3,
            checkpointer=checkpointer,
            evaluate=lambda model: {"val/trajectory_loss": 1.0},
            eval_every=1,
        )
        assert checkpointer.latest_step == 3
        restored = checkpointer.restore(trainer.init(zero_model()))
        assert eqx.tree_equal(restored, state)
    with OrbaxCheckpointer(
        tmp_path / "unevaluated", save_every=3, metric=None
    ) as checkpointer:
        trainer.train(
            zero_model(),
            linear_system_batches(4, seed=5),
            num_steps=4,
            checkpointer=checkpointer,
        )
        assert checkpointer.steps == [4]


def test_a_schedule_with_other_names_than_the_loss_raises():
    """A `Constant` schedule whose weight is named ``"other"`` against a loss whose
    term is ``"trajectory"`` raises `ValueError` naming both."""
    # ty reads an equinox constructor as returning `Module`; type-level only.
    schedule = cast(Constant, Constant({"other": jnp.asarray(1.0)}))
    with pytest.raises(ValueError, match=r"\['other'\].*\['trajectory'\]"):
        Trainer(optax.adam(0.05), trajectory_loss(), schedule)


def offset_batch(
    x0s: Float[np.ndarray, "batch 2"], offset: Float[np.ndarray, " 2"]
) -> Batch:
    """A batch whose centers sit at `x0s` at the first time and at `x0s + offset` at
    every later time of `_SEGMENT_TIMES`, every center valid, without neighbors."""
    num_centers = x0s.shape[0]
    centers = np.repeat(x0s[:, None, :], _SEGMENT_TIMES.size, axis=1)
    centers[:, 1:] += offset
    batch = Batch(
        ts=jnp.asarray(np.tile(_SEGMENT_TIMES, (num_centers, 1))),
        centers=jnp.asarray(centers),
        neighbors=None,
        valid=jnp.ones(num_centers, dtype=bool),
    )
    # ty reads an equinox constructor as returning `Module`; type-level only.
    return cast(Batch, batch)


def with_neighbors(batch: Batch, num_neighbors: int) -> Batch:
    """`batch` with `num_neighbors` neighbors per center over the whole segment, the
    `k`-th neighbor shifted from its center by `0.1 * (k + 1)` in every coordinate."""
    shifts = 0.1 * jnp.arange(1, num_neighbors + 1, dtype=batch.centers.dtype)
    neighbors = batch.centers[:, :, None, :] + shifts[None, None, :, None]
    return eqx.tree_at(
        lambda batch_: batch_.neighbors, batch, neighbors, is_leaf=lambda x: x is None
    )


def test_trajectory_loss_of_a_still_model_is_the_offset_squared():
    """A zero vector field keeps each center at its first point, so on data that are
    constant along each segment `val/trajectory_loss` is zero, and on data offset by
    `c` after the first point it is the mean of `c**2`."""
    x0s = np.random.default_rng(0).normal(size=(4, 2))
    offset = np.asarray([0.3, -0.5])
    still = Evaluator(trajectory_loss(), [offset_batch(x0s, np.zeros(2))])
    shifted = Evaluator(trajectory_loss(), [offset_batch(x0s, offset)])
    assert still(zero_model())["val/trajectory_loss"] == 0.0
    np.testing.assert_allclose(
        shifted(zero_model())["val/trajectory_loss"],
        (0.3**2 + 0.5**2) / 2,
        rtol=TOL["trajectory_term"],
    )


def test_trajectory_loss_ignores_the_methods_own_trajectory_term():
    """`val/trajectory_loss` is the same for a loss with `TrajectoryTerm()` and one
    with `TrajectoryTerm(include_neighbors=True)`, whose own values differ."""
    batches = [with_neighbors(batch, 3) for batch in linear_system_batches(2, seed=7)]
    # ty reads an equinox constructor as returning `Module`; type-level only.
    with_neighbor_term = cast(
        Loss,
        Loss(
            {"trajectory": TrajectoryTerm(include_neighbors=True)},
            {"trajectory": 1.0},
            "exact",
            _SEGMENT_TIMES.size - 1,
        ),
    )
    plain = Evaluator(trajectory_loss(), batches)(zero_model())
    efficient = Evaluator(with_neighbor_term, batches)(zero_model())
    assert plain["val/trajectory_loss"] == efficient["val/trajectory_loss"]
    assert plain["val/trajectory"] != efficient["val/trajectory"]


def test_metrics_are_means_weighted_by_the_centers_of_each_batch():
    """With a batch of 3 centers offset by `a` and one of 1 center offset by `b`, each
    metric is ``(3 mean(a**2) + mean(b**2)) / 4``, not the mean of the two batch
    values."""
    rng = np.random.default_rng(9)
    batches = [
        offset_batch(rng.normal(size=(3, 2)), np.asarray([1.0, 0.0])),
        offset_batch(rng.normal(size=(1, 2)), np.asarray([0.0, 3.0])),
    ]
    expected = (3 * (1.0**2 + 0.0**2) / 2 + (0.0**2 + 3.0**2) / 2) / 4
    metrics = Evaluator(trajectory_loss(), batches)(zero_model())
    for name in ("val/trajectory_loss", "val/trajectory", "val/loss"):
        np.testing.assert_allclose(metrics[name], expected, rtol=TOL["trajectory_term"])


def with_valid(batch: Batch, valid: list[bool]) -> Batch:
    """`batch` with the validity of its centers set to `valid`."""
    return eqx.tree_at(lambda batch_: batch_.valid, batch, jnp.asarray(valid))


@pytest.mark.parametrize(
    "valid", [([True, False, False], [False]), ([False, True, True], [True])]
)
def test_a_term_on_the_centers_counts_every_center_whatever_its_validity(valid):
    """With a batch of 3 centers offset by `a` and one of 1 center offset by `b`,
    `val/trajectory_loss` and the loss's own plain trajectory term are the mean
    squared error over all four segments, ``(3 mean(a**2) + mean(b**2)) / 4``, for
    either pattern of valid centers."""
    rng = np.random.default_rng(10)
    batches = [
        with_valid(
            offset_batch(rng.normal(size=(3, 2)), np.asarray([1.0, 0.0])), valid[0]
        ),
        with_valid(
            offset_batch(rng.normal(size=(1, 2)), np.asarray([0.0, 3.0])), valid[1]
        ),
    ]
    expected = (3 * (1.0**2 + 0.0**2) / 2 + (0.0**2 + 3.0**2) / 2) / 4
    metrics = Evaluator(trajectory_loss(), batches)(zero_model())
    for name in ("val/trajectory_loss", "val/trajectory", "val/loss"):
        np.testing.assert_allclose(metrics[name], expected, rtol=TOL["trajectory_term"])


def neighborhood_loss() -> Loss:
    """A loss of a plain trajectory term at weight 1 and a neighborhood term of the
    MMD discrepancy at weight 100, with the exact neighbor solve."""
    # ty reads an equinox constructor as returning `Module`; type-level only.
    return cast(
        Loss,
        Loss(
            {
                "trajectory": TrajectoryTerm(),
                "neighborhood": NeighborhoodTerm(MMDDiscrepancy((0.5,))),
            },
            {"trajectory": 1.0, "neighborhood": 100.0},
            "exact",
            _SEGMENT_TIMES.size - 1,
        ),
    )


def test_the_neighborhood_term_is_weighted_by_the_valid_centers():
    """The neighborhood term of a still model depends on the offset of a batch alone,
    so with 1 of 3 centers valid in a batch offset by `a` and 2 of 2 valid in one
    offset by `b`, `val/neighborhood` is ``(v(a) + 2 v(b)) / 3``, where `v` is the
    value on a batch of valid centers; `val/trajectory` counts all five centers; and
    `val/loss` is their sum at the weights 1 and 100."""
    rng = np.random.default_rng(11)
    offsets = (np.asarray([1.0, 0.0]), np.asarray([0.0, 3.0]))
    first, second = (
        with_neighbors(offset_batch(rng.normal(size=(size, 2)), offset), 3)
        for size, offset in zip((3, 2), offsets, strict=True)
    )
    loss, model = neighborhood_loss(), zero_model()
    value_a, value_b = (
        Evaluator(loss, [batch])(model)["val/neighborhood"] for batch in (first, second)
    )
    assert value_a != value_b
    batches = [with_valid(first, [False, True, False]), second]
    metrics = Evaluator(loss, batches)(model)
    np.testing.assert_allclose(
        metrics["val/neighborhood"],
        (value_a + 2 * value_b) / 3,
        rtol=TOL["trajectory_term"],
    )
    trajectory = (3 * (1.0**2 + 0.0**2) / 2 + 2 * (0.0**2 + 3.0**2) / 2) / 5
    np.testing.assert_allclose(
        metrics["val/trajectory"], trajectory, rtol=TOL["trajectory_term"]
    )
    np.testing.assert_allclose(
        metrics["val/loss"],
        metrics["val/trajectory"] + 100.0 * metrics["val/neighborhood"],
        rtol=TOL["trajectory_term"],
    )


def test_a_term_that_averaged_over_nothing_raises():
    """With no valid center in any batch, a call raises `ValueError` naming the
    neighborhood term."""
    batch = with_neighbors(offset_batch(np.zeros((2, 2)), np.ones(2)), 3)
    evaluator = Evaluator(neighborhood_loss(), [with_valid(batch, [False, False])])
    with pytest.raises(ValueError, match="'neighborhood' averaged over nothing"):
        evaluator(zero_model())
