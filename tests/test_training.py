# From deep_isochron tests/test_training.py at f762816.
"""The service modules of the trainer: loggers, the checkpointer and the schedule.

The loggers: `DelayedLogger` forwarding one call late and flushing on ``close``, and
`PrintLogger` thinning and formatting. The checkpointer: an Orbax round trip of a small
state with the best and the latest step kept, `best_step` reading the best step from
the directory, and a missing metric raising `KeyError`. The schedule: `Constant`
returning its mapping at every step with no state.
"""

import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float, Int
from neighborwatch.training.checkpoint import OrbaxCheckpointer
from neighborwatch.training.loggers import DelayedLogger, ListLogger, PrintLogger
from neighborwatch.training.schedules import Constant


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
    """The best step is the smaller of the kept steps, and the directory holds one
    step when the best is the latest."""
    assert kept_steps(tmp_path, metrics) == (steps, best)


def test_best_step_is_none_without_a_checkpoint(tmp_path):
    """`best_step` returns ``None`` for an empty directory."""
    with OrbaxCheckpointer(tmp_path) as checkpointer:
        assert checkpointer.best_step() is None


def test_best_step_raises_where_the_rule_does_not_hold(tmp_path):
    """`best_step` raises `ValueError` for ``keep_best=2`` and for ``metric=None``."""
    with OrbaxCheckpointer(tmp_path / "a", keep_best=2) as checkpointer:
        with pytest.raises(ValueError, match="keep_best"):
            checkpointer.best_step()
    with OrbaxCheckpointer(tmp_path / "b", metric=None) as checkpointer:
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
