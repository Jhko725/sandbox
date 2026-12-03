# From deep_isochron src/deep_isochron/training/trainer.py at f762816.
"""The training loop: a trainer that defines a step, and the state that it advances.

`Trainer` holds what defines a step: the optimizer, the `Loss` and the loss-weight
schedule. `TrainerState` holds everything that changes, the step, the model, the
optimizer state and the schedule state, and is what a checkpoint saves. `train_step` is
a pure jitted function of ``(state, batch)``, and `train` is the loop: for each step, a
batch from the iterable, one `train_step`, the metrics to the logger, and every
`eval_every` steps an evaluation whose metrics are logged and handed to the
checkpointer, followed by the cost of the call so far.

No step draws a random number, so the state carries no key: the caller draws the batch
of each step outside the step, and a resumed run continues from ``state.step`` alone.
The loop never reads a device value itself: the logger decides when to sync
(`DelayedLogger`), and evaluation syncs only every `eval_every` steps. The loop waits
for the device twice more, at points where the wait costs nothing that the clock needs:
once after the first step of a call, whose time holds the compilation, and at each
evaluation, before the clock of the evaluation starts. The logger, the
checkpointer and the evaluation function are passed in: the defaults log and write
nothing, and the caller wires wandb, Orbax and the run directory.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from copy import replace
from dataclasses import dataclass
from functools import cached_property
from typing import Any, cast, Generic, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PyTree

from neighborwatch.data.loaders import Batch
from neighborwatch.losses import Loss
from neighborwatch.models import AbstractDynamicsModel

from .checkpoint import Checkpointer, NullCheckpointer
from .cost import peak_memory_bytes
from .loggers import Logger, NullLogger
from .schedules import AbstractLossSchedule, Constant


FilterSpec = Callable[[Any], bool]
"""A predicate on pytree leaves."""
M = TypeVar("M", bound=AbstractDynamicsModel)
"""The model type."""
Metrics = dict[str, Float[Array, ""]]
"""The scalar metrics of one step, as device arrays."""


class TrainerState(eqx.Module, Generic[M]):
    """Everything that changes during training; its array leaves are what a checkpoint
    saves.

    **Fields:**

    - `step`: the number of optimizer steps taken.
    - `model`: the model.
    - `opt_state`: the optimizer state over the trainable leaves.
    - `schedule_state`: the state of the loss-weight schedule.
    - `optimizer`, `is_trainable`: part of the recipe, static.
    """

    step: Int[Array, ""]
    model: M
    opt_state: optax.OptState
    schedule_state: PyTree

    optimizer: optax.GradientTransformation = eqx.field(static=True)
    is_trainable: FilterSpec = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        model: M,
        optimizer: optax.GradientTransformation,
        is_trainable: FilterSpec = eqx.is_inexact_array,
        schedule_state: PyTree = None,
    ) -> TrainerState[M]:
        """The state at step 0, with the optimizer initialized over the trainable
        leaves of `model`."""
        return cls(
            step=jnp.asarray(0, dtype=int),
            model=model,
            opt_state=optimizer.init(eqx.filter(model, is_trainable)),
            schedule_state=schedule_state,
            optimizer=optimizer,
            is_trainable=is_trainable,
        )

    def take_step(self, grads: M, schedule_state: PyTree = None) -> TrainerState[M]:
        """The state after one optimizer update from `grads`, filtered to the
        trainable leaves, with `step` advanced and `schedule_state` stored."""
        grads = self.filter_trainable(grads)
        updates, opt_state = self.optimizer.update(
            # optax's `Params` does not cover an equinox module; type-level only.
            cast(optax.Params, grads),
            self.opt_state,
            cast(optax.Params, self.filter_trainable(self.model)),
        )
        return replace(
            self,
            step=self.step + 1,
            model=eqx.apply_updates(self.model, updates),
            opt_state=opt_state,
            schedule_state=schedule_state,
        )

    def filter_trainable(self, pytree: M) -> M:
        """`pytree` with every leaf that is not trainable replaced by ``None``."""
        return eqx.filter(pytree, self.is_trainable)


class Trainer(Generic[M]):
    """What defines a training step: the optimizer, the loss, the loss-weight schedule
    and the predicate of the trainable leaves.

    Constructing a trainer runs no computation on a device (rule R3): the names of a
    given schedule's weights are read by `jax.eval_shape`, and the default schedule is
    built at its first use.

    **Arguments:**

    - `optimizer`: the optax optimizer.
    - `loss`: the loss, called as ``loss(model, batch, weights)``.
    - `schedule`: the loss-weight schedule; `Constant` at the loss's
        `default_weights` when ``None``.
    - `is_trainable`: which leaves the optimizer updates; the inexact arrays by
        default.

    **Raises:**

    `ValueError` naming both sets of names when the names of the schedule's weights
    differ from the names of the loss's terms."""

    def __init__(
        self,
        optimizer: optax.GradientTransformation,
        loss: Loss,
        schedule: AbstractLossSchedule | None = None,
        *,
        is_trainable: FilterSpec = eqx.is_inexact_array,
    ) -> None:
        self.optimizer = optimizer
        self.loss = loss
        self.is_trainable = is_trainable
        self._given_schedule = schedule
        if schedule is not None:
            names = set(
                jax.eval_shape(
                    lambda: schedule.weights(schedule.init(), jnp.zeros((), dtype=int))
                )
            )
            if names != set(loss.terms):
                raise ValueError(
                    f"The schedule's weights {sorted(names)} have other names than "
                    f"the terms of the loss {sorted(loss.terms)}."
                )

    @cached_property
    def schedule(self) -> AbstractLossSchedule:
        """The schedule given at construction, or `Constant` at the loss's
        `default_weights`, whose weights are scalar arrays built at the first call."""
        if self._given_schedule is not None:
            return self._given_schedule
        weights = {
            name: jnp.asarray(weight)
            for name, weight in self.loss.default_weights.items()
        }
        # ty reads an equinox constructor as returning `Module`; type-level only.
        return cast(Constant, Constant(weights))

    def init(self, model: M) -> TrainerState[M]:
        """The state at step 0 for `model`."""
        return TrainerState.init(
            model, self.optimizer, self.is_trainable, self.schedule.init()
        )

    @cached_property
    def train_step(
        self,
    ) -> Callable[[TrainerState[M], Batch], tuple[TrainerState[M], Metrics]]:
        """The jitted step, ``(state, batch) -> (state, metrics)``, compiled once per
        trainer and batch shape."""
        return eqx.filter_jit(self._train_step)

    def _train_step(
        self, state: TrainerState[M], batch: Batch
    ) -> tuple[TrainerState[M], Metrics]:
        """One step: the weights from the schedule, the loss and its gradient, the
        schedule update, the optimizer update. The metrics are the loss as ``loss``,
        each term by its name, and each weight as ``w/<name>``."""
        weights = self.schedule.weights(state.schedule_state, state.step)
        (loss, terms), grads = eqx.filter_value_and_grad(self.loss, has_aux=True)(
            state.model, batch, weights
        )
        schedule_state = self.schedule.update(state.schedule_state, state.step, terms)
        metrics: Metrics = {"loss": loss, **terms}
        metrics |= {f"w/{name}": weight for name, weight in weights.items()}
        return state.take_step(grads, schedule_state), metrics

    def train(
        self,
        model_or_state: M | TrainerState[M],
        train_loader: Iterable[Batch],
        *,
        num_steps: int,
        logger: Logger = NullLogger(),
        checkpointer: Checkpointer = NullCheckpointer(),
        evaluate: Callable[[M], Mapping[str, Any]] | None = None,
        eval_every: int = 1,
        stop_on_nonfinite: bool = True,
    ) -> TrainerState[M]:
        """Train until the state is at step `num_steps`, or until the batches end.

        `num_steps` is the step at which the run ends, not a number of further steps:
        a state restored at step 20 with ``num_steps=30`` takes 10 steps, and a state
        already at `num_steps` is returned as it is. Batches are used as the iterable
        yields them; an iterable that ends before `num_steps` stops the run with a
        warning. The logger and the checkpointer are entered as context managers, so
        they close, and a `DelayedLogger` flushes, even if a step raises.

        **Arguments:**

        - `model_or_state`: a model to start from, or a restored `TrainerState` to
            resume from.
        - `train_loader`: the batches, one per step.
        - `num_steps`: the step at which the run ends.
        - `logger`: the logger; by default one that logs nothing. It receives the
            metrics of every step, those of the call's first step with
            ``time/first_step_seconds``, the seconds from the start of the call to
            that step's metrics, which hold the compilation.
        - `checkpointer`: the checkpointer; by default one that writes nothing.
        - `evaluate`: ``model -> validation metrics``. They are logged under their own
            names and passed to ``checkpointer.save`` every `eval_every` steps. The
            final step is evaluated and checkpointed whatever the save policy;
            without `evaluate` it is checkpointed with no metrics, and there are no
            other checkpoints.
            After the evaluation and its checkpoint, the cost of the call so far is
            logged at the same step: ``time/train_seconds``, the time spent in
            training steps; ``time/eval_seconds``, the time spent in evaluations and
            their checkpoints; and ``memory/peak_bytes`` (`peak_memory_bytes`) unless
            the device reports no memory statistics. The times are not passed to the
            checkpointer.
        - `eval_every`: the evaluation interval in steps.
        - `stop_on_nonfinite`: whether a non-finite validation metric stops the run
            with `FloatingPointError` before that state is checkpointed, so that the
            last checkpoint on disk is a finite one. The check runs at the evaluations
            because the loop itself never reads device values.

        **Returns:**

        The final state.

        **Raises:**

        `ValueError` when the state is past `num_steps`, or for an `eval_every` below
        1; `FloatingPointError` as above."""
        resumed = isinstance(model_or_state, TrainerState)
        state = model_or_state if resumed else self.init(model_or_state)
        step = int(state.step)  # a Python counter: the loop never reads the device
        if step > num_steps:
            raise ValueError(
                f"The state is at step {step}, past num_steps={num_steps}."
            )
        if eval_every < 1:
            raise ValueError(f"eval_every must be at least 1, got {eval_every}.")
        # A resumed state was restored from a checkpoint of its own step.
        saved_step = step if resumed else -1
        batches = iter(train_loader)
        first_step = step + 1
        clock = _Clock(start=time.perf_counter())
        with logger, checkpointer:
            while step < num_steps:
                batch = next(batches, None)
                if batch is None:
                    warnings.warn(
                        f"The batches ended at step {step} of {num_steps}.",
                        stacklevel=2,
                    )
                    break
                state, metrics = self.train_step(state, batch)
                step += 1
                if step == first_step:
                    jax.block_until_ready(metrics)
                    first = {"time/first_step_seconds": clock.elapsed()}
                    logger.log({**metrics, **first}, step)
                else:
                    logger.log(metrics, step)
                if (
                    evaluate is not None
                    and step % eval_every == 0
                    and _evaluate_and_save(
                        state,
                        step,
                        evaluate,
                        logger,
                        checkpointer,
                        clock,
                        saved_step,
                        stop_on_nonfinite=stop_on_nonfinite,
                        force=False,
                    )
                ):
                    saved_step = step
            # The final state is always checkpointed (`force` overrides the save
            # policy), unless the loop's last step already was.
            if step != saved_step:
                _evaluate_and_save(
                    state,
                    step,
                    evaluate,
                    logger,
                    checkpointer,
                    clock,
                    saved_step,
                    stop_on_nonfinite=stop_on_nonfinite,
                    force=True,
                )
        return state


@dataclass
class _Clock:
    """The time of one `Trainer.train` call, which the loop advances: a stateful
    service, not a result.

    **Attributes:**

    - `start`: the `time.perf_counter` reading at the start of the call.
    - `eval_seconds`: the time spent so far in evaluations and their checkpoints.
    """

    start: float
    eval_seconds: float = 0.0

    def elapsed(self) -> float:
        """The seconds since `start`."""
        return time.perf_counter() - self.start

    def cost(self) -> dict[str, float | int]:
        """The cost of the call so far: ``time/train_seconds``, the elapsed time
        less the evaluations; ``time/eval_seconds``; and ``memory/peak_bytes`` when
        the device reports it."""
        cost: dict[str, float | int] = {
            "time/train_seconds": self.elapsed() - self.eval_seconds,
            "time/eval_seconds": self.eval_seconds,
        }
        peak = peak_memory_bytes()
        if peak is not None:
            cost["memory/peak_bytes"] = peak
        return cost


def _evaluate_and_save(
    state: TrainerState,
    step: int,
    evaluate: Callable[[Any], Mapping[str, Any]] | None,
    log: Logger,
    ckpt: Checkpointer,
    clock: _Clock,
    saved_step: int,
    *,
    stop_on_nonfinite: bool,
    force: bool,
) -> bool:
    """Evaluate the model of `state`, log the metrics at `step`, and offer the state to
    the checkpointer; without `evaluate`, offer the state with no metrics.

    With `evaluate`, the time of the evaluation and of the checkpoint is added to
    `clock`, and the cost of the call so far (`_Clock.cost`) is logged at `step`
    after the checkpoint. The clock starts once the steps queued so far have finished,
    so that their time counts as training time.

    **Returns:**

    Whether a checkpoint was written.

    **Raises:**

    `FloatingPointError` with `stop_on_nonfinite` when a metric is not finite, before
    the state is offered; the message names the metrics and `saved_step`, the last
    checkpointed step."""
    if evaluate is None:
        return ckpt.save(step, state, {}, force=force)
    jax.block_until_ready(state)
    began = time.perf_counter()
    metrics = {name: float(value) for name, value in evaluate(state.model).items()}
    log.log(metrics, step)
    nonfinite = sorted(
        name for name, value in metrics.items() if not math.isfinite(value)
    )
    if stop_on_nonfinite and nonfinite:
        raise FloatingPointError(
            f"Non-finite validation metrics at step {step}: {nonfinite}; the state was "
            f"not checkpointed (last checkpoint: step {saved_step})."
        )
    saved = ckpt.save(step, state, metrics, force=force)
    clock.eval_seconds += time.perf_counter() - began
    log.log(clock.cost(), step)
    return saved
