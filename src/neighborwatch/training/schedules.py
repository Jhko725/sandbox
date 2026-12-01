# From deep_isochron src/deep_isochron/training/schedules.py at f762816.
"""Loss-weight schedules, owned by the trainer.

A schedule turns ``(state, step)`` into the mapping of loss weights by term name that
``Loss`` consumes, and updates its state from the step's loss terms, all inside the
jitted training step, so the state lives in ``TrainerState.schedule_state`` and
survives a checkpoint. The state's type is the schedule's type parameter: ``None`` for
a stateless schedule. ``Constant`` is the only schedule here.
"""

import abc
from collections.abc import Mapping
from typing import Generic, TypeVar

import equinox as eqx
from jaxtyping import Array, Float, Int


S = TypeVar("S")
"""The schedule's state: ``None`` when stateless, or an array pytree, which is
checkpointed."""


class AbstractLossSchedule(eqx.Module, Generic[S]):
    """A loss-weight schedule: `weights` at a step from a state that `update` advances
    with the step's loss terms."""

    @abc.abstractmethod
    def init(self) -> S:
        """The state at step 0: ``None``, or array leaves only, since it is
        checkpointed."""

    @abc.abstractmethod
    def weights(self, state: S, step: Int[Array, ""]) -> Mapping[str, Float[Array, ""]]:
        """The loss weights at `step`, by the name of the loss term they weight."""

    def update(self, state: S, step: Int[Array, ""], terms: Mapping[str, Array]) -> S:
        """The state after the step's loss `terms`; the identity by default."""
        return state


class Constant(AbstractLossSchedule[None]):
    """Fixed weights, one per loss term; no state.

    **Arguments:**

    - `values`: The weights by term name, as scalar arrays so that they are leaves of
        the pytree and a new value does not compile a new program.
    """

    values: Mapping[str, Float[Array, ""]]

    def init(self) -> None:
        """No state."""
        return None

    def weights(
        self, state: None, step: Int[Array, ""]
    ) -> Mapping[str, Float[Array, ""]]:
        """`values`, at every step."""
        return self.values
