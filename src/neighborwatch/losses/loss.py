"""A loss as a set of named weighted terms over one shared prediction."""

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from neighborwatch.data.loaders import Batch, SegmentLoader
from neighborwatch.models import AbstractDynamicsModel

from .prediction import rollout
from .propagation import get_propagation
from .terms import AbstractTerm


Weight = float | Float[Array, ""]


class Loss(eqx.Module):
    """A weighted sum of named terms, each computed from one prediction of the batch.

    A method is a configuration of this class (decision 10.11). The prediction is
    computed once per batch by `rollout`, with the neighbors of the exact neighbor solve
    and the model's Jacobians only when a term needs them (decision 10.12). The weights
    are passed in at the call, and `default_weights` stand in when none are.

    **Fields:**

    - `terms`: the terms by name.
    - `default_weights`: the weight of each term, by the same names.
    - `propagation`: the name of the propagation of the neighbors (`PROPAGATIONS`), or
        `None` when no term needs neighbors.
    - `neighbor_rollout_length`: the number of times over which neighbors are evolved,
        given with `propagation`.
    """

    terms: dict[str, AbstractTerm]
    default_weights: dict[str, float]
    propagation: str | None = eqx.field(static=True)
    neighbor_rollout_length: int | None = eqx.field(static=True)

    def __init__(
        self,
        terms: Mapping[str, AbstractTerm],
        default_weights: Mapping[str, float],
        propagation: str | None,
        neighbor_rollout_length: int | None,
    ):
        """**Raises:**

        `ValueError` when `terms` and `default_weights` have different names; when a
        term needs neighbors and `propagation` or `neighbor_rollout_length` is missing,
        or when no term does and either is given; when `propagation` is unknown; or
        when `neighbor_rollout_length` is below 1.
        """
        if set(terms) != set(default_weights):
            raise ValueError(
                f"The terms {sorted(terms)} and the default weights "
                f"{sorted(default_weights)} have different names."
            )
        given = propagation is not None, neighbor_rollout_length is not None
        needed = any(term.needs_neighbors for term in terms.values())
        if given != (needed, needed):
            raise ValueError(
                "propagation and neighbor_rollout_length are given exactly when a "
                f"term needs neighbors; needed: {needed}, given: {given}."
            )
        if propagation is not None:
            get_propagation(propagation)
        if neighbor_rollout_length is not None and neighbor_rollout_length < 1:
            raise ValueError(
                f"neighbor_rollout_length must be at least 1, got "
                f"{neighbor_rollout_length}."
            )
        self.terms = dict(terms)
        self.default_weights = dict(default_weights)
        self.propagation = propagation
        self.neighbor_rollout_length = neighbor_rollout_length

    @property
    def needs_exact_neighbors(self) -> bool:
        """Whether a term reads the neighbors of the exact neighbor solve."""
        return any(term.needs_exact_neighbors for term in self.terms.values())

    @property
    def needs_jacobians(self) -> bool:
        """Whether a term reads the model's Jacobians."""
        return any(term.needs_jacobians for term in self.terms.values())

    def check(self, model: AbstractDynamicsModel, loader: SegmentLoader) -> None:
        """Check before training that the model and the loader give every term what it
        needs.

        **Arguments:**

        - `model`: the model to train.
        - `loader`: the loader of the training batches.

        **Raises:**

        `ValueError` naming every term whose needs are not met: neighbors that the
        loader does not yield, or a neighbor rollout longer than it yields; a model
        that is not the term's `model_requirement`; or, for a term that needs
        neighbors, a model that is not the propagation's `model_requirement`.
        """
        problems = [
            problem
            for name, term in self.terms.items()
            for problem in self._unmet_needs(name, term, model, loader)
        ]
        if problems:
            raise ValueError("; ".join(problems) + ".")

    def _unmet_needs(
        self,
        name: str,
        term: AbstractTerm,
        model: AbstractDynamicsModel,
        loader: SegmentLoader,
    ) -> list[str]:
        """The needs of the term `name` that `model` and `loader` do not meet, each as
        a sentence that names the term."""
        problems = []
        if not isinstance(model, term.model_requirement):
            problems.append(
                f"term {name!r} needs a model of class "
                f"{term.model_requirement.__name__}, got {type(model).__name__}"
            )
        if not term.needs_neighbors:
            return problems
        if loader.neighbor_table is None or loader.neighbor_rollout_length is None:
            problems.append(
                f"term {name!r} needs neighbors, and the loader has no neighbor table"
            )
        elif (
            self.neighbor_rollout_length is not None
            and loader.neighbor_rollout_length < self.neighbor_rollout_length
        ):
            problems.append(
                f"term {name!r} needs neighbors over {self.neighbor_rollout_length} "
                f"times, and the loader yields {loader.neighbor_rollout_length}"
            )
        if self.propagation is not None:
            requirement = get_propagation(self.propagation).model_requirement
            if not isinstance(model, requirement):
                problems.append(
                    f"term {name!r} needs neighbors propagated by "
                    f"{self.propagation!r}, which needs a model of class "
                    f"{requirement.__name__}, got {type(model).__name__}"
                )
        return problems

    def compute_terms(
        self, model: AbstractDynamicsModel, batch: Batch
    ) -> tuple[dict[str, Float[Array, ""]], dict[str, Float[Array, ""]]]:
        """The value of every term on one prediction of `batch`.

        **Arguments:**

        - `model`: the model.
        - `batch`: the batch.

        **Returns:**

        The values by term name, and a dictionary of further scalars to log, which no
        term fills yet.
        """
        prediction = rollout(
            model,
            batch,
            self.propagation,
            self.neighbor_rollout_length,
            exact_neighbors=self.needs_exact_neighbors,
            jacobians=self.needs_jacobians,
        )
        values = {name: term(prediction, batch) for name, term in self.terms.items()}
        return values, {}

    def __call__(
        self,
        model: AbstractDynamicsModel,
        batch: Batch,
        weights: Mapping[str, Weight] | None = None,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        """The weighted sum of the terms.

        **Arguments:**

        - `model`: the model.
        - `batch`: the batch.
        - `weights`: the weight of each term by name, or `None` for
            `default_weights`.

        **Returns:**

        The sum over terms of weight times value, and the values by term name merged
        with the further scalars of `compute_terms`.

        **Raises:**

        `ValueError` when `weights` has other names than `terms`.
        """
        if weights is None:
            weights = self.default_weights
        if set(weights) != set(self.terms):
            raise ValueError(
                f"The weights {sorted(weights)} have other names than the terms "
                f"{sorted(self.terms)}."
            )
        values, aux = self.compute_terms(model, batch)
        total = sum(
            (weights[name] * values[name] for name in self.terms), start=jnp.zeros(())
        )
        return total, values | aux
