"""The keys of a run, derived from its one seed.

One run seed gives the five keys that a run draws from: the model initialization, the
neighbor table of the training data, the neighbor table of the validation data, the
training batches and the neighbor draws of the validation batches. Each key is
``jax.random.fold_in(jax.random.key(seed), i)`` with ``i`` a named constant of this
module, so a key does not change when another is added. The noise of the data has its
own seed, which is not derived here. No key is built at import (rule R12).
"""

from __future__ import annotations

from typing import cast

import equinox as eqx
import jax
from jaxtyping import PRNGKeyArray


MODEL_INDEX = 0
"""The index folded into the seed's key for the model initialization."""
TABLE_INDEX = 1
"""The index of the neighbor table of the training data."""
VALIDATION_TABLE_INDEX = 2
"""The index of the neighbor table of the validation data."""
LOADER_INDEX = 3
"""The index of the training batches."""
VALIDATION_DRAWS_INDEX = 4
"""The index of the neighbor draws of the validation batches."""


class RunKeys(eqx.Module):
    """The keys of one run.

    **Fields:**

    - `model`: the key of the model initialization.
    - `table`: the key of the neighbor table of the training data.
    - `validation_table`: the key of the neighbor table of the validation data.
    - `loader`: the key of the training batches.
    - `validation_draws`: the key of the neighbor draws of the validation batches.
    """

    model: PRNGKeyArray
    table: PRNGKeyArray
    validation_table: PRNGKeyArray
    loader: PRNGKeyArray
    validation_draws: PRNGKeyArray

    @classmethod
    def from_seed(cls, seed: int) -> RunKeys:
        """The keys of the run with the run seed `seed`.

        **Arguments:**

        - `seed`: the run seed.

        **Returns:**

        A `RunKeys` whose fields are ``fold_in(key(seed), i)`` for the module's
        constants ``i``.
        """
        root = jax.random.key(seed)
        # ty reads an equinox constructor as returning `Module`; type-level only.
        return cast(
            RunKeys,
            cls(
                model=jax.random.fold_in(root, MODEL_INDEX),
                table=jax.random.fold_in(root, TABLE_INDEX),
                validation_table=jax.random.fold_in(root, VALIDATION_TABLE_INDEX),
                loader=jax.random.fold_in(root, LOADER_INDEX),
                validation_draws=jax.random.fold_in(root, VALIDATION_DRAWS_INDEX),
            ),
        )
