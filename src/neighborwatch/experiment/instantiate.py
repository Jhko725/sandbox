# From deep_isochron src/deep_isochron/experiment/instantiate.py at f762816.
"""``instantiate``: Hydra's ``_target_`` convention with one change, YAML lists become
tuples.

The package types fixed-size parameters as tuples, such as the terms and the default
weights of a ``Loss``, the jaxtyping hook of the tests checks those annotations at
runtime, and Hydra's own ``instantiate`` produces lists. Nested ``_target_`` mappings
are instantiated recursively; everything else is passed through as plain Python.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hydra.utils import get_method
from omegaconf import DictConfig, ListConfig, OmegaConf


TARGET = "_target_"
"""The key naming the callable."""


def _convert(value: Any) -> Any:
    """`value` with nested targets instantiated and sequences made tuples."""
    if isinstance(value, Mapping):
        if TARGET in value:
            return instantiate(value)
        return {k: _convert(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return tuple(_convert(v) for v in value)
    return value


def instantiate(cfg: Mapping[str, Any] | DictConfig, **overrides: Any) -> Any:
    """Call ``cfg._target_`` with the remaining keys as keyword arguments.

    **Arguments:**

    - `cfg`: the mapping with a ``_target_``; lists become tuples and nested targets
        are instantiated.
    - `overrides`: keyword arguments that take precedence, such as a key that a
        configuration cannot express.

    **Returns:**

    What the target returns.

    **Raises:**

    `ValueError` without a ``_target_``.
    """
    if isinstance(cfg, DictConfig | ListConfig):
        plain = OmegaConf.to_container(cfg, resolve=True)
    else:
        plain = dict(cfg)
    if not isinstance(plain, dict):
        raise ValueError(f"instantiate expects a mapping with {TARGET}, got {plain!r}")
    entries = {str(k): v for k, v in plain.items()}
    if TARGET not in entries:
        raise ValueError(f"no {TARGET} in config {sorted(entries)}")
    target = get_method(entries[TARGET])
    kwargs: dict[str, Any] = {k: _convert(v) for k, v in entries.items() if k != TARGET}
    kwargs.update(overrides)
    return target(**kwargs)
