# From UniversalForceReconstruction tests/test_imports.py at b80a341.
"""Every module of the three packages imports."""

import importlib
from pathlib import Path
from types import ModuleType

import dynamical_systems
import dynamics_discovery
import matplotlib_utils


PACKAGES: tuple[ModuleType, ...] = (
    dynamical_systems,
    dynamics_discovery,
    matplotlib_utils,
)


def _module_names(package: ModuleType) -> list[str]:
    """Dotted names of every .py file of `package`, including directories without
    __init__.py."""
    assert package.__file__ is not None
    root = Path(package.__file__).parent
    names = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


def test_import_every_module() -> None:
    """Every module of `PACKAGES` imports on CPU."""
    for package in PACKAGES:
        for name in _module_names(package):
            importlib.import_module(name)
