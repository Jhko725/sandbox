# From UniversalForceReconstruction tests/test_imports.py at b80a341.
"""Every module of `neighborwatch` imports."""

import importlib
from pathlib import Path

import neighborwatch


def _module_names() -> list[str]:
    """Dotted names of every .py file of `neighborwatch`, including directories
    without __init__.py."""
    assert neighborwatch.__file__ is not None
    root = Path(neighborwatch.__file__).parent
    names = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


def test_import_every_module() -> None:
    """Every module of `neighborwatch` imports on CPU."""
    for name in _module_names():
        importlib.import_module(name)
