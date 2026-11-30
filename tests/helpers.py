# From UniversalForceReconstruction tests/helpers.py at b80a341.
"""Shared test helpers: the named tolerances ``TOL``."""

# Tolerances (float64 throughout). Every tolerance in the suite is an entry here, used
# by name, so that a tolerance is a documented decision rather than a per-test literal.
# Numbers that are *laws* (an asymptotic slope bound, a finite-difference step, a
# magnitude range for a strategy) are not tolerances and stay where the law is stated.
# Each entry says what it bounds and in which unit.
TOL: dict[str, float] = {}
