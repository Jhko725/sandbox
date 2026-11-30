# From UniversalForceReconstruction tests/helpers.py at b80a341.
"""Shared test helpers: the named tolerances ``TOL`` and solver settings ``SOLVER``."""

from neighborwatch.continuous import SolverConfig


# Tolerances (float64 throughout). Every tolerance in the suite is an entry here, used
# by name, so that a tolerance is a documented decision rather than a per-test literal.
# Numbers that are *laws* (an asymptotic slope bound, a finite-difference step, a
# magnitude range for a strategy) are not tolerances and stay where the law is stated.
# Each entry says what it bounds and in which unit.
TOL: dict[str, float] = {
    # Absolute and relative, in the units of the vector field's derivative: autodiff
    # against a hand-written Jacobian, equal up to float64 rounding.
    "jacobian": 1e-12,
    # Absolute and relative, in the units of the state per unit time: the transformed
    # field against the same composition written out, equal up to float64 rounding.
    "transformed_field": 1e-12,
    # Absolute and relative, in the units of the state: an adaptive solve at
    # SOLVER["tight"] against the matrix exponential of SciPy.
    "linear_solve": 1e-8,
}

# Solver settings of the tests, each with what it is for.
SOLVER: dict[str, SolverConfig] = {
    # An adaptive solve well below TOL["linear_solve"], with no bound on the steps.
    "tight": SolverConfig(rtol=1e-12, atol=1e-12, max_steps=None),
}
