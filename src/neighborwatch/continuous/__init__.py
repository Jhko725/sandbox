"""The true systems, the base class of every vector field, and the solve route."""

from .chen import Chen99 as Chen99, HyperChen05 as HyperChen05
from .lorenz import Lorenz63 as Lorenz63, Lorenz96 as Lorenz96
from .rossler import Rossler76 as Rossler76, Rossler79 as Rossler79
from .tangent import TangentODE as TangentODE
from .vector_field import (
    AbstractVectorField as AbstractVectorField,
    ode_term as ode_term,
    solve_ode as solve_ode,
    SolverConfig as SolverConfig,
)
