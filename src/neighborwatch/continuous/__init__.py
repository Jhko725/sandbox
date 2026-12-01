"""The true systems, the base class of every vector field, the variational equations,
and the solve route."""

from .chen import Chen99 as Chen99, HyperChen05 as HyperChen05
from .lorenz import Lorenz63 as Lorenz63, Lorenz96 as Lorenz96
from .rossler import Rossler76 as Rossler76, Rossler79 as Rossler79
from .solve import (
    solve_ode as solve_ode,
    solve_ode_batch as solve_ode_batch,
    SolverConfig as SolverConfig,
)
from .variational import VariationalEquations as VariationalEquations
from .vector_field import (
    AbstractVectorField as AbstractVectorField,
    ode_term as ode_term,
)
