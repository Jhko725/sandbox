"""Hand-written Jacobians of the true systems, the oracles of `jacobian` (rule R10).

The five for Lorenz63, Chen99, HyperChen05, Rossler76 and Rossler79 moved here from
the methods `jacobian` of those classes, which differentiation of `vector_field`
replaced. The one for Lorenz96 is new.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float
from neighborwatch.continuous import (
    Chen99,
    HyperChen05,
    Lorenz63,
    Lorenz96,
    Rossler76,
    Rossler79,
)


def lorenz63_jacobian(system: Lorenz63, u: Float[Array, " 3"]) -> Float[Array, "3 3"]:
    """The Jacobian of the Lorenz63 vector field at `u`."""
    x, y, z = u
    return jnp.asarray(
        [
            [-system.sigma, system.sigma, 0],
            [system.rho - z, -1, -x],
            [y, x, -system.beta],
        ]
    )


def chen99_jacobian(system: Chen99, u: Float[Array, " 3"]) -> Float[Array, "3 3"]:
    """The Jacobian of the Chen99 vector field at `u`."""
    x, y, z = u
    return jnp.asarray(
        [
            [-system.a, system.a, 0],
            [system.c - system.a - z, system.c, -x],
            [y, x, -system.b],
        ]
    )


def hyperchen05_jacobian(
    system: HyperChen05, u: Float[Array, " 4"]
) -> Float[Array, "4 4"]:
    """The Jacobian of the HyperChen05 vector field at `u`."""
    x, y, z, _ = u
    return jnp.asarray(
        [
            [-system.a, system.a, 0, 1],
            [system.d - z, system.c, -x, 0],
            [y, x, -system.b, 0],
            [0, z, y, system.r],
        ]
    )


def rossler76_jacobian(system: Rossler76, u: Float[Array, " 3"]) -> Float[Array, "3 3"]:
    """The Jacobian of the Rossler76 vector field at `u`."""
    x, _, z = u
    return jnp.asarray(
        [
            [0, -1, -1],
            [1, system.a, 0],
            [z, 0, x - system.c],
        ]
    )


def rossler79_jacobian(system: Rossler79, u: Float[Array, " 4"]) -> Float[Array, "4 4"]:
    """The Jacobian of the Rossler79 vector field at `u`."""
    x, _, z, _ = u
    return jnp.asarray(
        [
            [0, -1, -1, 0],
            [1, system.a, 0, 1],
            [z, 0, x, 0],
            [0, 0, -system.c, system.d],
        ]
    )


def lorenz96_jacobian(
    system: Lorenz96, u: Float[Array, " dim"]
) -> Float[Array, "dim dim"]:
    """The Jacobian of the Lorenz96 vector field at `u`, for `dim` at least 4.

    Component `i` of the field is `(u[i-1] - u[i+2]) * u[i+1] - u[i] + F`, indices
    modulo `dim`, so row `i` has `u[i+1]` in column `i-1`, `-1` in column `i`,
    `u[i-1] - u[i+2]` in column `i+1` and `-u[i+1]` in column `i+2`. Written by index
    here, not by `jnp.roll` as in the class.
    """
    n = system.dim
    i = jnp.arange(n)
    previous, next_, second_next = (i - 1) % n, (i + 1) % n, (i + 2) % n
    jac = -jnp.eye(n)
    jac = jac.at[i, previous].add(u[next_])
    jac = jac.at[i, next_].add(u[previous] - u[second_next])
    return jac.at[i, second_next].add(-u[next_])
