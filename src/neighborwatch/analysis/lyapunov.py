import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..continuous import (
    AbstractVectorField,
    solve_ode,
    solve_ode_batch,
    SolverConfig,
    VariationalEquations,
)
from ..linalg import gram_schmidt


def lyapunov_naive(
    ode: AbstractVectorField,
    u0: Float[Array, " dim"],
    t: Float[Array, " time_perturb"],
    config: SolverConfig,
) -> tuple[Float[Array, "time_perturb dim"], Float[Array, "time_perturb dim"]]:
    """Evaluate the local Lyapunov exponent by naively integrating the tangent dynamics.

    For long time calculations, this method is unstable and result in unreliable
    estimate of the Lyapunov exponents.
    """
    # The tangent vectors are the displacements of the variational equations at first
    # order, one per component of the state.
    equations = VariationalEquations(ode, order=1, num_displacements=ode.dim)
    states = solve_ode(equations, t, equations.pack(u0, jnp.identity(ode.dim)), config)
    u, displacements = equations.unpack(states)

    # The displacements are rows; their singular values are those of the columns.
    eigvals = jnp.linalg.svdvals(jnp.swapaxes(displacements, -1, -2))

    Dt = jnp.expand_dims(t - t[0], axis=-1)
    lya = jnp.log(eigvals) / Dt

    return lya, u


def lyapunov_gr(
    ode: AbstractVectorField,
    u0: Float[Array, " dim"],
    t: Float[Array, " time_perturb"],
    config: SolverConfig,
) -> tuple[Float[Array, "time_perturb dim"], Float[Array, "time_perturb dim"]]:
    """Evaluate the local Lyapunov exponent by integrating the tangent dynamics
    and performing Gram-Schmidt orthonormalization every time step to prevent the
    the tangent vectors from collapsing onto the largest eigenvector direction."""
    # The tangent vectors are the displacements of the variational equations at first
    # order, one per component of the state.
    equations = VariationalEquations(ode, order=1, num_displacements=ode.dim)
    log_norm_sum = jnp.zeros(ode.dim)

    carry = t[0], u0, jnp.identity(ode.dim), log_norm_sum

    def _inner(carry, t1):
        t0, u0_, tangent0, log_norm_sum0 = carry
        state1 = solve_ode(
            equations,
            jnp.stack((t0, t1)),
            equations.pack(u0_, tangent0.T),
            config,
        )[-1]
        u1, displacements1 = equations.unpack(state1)
        # gram_schmidt reads the tangent vectors as columns; the displacements are rows.
        tangent1_gr, tangent1_norm = gram_schmidt(displacements1.T)
        log_norm_sum1 = log_norm_sum0 + jnp.log(tangent1_norm)
        carry_new = t1, u1, tangent1_gr, log_norm_sum1
        return carry_new, (log_norm_sum1, u1)

    _, (log_norm_sums, u_vals) = jax.lax.scan(_inner, carry, t[1:])
    log_norm_sums = jnp.concatenate(
        [jnp.expand_dims(log_norm_sum, 0), log_norm_sums], axis=0
    )
    u_vals = jnp.concatenate([jnp.expand_dims(u0, 0), u_vals], axis=0)
    Dt = jnp.expand_dims(t - t[0], axis=-1)
    return log_norm_sums / Dt, u_vals


def perturb(
    u0: Float[Array, " dim"],
    norm_perturb: float,
    num_perturbs: int,
    key: jax.random.PRNGKey,
) -> Float[Array, "num_perturb dim"]:
    p = jax.random.normal(key, (num_perturbs, len(u0)))
    p_normed = p / jnp.linalg.norm(p, axis=-1, keepdims=True)
    return u0 + norm_perturb * p_normed


def lyapunov_nonlinear(
    ode: AbstractVectorField,
    u0: Float[Array, " dim"],
    t: Float[Array, " time_perturb"],
    config: SolverConfig,
    key: jax.random.PRNGKey,
    norm_perturb: float = 1e-6,
    num_perturbs: int = 25,
) -> tuple[Float[Array, " time_perturb"], Float[Array, "time_perturb dim"]]:
    """Evaluate the local Lyapunov exponent by integrating trajectories from
    perturbed initial positions, then calculating the divergence of trajectories
    over time.

    Since the original nonlinear dynamics instead of the linearized tangent dynamics
    is integrated, this quantity is referred to as the nonlinear local Lyapunov
    exponents (NLLEs).

    Note that due to the nature of the computation, this method is much more memory and
    compute intensive than the other methods.
    """

    u0_total: Float[Array, "n_perturbs+1 dim"] = jnp.concatenate(
        (jnp.expand_dims(u0, 0), perturb(u0, norm_perturb, num_perturbs, key)), axis=0
    )

    u_total: Float[Array, "n_perturbs+1 time_perturb dim"] = solve_ode_batch(
        ode, t, u0_total, config, batch_size=0
    )
    u, u_perturbs = u_total[0], u_total[1:]

    error_norm = jnp.mean(jnp.linalg.norm(u_perturbs - u, axis=-1), axis=0)
    lya = jnp.log(error_norm / norm_perturb) / (t - t[0])
    return lya, u


@eqx.filter_jit
def calculate_lyapunov(model, t, u0, batch_size: int):
    lyas = jax.lax.map(
        lambda u0_: lyapunov_gr(
            model, u0_, t, SolverConfig(rtol=1e-7, atol=1e-7, max_steps=None)
        )[0],
        u0,
        batch_size=batch_size,
    )
    return jnp.mean(lyas[:, -1], axis=0)
