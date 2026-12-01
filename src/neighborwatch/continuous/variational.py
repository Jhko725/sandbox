"""The variational equations of a vector field, at first and second order."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class VariationalEquations(AbstractVectorField):
    """A vector field for a center, with its Taylor expansion to `order` for each of
    `num_displacements` displacements from the center.

    The losses evolve a neighborhood with it, and the Lyapunov exponents evolve tangent
    vectors with it at order 1. The expansion is evaluated at the neighbor position
    `center + displacement` by forward-mode derivatives of the field along
    `neighbor - center`, so that the arithmetic is that of the neighborhood flow of the
    submitted method (commit `3b12b0d`). At order 1 the displacements follow
    `d' = J(c) d`; at order 2 they follow `d' = J(c) d + H(c)[d, d] / 2`.

    The state is one flat array: the center, then the displacements one after another.
    `pack` builds it and `unpack` splits it.

    **Fields:**

    - `field`: the vector field that is expanded.
    - `order`: 1 or 2, the order of the expansion.
    - `num_displacements`: the number of displacements carried with the center.
    - `dim`: the number of components of the state, set by the constructor.
    """

    field: AbstractVectorField
    order: int = eqx.field(static=True)
    num_displacements: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(
        self, field: AbstractVectorField, order: int, num_displacements: int
    ) -> None:
        """Set the fields, and `dim` to the size of the center and every displacement.

        **Raises:**

        `ValueError` when `order` is not 1 or 2.
        """
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order}.")
        self.field = field
        self.order = order
        self.num_displacements = num_displacements
        self.dim = field.dim * (1 + num_displacements)

    def pack(
        self,
        center: Float[Array, " field_dim"],
        displacements: Float[Array, "displacements field_dim"],
    ) -> Float[Array, " dim"]:
        """The state of a center and its displacements.

        **Arguments:**

        - `center`: the center.
        - `displacements`: the displacements from the center, one per row.

        **Returns:**

        The center followed by the displacements, as one flat array.
        """
        return jnp.concatenate((center, displacements.reshape(-1)))

    def unpack(
        self, u: Float[Array, "*time dim"]
    ) -> tuple[
        Float[Array, "*time field_dim"],
        Float[Array, "*time displacements field_dim"],
    ]:
        """The center and the displacements of a state, the inverse of `pack`.

        **Arguments:**

        - `u`: the state, with any leading axes, such as the times of a solve.

        **Returns:**

        The center and the displacements, one per row, with the leading axes of `u`.
        """
        field_dim = self.field.dim
        center = u[..., :field_dim]
        displacements = u[..., field_dim:].reshape(
            *u.shape[:-1], self.num_displacements, field_dim
        )
        return center, displacements

    def vector_field(self, u: Float[Array, " dim"]) -> Float[Array, " dim"]:
        """The time derivatives of the center and of each displacement.

        **Arguments:**

        - `u`: the state, as `pack` builds it.

        **Returns:**

        The time derivative of the state, in the layout of `pack`.
        """
        center, displacements = self.unpack(u)
        neighbors = center + displacements

        def first(center_, neighbor_):
            return eqx.filter_jvp(
                self.field.vector_field, (center_,), (neighbor_ - center_,)
            )

        def second(center_, neighbor_):
            # The derivative of `J(y) w` along `w` is `H(y)[w, w] - J(y) w`, since `w`
            # depends on `y`; `1.5 J w + 0.5 (H[w, w] - J w)` is `J w + H[w, w] / 2`.
            (center_rate, linear), (_, curvature) = eqx.filter_jvp(
                lambda center__: first(center__, neighbor_),
                (center_,),
                (neighbor_ - center_,),
            )
            return center_rate, 1.5 * linear + 0.5 * curvature

        expansion = first if self.order == 1 else second
        center_rate, displacement_rates = eqx.filter_vmap(
            expansion, in_axes=(None, 0), out_axes=(None, 0)
        )(center, neighbors)
        return self.pack(center_rate, displacement_rates)
