"""The variational equations of a vector field, at first and second order."""

import equinox as eqx
from jaxtyping import Array, Float

from .vector_field import AbstractVectorField


class VariationalEquations(AbstractVectorField):
    """A vector field for a center, with its Taylor expansion to `order` for each
    displacement from the center.

    The losses evolve a neighborhood with it, and the Lyapunov exponents evolve tangent
    vectors with it at order 1. The expansion is evaluated at the neighbor position
    `center + displacement` by forward-mode derivatives of the field along
    `neighbor - center`, so that the arithmetic is that of the neighborhood flow of the
    submitted method (commit `3b12b0d`). At order 1 the displacements follow
    `d' = J(c) d`; at order 2 they follow `d' = J(c) d + H(c)[d, d] / 2`.

    The state is the pair `(center, displacements)`, with one displacement per row, and
    a solve returns the same pair with a leading time axis on each array. Any number of
    displacements is accepted.

    **Fields:**

    - `field`: the vector field that is expanded.
    - `order`: 1 or 2, the order of the expansion.
    - `dim`: the `dim` of `field`, set by the constructor: the number of components of
      the center and of each displacement, and not the size of the whole state.
    """

    field: AbstractVectorField
    order: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(self, field: AbstractVectorField, order: int) -> None:
        """Set the fields, and `dim` to that of `field`.

        **Raises:**

        `ValueError` when `order` is not 1 or 2.
        """
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order}.")
        self.field = field
        self.order = order
        self.dim = field.dim

    def vector_field(
        self, u: tuple[Float[Array, " dim"], Float[Array, "displacements dim"]]
    ) -> tuple[Float[Array, " dim"], Float[Array, "displacements dim"]]:
        """The time derivatives of the center and of each displacement.

        **Arguments:**

        - `u`: the center and the displacements from it, one per row.

        **Returns:**

        The time derivative of the center and of each displacement, as the same pair.
        """
        center, displacements = u
        neighbors = center + displacements

        def first(center_, neighbor_):
            return eqx.filter_jvp(
                self.field.vector_field, (center_,), (neighbor_ - center_,)
            )

        def second(center_, neighbor_):
            """Nested JVP trick from Nzoyem et al. 2025 for computing the second order 
            Taylor expansion."""
            # The derivative of `J(y) w` along `w` is `H(y)[w, w] - J(y) w`, since `w`
            # depends on `y`; `1.5 J w + 0.5 (H[w, w] - J w)` is `J w + H[w, w] / 2`.
            (center_rate, linear), (_, curvature) = eqx.filter_jvp(
                lambda center__: first(center__, neighbor_),
                (center_,),
                (neighbor_ - center_,),
            )
            return center_rate, 1.5 * linear + 0.5 * curvature

        expansion = first if self.order == 1 else second
        return eqx.filter_vmap(expansion, in_axes=(None, 0), out_axes=(None, 0))(
            center, neighbors
        )
