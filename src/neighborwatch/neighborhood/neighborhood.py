from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, Bool, Float, PyTree

from neighborwatch.continuous.vector_field import ode_term
from neighborwatch.metrics.measure_distances import maximum_mean_discrepancy

from ..custom_types import FloatScalar
from ..loss_functions import AbstractDynamicsLoss
from ..models.neuralode import NeuralODE


class NeuralNeighborhoodFlow(eqx.Module):
    ode: NeuralODE
    order: int = eqx.field(static=True)

    def __init__(
        self,
        ode: NeuralODE,
        order: int = 2,
    ):
        self.ode = ode
        self.order = order

    def __check_init__(self):
        if self.order <= 0:
            raise ValueError("Order must be a positive integer")
        elif self.order > 2:
            raise ValueError("Currently, the maximum supported order is 2")

    def vector_field(
        self, u: tuple[Float[Array, " dim"], Float[Array, " neighbors dim"]]
    ):
        y, Dy = u
        z = y + Dy

        def rhs_y(y_):
            return self.ode.vector_field(y_)

        """TODO: Abstract this part by writing a function that returns the truncated
        Taylor expansion of a given function"""

        def _first_order(y_, z_):
            return eqx.filter_jvp(rhs_y, (y_,), (z_ - y_,))

        def _second_order(y_, z_):
            (dy, dDy_1), (_, dDy_2) = eqx.filter_jvp(
                lambda y__: _first_order(y__, z_), (y_,), (z_ - y_,)
            )
            dDy = 1.5 * dDy_1 + 0.5 * dDy_2
            return dy, dDy

        if self.order == 1:
            dy, dDy = eqx.filter_vmap(
                _first_order, in_axes=(None, 0), out_axes=(None, 0)
            )(y, z)
        else:
            dy, dDy = eqx.filter_vmap(
                _second_order, in_axes=(None, 0), out_axes=(None, 0)
            )(y, z)
        return dy, dDy

    def solve(
        self,
        ts: Float[Array, " time"],
        u0: tuple[Float[Array, " dim"], Float[Array, " neighbors dim"]],
        args=None,
        **kwargs,
    ) -> tuple[Float[Array, " time dim"], Float[Array, " time neighbors dim"]]:
        config = self.ode.solver
        stepsize_controller = config.stepsize_controller(ts)
        sol = dfx.diffeqsolve(
            ode_term(self.vector_field),
            config.solver,
            ts[0],
            ts[-1],
            config.dt0,
            u0,
            args,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=stepsize_controller,
            **kwargs,
        )
        return sol.ys


class NeighborhoodMSELoss(AbstractDynamicsLoss):
    neighbor_traj_length: int = eqx.field(static=True)
    weight: float = eqx.field(static=True, default=1.0)
    taylor_order: int | None = eqx.field(static=True, default=2)

    def propagate_neighborhood(
        self,
        model: NeuralODE,
        t: Float[Array, " time_neigh"],
        u0: Float[Array, " dim"],
        u_neigh0: Float[Array, " neighbors dim"],
        args,
        **kwargs,
    ) -> tuple[
        Float[Array, "time_neigh dim"], Float[Array, "time_neigh neighbors dim"]
    ]:
        if self.taylor_order is None:
            # Use vmapped model to propagate the neighbor positions;
            # amounts to just doing batched solve over the neighborhood
            u0_total = jnp.concatenate((u0.reshape(1, -1), u_neigh0), axis=0)

            def _solve(u_):
                return model.predict(t[:1], u_[None], t)

            u_total = eqx.filter_vmap(_solve, out_axes=1)(u0_total)
            return u_total[:, 0], u_total[:, 1:]

        else:
            model_nn = NeuralNeighborhoodFlow(model, self.taylor_order)
            du0 = u_neigh0 - u0
            u_pred, du_pred = model_nn.solve(
                t, (u0, du0), args, max_steps=8192, **kwargs
            )
            u_nn_pred = rearrange(u_pred, "T D -> T 1 D") + du_pred
            return u_pred, u_nn_pred

    def __call__(
        self,
        model: NeuralODE,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any = None,
        **kwargs: Any,
    ) -> tuple[FloatScalar | list[FloatScalar], dict[str, Array]]:
        t_data: Float[Array, "batch time"]
        u_data: Float[Array, "batch time dim"]
        u_nn_data: Float[Array, "batch time_neighbors neighbors dim"]
        mask: Bool[Array, "batch"]

        t_data, u_data, u_nn_data, mask = (
            batch.ts,
            batch.centers,
            batch.neighbors,
            batch.valid,
        )
        u_nn_data = u_nn_data[:, : self.neighbor_traj_length]

        segment_length = u_data.shape[1]

        # Solve for neighborhood positions along time
        @eqx.filter_vmap
        def _propagate_neighborhood(t_, u0_, u_neigh0_):
            return self.propagate_neighborhood(
                model, t_, u0_, u_neigh0_, args, **kwargs
            )

        u_pred, u_nn_pred = _propagate_neighborhood(
            t_data[:, : self.neighbor_traj_length], u_data[:, 0], u_nn_data[:, 0]
        )

        # If solving for center trajectories for longer time, additionally solve and
        # concatenate
        if segment_length > self.neighbor_traj_length:
            u_pred_rest = eqx.filter_vmap(
                lambda t_, u0_: model.predict(t_[:1], u0_[None], t_)
            )(t_data[:, self.neighbor_traj_length - 1 :], u_pred[:, -1])
            u_pred = jnp.concatenate((u_pred, u_pred_rest[:, 1:]), axis=1)

        # MSE loss for the trajectory
        loss_traj = jnp.mean((u_pred - u_data) ** 2)

        # Compute neighborhood loss using either the neighbor positions or the
        # displacement from the center point to the neighbors
        def neighborhood_loss(
            neigh_pred: Float[Array, "batch time_neigh neighbors dim"],
            neigh_data: Float[Array, "batch time_neigh neighbors dim"],
        ) -> Float[Array, ""]:
            loss_per_sample: Float[Array, " batch"] = jnp.mean(
                jax.vmap(jax.vmap(maximum_mean_discrepancy))(neigh_pred, neigh_data),
                axis=1,
            )
            return jnp.sum(loss_per_sample * mask) / jnp.clip(jnp.sum(mask), min=1)

        loss_neigh = neighborhood_loss(u_nn_pred, u_nn_data)

        loss = loss_traj + self.weight * loss_neigh
        return loss, {"mse": loss_traj, "loss_neighbors": loss_neigh}


class EfficientNeighborhoodMSELoss(NeighborhoodMSELoss):
    neighbor_traj_length: int = eqx.field(static=True)
    weight: float = eqx.field(static=True)
    taylor_order: int | None = eqx.field(static=True)

    def __init__(
        self,
        neighbor_traj_length: int,
        weight: float = 1.0,
        taylor_order: int | None = 2,
    ):
        super().__init__(
            neighbor_traj_length=neighbor_traj_length,
            weight=weight,
            taylor_order=taylor_order,
        )

    def __call__(
        self,
        model: NeuralODE,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any = None,
        **kwargs: Any,
    ) -> tuple[FloatScalar | list[FloatScalar], dict[str, Array]]:
        t_data: Float[Array, "batch time"]
        u_data: Float[Array, "batch time dim"]
        u_nn_data: Float[Array, "batch time_neighbors neighbors dim"]
        mask: Bool[Array, "batch"]

        t_data, u_data, u_nn_data, mask = (
            batch.ts,
            batch.centers,
            batch.neighbors,
            batch.valid,
        )
        u_nn_data = u_nn_data[:, : self.neighbor_traj_length]

        # Solve for neighborhood positions along time

        @eqx.filter_vmap
        def _propagate_neighborhood(t_, u0_, u_neigh0_):
            return self.propagate_neighborhood(
                model, t_, u0_, u_neigh0_, args, **kwargs
            )

        u_pred, u_nn_pred = _propagate_neighborhood(
            t_data[:, : self.neighbor_traj_length], u_data[:, 0], u_nn_data[:, 0]
        )
        u_nn_data_ = rearrange(u_nn_data, "b t n d -> (b n) t d")
        u_pred_rest = eqx.filter_vmap(
            lambda t_, u0_: model.predict(t_[:1], u0_[None], t_),
            in_axes=(None, 0),
        )(t_data[0, : self.neighbor_traj_length], u_nn_data_[:, 0])
        # If solving for center trajectories for longer time, additionally solve and
        # concatenate
        # if segment_length > self.neighbor_traj_length:
        #     u_pred_rest = batched_vmap(
        #         partial(model.solve, args=args, **kwargs), batch_size=batch_size
        #     )(t_data[:, self.neighbor_traj_length - 1 :], u_pred[:, -1])
        #     u_pred = jnp.concatenate((u_pred, u_pred_rest[:, 1:]), axis=1)

        # MSE loss for the trajectory
        loss_traj = jnp.mean(
            jnp.concatenate(
                (
                    jnp.mean((u_pred - u_data) ** 2, axis=(1, 2)),
                    jnp.mean((u_pred_rest - u_nn_data_) ** 2, axis=(1, 2)),
                )
            )
        )

        # Compute neighborhood loss using either the neighbor positions or the
        # displacement from the center point to the neighbors
        def neighborhood_loss(
            neigh_pred: Float[Array, "batch time_neigh neighbors dim"],
            neigh_data: Float[Array, "batch time_neigh neighbors dim"],
        ) -> Float[Array, ""]:
            loss_per_sample: Float[Array, " batch"] = jnp.mean(
                jax.vmap(jax.vmap(maximum_mean_discrepancy))(neigh_pred, neigh_data),
                axis=1,
            )
            return jnp.sum(loss_per_sample * mask) / jnp.clip(jnp.sum(mask), min=1)

        loss_neigh = neighborhood_loss(u_nn_pred, u_nn_data)

        loss = loss_traj + self.weight * loss_neigh
        return loss, {"mse": loss_traj, "loss_neighbors": loss_neigh}
