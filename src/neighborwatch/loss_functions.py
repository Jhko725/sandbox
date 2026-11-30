import abc
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree

from neighborwatch.analysis.jacobian import jacobian
from neighborwatch.continuous import AbstractVectorField
from neighborwatch.metrics.measure_distances import maximum_mean_discrepancy

from .custom_types import FloatScalar
from .models.abstract import AbstractDynamicsModel


class AbstractDynamicsLoss(eqx.Module, strict=True):
    """
    A protocol defining the function signature for loss functions that are compatible
    with the training methods in this library.
    """

    @abc.abstractmethod
    def __call__(
        self,
        model: AbstractDynamicsModel,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any,
        **kwargs: Any,
    ) -> FloatScalar: ...


class MSELoss(AbstractDynamicsLoss):
    batch_size: int | None = None

    def __call__(
        self,
        model: AbstractDynamicsModel,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any = None,
        **kwargs: Any,
    ) -> FloatScalar:
        t_data, u_data = batch.ts, batch.centers

        @eqx.filter_vmap
        def _mse(t_data_: Float[Array, " time"], u_data_):
            u_pred = model.predict(t_data_[:1], u_data_[:1], t_data_)
            return jnp.mean((u_pred - u_data_) ** 2)

        mse_batch = _mse(t_data, u_data)
        mse_total = jnp.mean(mse_batch)
        return mse_total, {"mse": mse_total}


class JacobianMatchingMSE(AbstractDynamicsLoss):
    jacobian_fn: Callable = eqx.field(static=True)
    jacobian_weight: float
    batch_size: int | None

    def __init__(
        self,
        ode_true: AbstractVectorField,
        jacobian_weight: float = 1.0,
        batch_size: int | None = None,
    ):
        self.jacobian_fn = lambda t, u: jacobian(ode_true, u)
        self.jacobian_weight = jacobian_weight
        self.batch_size = batch_size

    def __call__(
        self,
        model: AbstractDynamicsModel,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any = None,
        **kwargs: Any,
    ) -> FloatScalar:
        t_data, u_data = batch.ts, batch.centers

        @eqx.filter_vmap
        def _mse(t_data_: Float[Array, " time"], u_data_):
            u_pred = model.predict(t_data_[:1], u_data_[:1], t_data_)
            return jnp.mean((u_pred - u_data_) ** 2)

        @eqx.filter_vmap
        def _jac_loss(t_data_: Float[Array, " time"], u_data_):
            jac_pred = jacobian(model, u_data_[0])
            jac_true = self.jacobian_fn(t_data_[0], u_data_[0])
            return jnp.mean((jac_pred - jac_true) ** 2)

        mse_total = jnp.mean(_mse(t_data, u_data))
        jac_loss_total = jnp.mean(_jac_loss(t_data, u_data))

        loss = mse_total + self.jacobian_weight * jac_loss_total

        return loss, {
            "mse": mse_total,
            "jac_loss": jac_loss_total,
        }


class DySLIMLoss(AbstractDynamicsLoss):
    lambda_1: float
    lambda_2: float
    batch_size: int | None = None

    def __call__(
        self,
        model: AbstractDynamicsModel,
        batch: PyTree[Float[Array, "batch ..."]],
        args: Any,
        **kwargs: Any,
    ) -> FloatScalar:
        t_data, u_data = batch.ts, batch.centers

        @eqx.filter_vmap
        def _solve(
            ts: Float[Array, " time"], u0: Float[Array, " dim"]
        ) -> Float[Array, "time dim"]:
            return model.predict(ts[:1], u0[None], ts)

        u_pred: Float[Array, "batch time dim"] = _solve(t_data, u_data[:, 0])

        mse_total = jnp.mean((u_pred - u_data) ** 2)

        mmd1 = eqx.filter_vmap(
            maximum_mean_discrepancy,
            in_axes=(1, None),
            out_axes=0,
        )(u_pred, u_data[:, 0])
        mmd1_total = jnp.mean(mmd1)

        mmd2 = eqx.filter_vmap(
            maximum_mean_discrepancy,
            in_axes=(1, 1),
            out_axes=0,
        )(u_pred, u_data)
        mmd2_total = jnp.mean(mmd2)

        train_loss = mse_total + self.lambda_1 * mmd1_total + self.lambda_2 * mmd2_total
        return train_loss, {"mse": mse_total, "mmd_1": mmd1_total, "mmd_2": mmd2_total}
