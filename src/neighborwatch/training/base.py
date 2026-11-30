from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import numpy as np
import optax
import orbax.checkpoint as ocp
import wandb
from jaxtyping import PRNGKeyArray
from orbax.checkpoint._src.checkpoint_managers.preservation_policy import BestN

from neighborwatch.data.loaders import SegmentLoader
from neighborwatch.loss_functions import AbstractDynamicsLoss
from neighborwatch.models.abstract import AbstractDynamicsModel


class BaseTrainer(ABC):
    optimizer: optax.GradientTransformation
    max_epochs: int
    savedir: Path
    savename: str
    logger: wandb.sdk.wandb_run.Run

    def __init__(
        self,
        optimizer: optax.GradientTransformation,
        max_epochs: int,
        savedir: Path | str,
        savename: str,
        wandb_entity: str | None = None,
        wandb_project: str | None = None,
        wandb_mode: Literal["online", "offline", "disabled", "shared"] = "online",
    ):
        self.optimizer = optimizer
        self.max_epochs = max_epochs

        self.savedir = Path(savedir)
        self.savename = savename

        self.logger = wandb.init(
            entity=wandb_entity, project=wandb_project, mode=wandb_mode
        )

    def train(
        self,
        model: AbstractDynamicsModel,
        loss_fn: AbstractDynamicsLoss,
        train_loader: SegmentLoader,
        validation_loader: SegmentLoader | None = None,
        args: Any = None,
        metric_fns: dict[str, Callable] | None = None,
        *,
        key: PRNGKeyArray,
        config: dict | None = None,
        **kwargs,
    ):
        step_fn = self.make_step_fn(
            loss_fn, train_loader, validation_loader, metric_fns
        )

        opt_state = self.optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        key_train, key_validation = jax.random.split(key)
        if validation_loader is None:
            loader_state = (train_loader.init(key_train), None)
            save_metric_name = "loss_train"
        else:
            loader_state = (
                train_loader.init(key_train),
                validation_loader.init(key_validation),
            )
            save_metric_name = "loss_validation"

        ckpt_manager = ocp.CheckpointManager(
            (self.savedir / self.savename).resolve(),
            options=ocp.CheckpointManagerOptions(
                preservation_policy=BestN(
                    get_metric_fn=lambda metrics: metrics[save_metric_name],
                    reverse=True,
                    n=1,
                )
            ),
            metadata=None if config is None else config["model"],
        )

        with self.logger as logger:
            if config is not None:
                self.logger.config.update(config)

            with ckpt_manager as mngr:
                loss_history = []
                for step in range(self.max_epochs):
                    loss, log_dict, model_next, loader_state, opt_state = step_fn(
                        model, args, loader_state, opt_state
                    )
                    logger.log(log_dict, step=step)

                    print(f"{step=}, {loss=}")
                    loss_history.append(loss.item())
                    mngr.save(
                        step,
                        args=ocp.args.StandardSave(eqx.filter(model, eqx.is_array)),
                        metrics=log_dict,
                    )
                    model = model_next
        return model, np.asarray(loss_history)

    @abstractmethod
    def make_step_fn(
        self,
        loss_fn: AbstractDynamicsLoss,
        train_loader: SegmentLoader,
        validation_loader: SegmentLoader | None,
        metric_fn_dict: dict[str, Callable] | None,
    ) -> Callable: ...

    @property
    def savedir(self) -> Path:
        return self.__savedir

    @savedir.setter
    def savedir(self, value: Path | str):
        self.__savedir = Path(value)
        self.__savedir.mkdir(parents=True, exist_ok=True)

    @property
    def savepath(self) -> Path:
        return self.savedir / self.savename
