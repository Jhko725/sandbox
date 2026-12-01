from pathlib import Path

import equinox as eqx
import jax

from neighborwatch.io import load_model
from neighborwatch.metrics import (
    cosine_similarity as cosine_similarity,
    maximum_mean_discrepancy as maximum_mean_discrepancy,
    mean_squared_error as mean_squared_error,
    sinkhorn_divergence as sinkhorn_divergence,
)
from neighborwatch.models import NeuralODE


def load_experiment(
    exp_type: str,
    key: int,
    downsample: int,
    train_length: int,
    noise: float,
    rootdir,
) -> NeuralODE:
    loaddir = Path(rootdir) / f"downsample={downsample}/len={train_length}/{exp_type}"
    if exp_type == "neighborhood":
        loaddir = loaddir / "weight=1.0"
    elif exp_type == "proxy_tangent_evolution":
        loaddir = loaddir / "weight=0.001"

    model_paths = list(loaddir.glob(f"*_noise={noise}_key={key}*"))
    if len(model_paths) == 0:
        raise ValueError("No models found with the given conditions")
    elif len(model_paths) > 1:
        raise ValueError("Multiple models found with the given conditions!")
    else:
        return load_model(model_paths[0])


@eqx.filter_jit
def predict_batch(model, t, u0_batch, *, batch_size: int | None):
    def _predict(u0_):
        return model.predict(t[:1], u0_[None], t)

    return jax.lax.map(_predict, u0_batch, batch_size=batch_size)
