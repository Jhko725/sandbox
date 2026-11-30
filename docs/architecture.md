---
type: architecture
status: current
updated: 2026-11-30
sources:
  - "docs/architecture.md of the branch docs-conventions at 5b78193"
---

# Architecture

The code trains Neural ODEs on chaotic time series so that the learned vector field is
accurate locally, in its Jacobian, as well as statistically, in its long-term invariant
measure. The Neighborhood method of the paper *Watch Your Neighbors* adds to the
trajectory loss a loss on how phase-space neighborhoods deform, which carries Jacobian
information without observing the Jacobian. The systems, metrics and baselines exist to
generate the data and to evaluate that claim. This page is the module map as of the
branch `conventions`; it changes in the same commit as any module move, rename,
addition or removal.

## Layout

The repository is a `uv` workspace. The root project `sandbox` depends on three
packages under `packages/`, and the Hydra scripts and the notebooks use them. The
branch `prune-and-fold` folds the three packages into one package, `neighborwatch`,
under `src/` ([`roadmap.md`](roadmap.md)).

```text
packages/
├── dynamical_systems/        the ground-truth side: ODEs, tangent dynamics, metrics
│   └── src/dynamical_systems/
│       ├── continuous/       AbstractODE · Lorenz63/96 · Rossler76/79 · Chen99 /
│       │                     HyperChen05 · FitzhughNagumo · TangentODE
│       ├── analysis/         lyapunov · jacobian · characteristic_time
│       ├── metrics/          pointwise (MSE, RMSE, cosine, valid prediction time) ·
│       │                     statistical (spectral Hellinger) · measure_distances
│       │                     (MMD, Sinkhorn through ott-jax)
│       ├── transforms/       AbstractBijection, Standardize, TransformedODE
│       └── linalg.py, utils.py
├── dynamics_discovery/       the learned side: data, models, losses, training
│   └── src/dynamics_discovery/
│       ├── data/             TimeSeriesDataset · loaders (SegmentLoader and the
│       │                     batching strategies) · utils.generate_ode_dataset
│       ├── models/           AbstractDynamicsModel, AbstractLatentDynamicsModel ·
│       │                     NeuralODE · ODEModel · LatentRNN, LatentLSTM
│       ├── neighborhood/     ★ AdjacencyMatrix, NeighborhoodSegmentLoader,
│       │                     NeuralNeighborhoodFlow, NeighborhoodMSELoss,
│       │                     EfficientNeighborhoodMSELoss; radius_selection
│       ├── loss_functions.py ★ MSELoss, JacobianMatchingMSE,
│       │                     TangentEvolutionMatchingMSE, PushforwardMatchingMSE,
│       │                     DySLIMLoss
│       ├── pushforward.py    ★ local pushforward-matrix estimation
│       ├── training/         BaseTrainer · VanillaTrainer · MultitermTrainer
│       ├── nn/               InvertibleLinear · RNNCell
│       ├── io.py             save and load a model (orbax and eqx)
│       ├── misc.py           load_experiment, calculate_lyapunov, solve_batch
│       └── metrics/error.py, preprocessing.py, custom_types.py, utils/{array,tree}.py
└── matplotlib_utils/         axes_setters, plots (line and band, violin, comparison,
                              scatter), styles

scripts/
├── data_generation/generate_ode_data.py   Hydra; configs/system/
├── training/train_baselines.py            Hydra; groups model/ data/ method/ training/ launcher/
├── analysis_lyapunov.py, analysis_sinkhorn.py   configs_analysis/
├── checks/                                the check scripts of `prek.toml`
└── docs/generate_references.py            writes docs/references.md

tests/       test_imports.py, conftest.py, helpers.py
notebooks/   analysis/ · datasets/ · evaluation/ · visualization/ · isochrons/ · prototyping/
```

A star marks the method core, which is Joon's (rule R1 of
[`coding-standards.md`](coding-standards.md)): `neighborhood/`, `loss_functions.py`
and `pushforward.py` of `dynamics_discovery`.

## Data flow of one training run

`generate_ode_data.py` integrates an ODE of `dynamical_systems` and writes HDF5.
`train_baselines.py` loads the file as a `TimeSeriesDataset`, standardizes it and adds
noise. `cfg.method.loader_partial` builds the loader; for the Neighborhood method this
is a `NeighborhoodSegmentLoader`, which selects the inner and outer radii and samples
neighbor segments. `cfg.method.loss_fn` is a `NeighborhoodMSELoss` or a baseline, and
`VanillaTrainer.train` runs optax and logs to wandb. Checkpoints land under
`results/<name>/<subsavedir>/`. The evaluation lives in the notebooks under
`notebooks/evaluation/`.

## Known issues in the structure

- **[code]** The metrics are split between `dynamical_systems.metrics` and
  `dynamics_discovery.metrics.error`, and Lyapunov exponents are computed both in
  `dynamical_systems.analysis.lyapunov` and in `dynamics_discovery.misc.calculate_lyapunov`
  (`misc.py:43`).
- **[code]** `pushforward.py` keeps `estimate_pushforward_matrices_old` (`:147`) beside
  `estimate_pushforward_matrices` (`:46`).
- **[code]** The one package test is
  `packages/dynamical_systems/tests/test_metrics_statistical.py`, outside the root
  `tests/` that pytest collects.
- **[deduced]** The evaluation metrics are defined per notebook, so no script
  regenerates the paper's tables.
