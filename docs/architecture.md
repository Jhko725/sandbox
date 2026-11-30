---
type: architecture
status: current
updated: 2026-12-01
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
branch `prune-and-fold`; it changes in the same commit as any module move, rename,
addition or removal.

## Layout

The repository holds one package, `neighborwatch`, under `src/`, which the Hydra
scripts, the tests and the notebooks use. It was folded from three workspace packages
on the branch `prune-and-fold`, and the subpackage names are theirs
([`decisions/0001-package-layout.md`](decisions/0001-package-layout.md)). The origin of
each part is given on the right: (S) `dynamical_systems`, the ground-truth side; (D)
`dynamics_discovery`, the learned side; (P) `matplotlib_utils`.

The directories that hold modules are `continuous/`, `analysis/`, `metrics/`,
`transforms/`, `data/`, `models/`, `neighborhood/`, `losses/`, `training/`, `utils/`,
`plotting/`,
`plotting/plots/` and `plotting/styles/`.

```text
src/neighborwatch/
├── continuous/       (S) AbstractODE · Lorenz63/96 · Rossler76/79 · Chen99 /
│                     HyperChen05 · TangentODE
├── analysis/         (S) lyapunov · jacobian · characteristic_time
├── metrics/          (S) pointwise (MSE, RMSE, cosine, valid prediction time) ·
│                     statistical (spectral Hellinger) · measure_distances (MMD,
│                     Sinkhorn through ott-jax); (D) error
├── transforms/       (S) AbstractBijection, Standardize, TransformedODE
├── linalg.py         (S) modified Gram-Schmidt
├── data/             (D) TimeSeriesDataset · loaders (SegmentLoader and the batching
│                     strategies) · utils.generate_ode_dataset
├── models/           (D) AbstractDynamicsModel · NeuralODE
├── neighborhood/     ★ (D) AdjacencyMatrix, NeighborhoodSegmentLoader,
│                     NeuralNeighborhoodFlow, NeighborhoodMSELoss,
│                     EfficientNeighborhoodMSELoss; radius_selection
├── losses/           ★ (D) Loss, Prediction and rollout; the terms, the neighborhood
│                     discrepancies and the three neighbor propagations
├── loss_functions.py ★ (D) MSELoss, JacobianMatchingMSE, DySLIMLoss
├── training/         (D) BaseTrainer · VanillaTrainer
├── utils/            (D) array · tree
├── io.py             (D) load a model from a training checkpoint
├── misc.py           (D) load_experiment, calculate_lyapunov, solve_batch
├── custom_types.py   (D)
└── plotting/         (P) axes_setters, custom_types
    ├── plots/        (P) line and band, violin, comparison, scatter
    └── styles/       (P) dash_gridded.mplstyle

scripts/
├── data_generation/generate_ode_data.py   Hydra; configs/system/
├── training/train_baselines.py            Hydra; groups model/ data/ method/ training/ launcher/
├── analysis_lyapunov.py, analysis_sinkhorn.py   configs_analysis/
├── checks/                                the check scripts of `prek.toml`
└── docs/generate_references.py            writes docs/references.md

tests/       test_imports.py, test_metrics_statistical.py, conftest.py, helpers.py
notebooks/   analysis/ · datasets/ · evaluation/ · visualization/ · prototyping/
```

A star marks the method core, which is Joon's (rule R1 of
[`coding-standards.md`](coding-standards.md)): `neighborhood/` and `loss_functions.py`.
`pushforward.py`, the third file of the method core, was deleted on this branch.

The notebooks still import the three old package names and do not run against this
tree; the tag `iclr2027-submission` keeps the state in which they ran.

## Data flow of one training run

`generate_ode_data.py` integrates an ODE of `continuous/` and writes HDF5.
`train_baselines.py` loads the file as a `TimeSeriesDataset`, standardizes it and adds
noise. `cfg.method.loader_partial` builds the loader; for the Neighborhood method this
is a `NeighborhoodSegmentLoader`, which selects the inner and outer radii and samples
neighbor segments. `cfg.method.loss_fn` is a `NeighborhoodMSELoss` or a baseline, and
`VanillaTrainer.train` runs optax and logs to wandb. Checkpoints land under
`results/<name>/<subsavedir>/`. The evaluation lives in the notebooks under
`notebooks/evaluation/`.

## Known issues in the structure

- **[code]** `metrics/` holds two families under one name: the metrics that came from
  `dynamical_systems` and `metrics/error.py` from `dynamics_discovery`. Lyapunov
  exponents are computed both in `analysis/lyapunov.py` and in
  `misc.calculate_lyapunov`.
- **[code]** `custom_types.py` exists twice, at the package root and in `plotting/`.
- **[deduced]** The evaluation metrics are defined per notebook, so no script
  regenerates the paper's tables.
