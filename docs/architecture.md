---
type: architecture
status: current
updated: 2026-12-01
sources:
  - "docs/architecture.md of the branch docs-conventions at 5b78193"
  - "plans/2026-12-01-contracts.md"
---

# Architecture

The code trains Neural ODEs on chaotic time series so that the learned vector field is
accurate locally, in its Jacobian, as well as statistically, in its long-term invariant
measure. The Neighborhood method of the paper *Watch Your Neighbors* adds to the
trajectory loss a loss on how phase-space neighborhoods deform, which carries Jacobian
information without observing the Jacobian. The systems, metrics and baselines exist to
generate the data and to evaluate that claim. This page is the module map as of the
branch `contracts`; it changes in the same commit as any module move, rename, addition
or removal.

## Layout

The repository holds one package, `neighborwatch`, under `src/`, which the Hydra
scripts, the tests and the notebooks use
([`decisions/0001-package-layout.md`](decisions/0001-package-layout.md)). The branch
`contracts` gave it four contracts: the model
([`decisions/0002-model-contract.md`](decisions/0002-model-contract.md)), the dataset
([`decisions/0003-dataset-identity.md`](decisions/0003-dataset-identity.md)), the
neighbor table ([`decisions/0004-neighbor-table.md`](decisions/0004-neighbor-table.md))
and the loss ([`decisions/0005-loss-of-terms.md`](decisions/0005-loss-of-terms.md)).

The directories that hold modules are `continuous/`, `analysis/`, `metrics/`,
`transforms/`, `data/`, `models/`, `neighborhood/`, `losses/`, `training/`, `utils/`,
`plotting/`, `plotting/plots/` and `plotting/styles/`.

```text
src/neighborwatch/
├── continuous/       vector_field (AbstractVectorField, SolverConfig, solve_ode,
│                     ode_term) · Lorenz63/96 · Rossler76/79 · Chen99 / HyperChen05 ·
│                     TangentODE
├── analysis/         jacobian (the one route to a Jacobian) · lyapunov ·
│                     characteristic_time
├── metrics/          pointwise (MSE, RMSE, cosine, valid prediction time) ·
│                     statistical (spectral Hellinger) · measure_distances (MMD,
│                     Sinkhorn through ott-jax) · error
├── transforms/       AbstractBijection, Standardize, TransformedODE
├── linalg.py         modified Gram-Schmidt
├── data/             dataset (TimeSeriesDataset, Coordinates, the content hash) ·
│                     identity (DatasetView, load_view, apply_view) · loaders (Batch,
│                     SegmentLoader and the batching strategies) ·
│                     utils.generate_ode_dataset
├── models/           abstract (AbstractDynamicsModel, AbstractJacobianModel,
│                     AbstractVectorFieldModel) · neuralode (NeuralODE) · build
│                     (build_mlp, build_neural_ode)
├── neighborhood/     ★ noise (estimate_noise_level) · selection (SelectionSettings,
│                     find_outer_radius, search_neighbors, build_neighbor_table) ·
│                     table (NeighborTable) · cache (cache_key, load_or_build_table,
│                     validation_table)
├── losses/           ★ loss (Loss) · prediction (Prediction, rollout) · terms
│                     (trajectory, neighborhood, unconditional and conditional
│                     regularization, Jacobian matching) · discrepancies (MMD, paired
│                     displacement) · propagation (second_order, first_order, exact)
├── training/         BaseTrainer · VanillaTrainer
├── utils/            array · tree
├── io.py             load a model from a training checkpoint
├── misc.py           load_experiment, calculate_lyapunov, solve_batch
├── custom_types.py
└── plotting/         axes_setters, custom_types
    ├── plots/        line and band, violin, comparison, scatter
    └── styles/       dash_gridded.mplstyle

scripts/
├── data_generation/generate_ode_data.py   Hydra; configs/system/
├── training/train_baselines.py            Hydra; groups model/ data/ method/ training/ launcher/
├── analysis_lyapunov.py, analysis_sinkhorn.py   configs_analysis/
├── checks/                                the check scripts of `prek.toml`
└── docs/generate_references.py            writes docs/references.md

tests/       one file per contract (test_vector_field, test_models,
             test_dataset_identity, test_neighbor_selection, test_neighbor_cache,
             test_losses), test_training_bridge (slow), test_imports,
             test_metrics_statistical, oracles.py, helpers.py, conftest.py
notebooks/   analysis/ · datasets/ · evaluation/ · visualization/ · prototyping/
```

A star marks the method core, which is Joon's (rule R1 of
[`coding-standards.md`](coding-standards.md)): `neighborhood/` and `losses/`. The
branch `contracts` rearranged it from `neighborhood/neighborhood.py`,
`neighborhood/radius_selection.py` and `loss_functions.py`, which it deleted.

The notebooks still import the three old package names and do not run against this
tree; the tag `iclr2027-submission` keeps the state in which they ran.

## Data flow of one training run

`generate_ode_data.py` integrates a system of `continuous/` and writes HDF5 with a
content hash. `train_baselines.py` calls `load_view`, which standardizes the clean
training set and adds noise with the noise seed, and `apply_view` for the noisy
validation set. For a method with a `selection` block, `load_or_build_table` reads or
builds the neighbor table of the training set, and `validation_table` builds the one of
the validation set with the training radii. `cfg.method.loader_partial` builds a
`SegmentLoader`, which yields a `Batch` of center segments and, with a table, of
neighbor segments. `cfg.method.loss_fn` is a `Loss`: its `rollout` makes one
`Prediction` per batch, and its terms are weighted and summed. The script calls
`Loss.check` before `VanillaTrainer.train`, which runs optax and logs to wandb.
Checkpoints land under `results/<name>/<subsavedir>/`. The evaluation lives in the
notebooks under `notebooks/evaluation/`.

## Known issues in the structure

- **[code]** `metrics/` holds two families under one name: the metrics that came from
  the former package `dynamical_systems` and `metrics/error.py` from
  `dynamics_discovery`. Lyapunov
  exponents are computed both in `analysis/lyapunov.py` and in
  `misc.calculate_lyapunov`.
- **[code]** `custom_types.py` exists twice, at the package root and in `plotting/`.
- **[deduced]** The evaluation metrics are defined per notebook, so no script
  regenerates the paper's tables.
