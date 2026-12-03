---
type: architecture
status: current
updated: 2026-12-03
sources:
  - "docs/architecture.md of the branch docs-conventions at 5b78193"
  - "plans/2026-12-01-contracts.md"
  - "plans/2026-12-01-contracts-round-2.md"
  - "plans/2026-12-02-runner.md"
---

# Architecture

The code trains Neural ODEs on chaotic time series so that the learned vector field is
accurate locally, in its Jacobian, as well as statistically, in its long-term invariant
measure. The Neighborhood method of the paper *Watch Your Neighbors* adds to the
trajectory loss a loss on how phase-space neighborhoods deform, which carries Jacobian
information without observing the Jacobian. The systems, metrics and baselines exist to
generate the data and to evaluate that claim. This page is the module map as of the
branch `runner`; it changes in the same commit as any module move, rename, addition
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
The branch `runner` added the trainer, the run directory and the experiment layer
([`decisions/0006-trainer-run-experiment.md`](decisions/0006-trainer-run-experiment.md)).

The directories that hold modules are `continuous/`, `analysis/`, `metrics/`,
`transforms/`, `data/`, `models/`, `neighborhood/`, `losses/`, `training/`,
`evaluation/`, `experiment/`, `utils/`, `plotting/`, `plotting/plots/` and `plotting/styles/`.

```text
src/neighborwatch/
├── continuous/       vector_field (AbstractVectorField, ode_term) · solve
│                     (SolverConfig, solve_ode, solve_ode_batch) · ★ variational
│                     (VariationalEquations) · Lorenz63/96 · Rossler76/79 · Chen99 /
│                     HyperChen05
├── analysis/         jacobian (the one route to a Jacobian) · lyapunov (the three
│                     estimates and calculate_lyapunov) · characteristic_time
├── metrics/          pointwise (MSE, RMSE, cosine, valid prediction time) ·
│                     statistical (spectral Hellinger) · measure_distances (MMD,
│                     Sinkhorn through ott-jax) · error
├── transforms/       AbstractBijection, Standardization, TransformedODE
├── linalg.py         modified Gram-Schmidt
├── data/             dataset (TimeSeriesDataset, to_hdf5, from_hdf5,
│                     generate_ode_dataset) · view (DatasetView with training and with_dataset) ·
│                     loaders
│                     (Batch, NeighborData, SegmentData with draw_batch,
│                     gather_batch, training_batches, validation_batches)
├── models/           abstract (AbstractDynamicsModel, AbstractJacobianModel,
│                     AbstractVectorFieldModel) · neuralode (NeuralODE) · build
│                     (build_mlp, build_neural_ode)
├── neighborhood/     ★ noise (estimate_noise_level) · selection (SelectionSettings
│                     with cache_key, find_outer_radius, search_neighbors,
│                     build_neighbor_table, load_or_build_table, validation_table) ·
│                     table (NeighborTable with save and load)
├── losses/           ★ loss (Loss) · prediction (Prediction, rollout) · terms
│                     (trajectory, neighborhood, unconditional and conditional
│                     regularization, Jacobian matching) · discrepancies (MMD, paired
│                     displacement) · evolution (evolve_neighborhood)
├── training/         trainer (Trainer, TrainerState) · schedules (Constant) ·
│                     loggers · checkpoint (OrbaxCheckpointer) · evaluation
│                     (Evaluator)
├── evaluation/       metric (AbstractMetric, evaluate_model) · reference
│                     (EvaluationReference) · rollouts (Rollouts, forecast) · pointwise
│                     (valid prediction time, cosine similarity, Jacobian, vector-field
│                     and flow-map Jacobian errors)
├── experiment/       run (Run) · experiment (Experiment, load_run, load_model) ·
│                     provenance (run_metadata, git_state) · instantiate
│                     (instantiate) · logging (build_logger) · seeds (RunKeys)
├── utils/            array · tree · hashing (hash_arrays)
├── io.py             load a model from a checkpoint of the old trainer (load_model,
│                     load_experiment); the branch `evaluation` deletes it
├── custom_types.py
└── plotting/         axes_setters, custom_types
    ├── plots/        line and band, violin, comparison, scatter
    └── styles/       dash_gridded.mplstyle

scripts/
├── data_generation/generate_ode_data.py   Hydra; configs/system/
├── train.py                               Hydra; the tree configs/ at the root
├── analysis_lyapunov.py, analysis_sinkhorn.py   configs_analysis/
├── checks/                                the check scripts of `prek.toml`
└── docs/generate_references.py            writes docs/references.md

configs/     train.yaml and the groups data/ model/ method/ training/ launcher/

tests/       one file per contract (test_vector_field, test_models,
             test_dataset_identity, test_neighbor_selection, test_neighbor_cache,
             test_neighbor_draws, test_losses, test_loaders, test_training,
             test_experiment), test_lyapunov and test_data_generation (slow), test_check_changes, test_imports,
             test_metrics_statistical, oracles.py, helpers.py, conftest.py
notebooks/   analysis/ · datasets/ · evaluation/ · visualization/ · prototyping/
```

A star marks the method core, which is Joon's (rule R1 of
[`coding-standards.md`](coding-standards.md)): `neighborhood/`, `losses/` and
`continuous/variational.py`. The branch `contracts` rearranged it from `neighborhood/neighborhood.py`,
`neighborhood/radius_selection.py` and `loss_functions.py`, which it deleted.

The notebooks still import the three old package names and do not run against this
tree; the tag `iclr2027-submission` keeps the state in which they ran.

## Data flow of one training run

`generate_ode_data.py` integrates a system of `continuous/` with `solve_ode_batch`,
builds one `TimeSeriesDataset` per split and writes each with `to_hdf5`, which stores
the content hash. `scripts/train.py` composes `configs/train.yaml` and calls
`Experiment.from_config` with Hydra's output directory, which is the run directory.
`from_config` loads the training and the validation file. `DatasetView.training`
computes a `Standardization` from the training states, and `with_dataset` gives the
view of the validation file with that standardization, the noise level and the noise
seed. `RunKeys.from_seed(cfg.seed)` gives
the keys of the run. For a method with a `selection` block, `load_or_build_table` reads or
builds the neighbor table of the training set, and `validation_table` builds the one of
the validation set with the training radii. Each view becomes a `SegmentData`, a
record of device arrays, which holds the table's eligible slots as a `NeighborData`. `cfg.method.loss` is a `Loss`: its `rollout`
makes one `Prediction` per batch, and its terms are weighted and summed. `Loss.check`
runs against the model and both data records.

`Experiment.train` hands `training_batches` to `Trainer.train`. Each step reads its
loss weights from the schedule, and the jitted step takes the batch as an argument.
Every `eval_every` steps the `Evaluator` computes the validation metrics on the fixed
`validation_batches`, and the checkpointer keeps the latest state and the one with the
lowest `val/trajectory_loss`. The run directory,
`results/<dataset>/noise=<level>/<method>/<tag>/seed=<k>`, holds `config.yaml`,
`metadata.json` and `checkpoints/`; `load_run` and `load_model` reopen it. The
evaluation lives in the notebooks under `notebooks/evaluation/` until the branch
`evaluation`.

## Known issues in the structure

- **[code]** `metrics/` holds two families under one name: the metrics that came from
  the former package `dynamical_systems` and `metrics/error.py` from
  `dynamics_discovery`.
- **[code]** `custom_types.py` exists twice, at the package root and in `plotting/`.
- **[deduced]** The evaluation metrics are defined per notebook, so no script
  regenerates the paper's tables.
