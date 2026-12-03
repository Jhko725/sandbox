---
type: roadmap
status: current
updated: 2026-12-03
sources:
  - "plans/2026-11-30-conventions.md"
  - "docs/roadmap.md of the branch docs-conventions at 5b78193"
  - "plans/2026-12-01-contracts.md"
  - "Project document claude/roadmap-and-glossary-contracts-2026-11-30.md, third revision"
  - "plans/2026-12-01-contracts-round-2.md"
  - "plans/2026-12-02-runner.md"
  - "plans/2026-12-03-evaluation.md"
---

# Roadmap

The current plan for `neighborwatch`, branch by branch. This file is kept correct now:
finished work is appended to the *Done* ledger at the bottom, one row per item in
chronological order, and the history is `git log -p docs/roadmap.md`. It is updated in
the same commit as the work that changes it. Decisions live in `docs/decisions/` and in
the change documents under `docs/changes/`.

The submission state is kept by the tag `iclr2027-submission` at `3b12b0d`, the commit
behind the ICLR 2027 submission that was withdrawn on 2026-11-13. The repository is free to
change behind it.

## Branch 1: `conventions` (merged on 2026-11-30)

The working conventions of UniversalForceReconstruction, ported to this repository. The
branch is planned in [`plans/2026-11-30-conventions.md`](plans/2026-11-30-conventions.md),
and its change document is
[`2026-11-30-conventions.md`](changes/2026-11-30-conventions.md).

| Unit | Item |
|---|---|
| 0 | Create the branch and the tag, and commit the plan |
| 1 | Remove the empty package, make CUDA optional, and move two notebooks |
| 2 | Add the task runner, the hooks, the check scripts, the test configuration and CI |
| 3 | Add `CLAUDE.md`, the `implementer` agent, the Claude hooks and rules, and the `docs/` tree |
| 4 | Write the documents of the branch, then stop for Joon's review |

## Branch 2: `prune-and-fold` (merged on 2026-11-30)

Created from `master` after Joon had merged `conventions`, and planned in the same
document. It deleted the code that the paper no longer needs and folded the three
packages into one package, `neighborwatch`, without changing what the remaining code
computes.

| Unit | Item |
|---|---|
| 5 | Record the loss histories of three short training runs before any deletion |
| 6 | Delete the agreed code |
| 7 | Fold the three packages into `neighborwatch` |
| 8 | Write the documents of the branch, then stop for Joon's review |

## Branch 3: `contracts` (merged on 2026-12-02)

The branch gives every method one model interface, one dataset identity, one neighbor
table and one way to compose a loss. It is planned in
[`plans/2026-12-01-contracts.md`](plans/2026-12-01-contracts.md). It rearranges the
method core (rule R1) without changing what the submitted method computes, except where
the plan names a decision of Joon's. The existing training script keeps running
throughout.

| Unit | Item |
|---|---|
| 0 | Commit the plan, this roadmap and the glossary changes; delete the agreed files |
| 1 | One vector-field base class for true systems and models, and one route to a Jacobian |
| 2 | The model contract: prediction from a context, the Jacobian and the vector field as three rungs |
| 3 | Dataset identity: a clean dataset with a hash, and a view with a noise seed and recorded coordinates |
| 4 | Neighbor selection: the noise estimate, the radius rules, one search, a fixed-shape neighbor table |
| 5 | The cache of the neighbor table, the batch record and one loader |
| 6 | The loss as named weighted terms: prediction, neighbor propagation, discrepancies |
| 7 | The remaining terms, the check against the old classes, and their deletion |
| 8 | Write the documents of the branch, then stop for Joon's review |

Round 2 applies Joon's review of round 1 (`7d79038`). It is planned in
[`plans/2026-12-01-contracts-round-2.md`](plans/2026-12-01-contracts-round-2.md), and
its units are numbered from 0 again.

| Unit | Item |
|---|---|
| 0 | Open the round: the glossary row, the findings, this table and the bibliography; citations in the docstrings of the six systems |
| 1 | One solve route: `continuous/solve.py`, `solve_ode_batch`, and `context_length` fixed on the vector-field rung |
| 2 | The variational equations as a vector field; the Lyapunov code on `solve_ode` |
| 3 | The loss interface: `evolve_neighborhood`, defaults on `AbstractTerm`, `JacobianMatchingTerm(system)` |
| 4 | `Standardization`, `TimeSeriesDataset.to_hdf5`, one hash helper, one Lorenz63 helper for the tests |
| 5 | The dataset as the raw file and `DatasetView` as the owner of every transform; the loader takes arrays |
| 6 | The generation script writes a `TimeSeriesDataset` |
| 7 | Neighbor selection without module constants and without its own chunking |
| 8 | Table input and output as methods; the cache key with the PRNG key |
| 9 | Write the documents of the round, run the full tier, then stop for Joon's review |

Round 3 applies Joon's review of round 2 (`79f5d0e`). Joon settled its design in the
session of 2026-12-02, so it has no plan document: its decisions are in the *Design* of
the [change document](changes/2026-12-01-contracts.md), and its items are in *Done*.

## Branch 4: `runner` (merged on 2026-12-03)

The branch ports the trainer, the run object and the experiment layer of
`deep_isochron` (its ADR-0009 and ADR-0011), with a loader that hands batches to the
trainer, validation on fixed segments, one run seed and one script, `scripts/train.py`.
It is planned in [`plans/2026-12-02-runner.md`](plans/2026-12-02-runner.md). It also
counts every rollout in steps and takes the initial step out of the means over time,
which are Joon's decisions on the method core (rule R1).

| Unit | Item |
|---|---|
| 0 | Commit the plan and this roadmap; mark `contracts` merged; rewrite the verification row |
| 1 | Loggers, the checkpointer and the constant loss-weight schedule, copied from `deep_isochron` |
| 2 | `Trainer` and `TrainerState`: a pure training step and a state that is one checkpoint |
| 3 | The rollout counted in steps, and the means over time without the initial step |
| 4 | The loader hands out batches; the old trainer and its script are deleted |
| 5 | The evaluator: one validation number that is comparable across methods |
| 6 | `Run`, `Experiment`, the run seed, the configuration tree and `scripts/train.py` |
| 7 | Write the documents of the branch, then stop for Joon's review |

## Branch 5: `evaluation` (current)

The branch replaces the analysis scripts by one evaluation of a run, records what a
run costs, and holds the exit check of the refactor. Its first implementation is
planned in [`plans/2026-12-03-evaluation.md`](plans/2026-12-03-evaluation.md). Joon set
the order of the last two steps on 2026-12-03: the first runs on the regenerated data
come before the exit check, which trains on those data.

| Unit | Item |
|---|---|
| 0 | Commit the plan and this roadmap; mark `runner` merged; add findings F20 to F22 |
| 1 | The cost of a run: times and peak memory in the log and in the metadata |
| 2 | The data file records how its Lyapunov spectrum was computed; `power_spectrum1d` corrected |
| 3 | The metric contract, the reference, the rollouts, and five metrics without a long run |
| 4 | The KL divergence, from a design document to code |
| 5 | The four distribution metrics on one long run, and the Lyapunov error |
| 6 | `evaluate_run`, the file `evaluation.nc`, `configs/evaluate.yaml` and `scripts/evaluate.py` |
| 7 | `collect_runs` and `scripts/collect.py`: one table over runs and one over seeds |
| 8 | Delete the analysis scripts, `io.py` and `TimeSeriesDataset.downsample` |
| 9 | Write the documents of the branch, then stop for Joon's review |

After Joon's review, two steps of his own close the branch.

| Step | Item | Settles |
|---|---|---|
| 1 | Row V1 of [`verification.md`](verification.md) | Joon regenerates the stored data and runs 100 steps of each method on them |
| 2 | Exit check | Vanilla, DySLIM and the Neighborhood method on Lorenz63 at 10% noise and three seeds, read against the submission's claims, the Jacobian error first; the annulus against the nearest-neighbor table; the long-run settings and the cost of each metric |

Joon moved row V1 here from the end of the branch `runner` on 2026-12-03.

## Branch 6: `baselines`

The branch ports JacobianODE (Eisen et al., NeurIPS 2025) into the subpackage
`baselines/`, so that it runs on our data, in our coordinates and under our evaluation.
The port uses free-running prediction and has no teacher forcing. Claude writes it from
a design document, and Joon reviews it. WP-NODE is not ported: the contracts admit it
unchanged, it has no public code to validate a port against, and it reports no Jacobian
metric.

| Step | Item | Settles |
|---|---|---|
| 1 | Run the forcing test in the authors' code at `d03bada`: JacobianODE and their Neural ODE, each with the published teacher forcing and with free-running prediction, on Lorenz and on Lorenz96 with 12 dimensions at 10% noise, five seeds per arm, with the learning-rate schedule the same in every arm | whether free-running JacobianODE still has a lower Jacobian error than the free-running Neural ODE |
| 2 | Write the design document of the port | the derivation, the conventions and the oracles |
| 3 | Port the model, the loop closure loss and the prediction from a context | the code |
| 4 | Check the port against the authors' code on fixed inputs, from fixtures made with a small network | agreement of the Jacobian, the vector field, the prediction and the loop closure loss |
| 5 | Train the port in one of the authors' settings at five seeds | agreement with the free-running arm of the forcing test within the spread over seeds |

The fixtures are made by a script that runs the authors' code. PyTorch stays out of the
`dev` group: an optional dependency group pins the authors' package if it resolves, and
otherwise the script runs in their environment.

## Experiments

Each stage needs the stage before it, and stage 1 needs branch 5. Three gates decide
what follows.

### Stage 1: foundations

| Item | Needs |
|---|---|
| Hold a design round on the pointwise Jacobian metrics, using the checkpoints of the exit check | branch 5 |
| Check the neighbor distances on the stored 18-dimensional Lorenz96 data, and whether `find_r_max` at the submission's settings raises on it. | branch 3 |
| Add one benchmark whose vector field is not a polynomial | the runner |
| Measure how the kernel values and the gradient of the MMD discrepancy change with dimension | the loss terms |
| Train Vanilla and the Neighborhood method on spline-smoothed data | the runner |

### Stage 2: the loss

| Item | Needs |
|---|---|
| Compare kinds of neighborhood discrepancy, each at its best number of neighbors per center: the MMD discrepancy as submitted, the MMD discrepancy on displacements scaled by the outer radius, and the paired displacement discrepancy with squared error, with a Huber penalty and after group averaging | stage 1 |
| Compare three ways to evolve a neighborhood: the variational equations at first order, at second order, and the exact neighbor solve | stage 1 |
| Revise the fixed bandwidths of the MMD discrepancy (finding F15) | stage 1 |
| Design round on the high-dimensional method: patch neighbors and their loss through the variational equations, the covariance term with a noise correction, and neighbors in a latent space. | stage 1 |

**Gate A.** Joon picks the neighborhood discrepancy and the way to evolve a
neighborhood. Every later model is trained with them.

**Gate B.** Joon reads the two-by-two comparison of Jacobian error (Vanilla and the
Neighborhood method, on raw and on spline-smoothed data) and decides whether to
continue as planned or to change the strategy.

### Stage 3: comparisons and scaling

| Item | Needs |
|---|---|
| Train every method on one system at two network sizes, ours and JacobianODE's, with the same hidden layers for every method | gates A and B, and branch 6 |
| Train the final models on every system and noise level, the ported JacobianODE among them | the row above |
| Train with the neighborhood loss and the DySLIM loss together | the final models |
| Map where the method works: Lorenz96 at 6, 12, 18 and 40 dimensions, at several dataset sizes, with full-state and with patch neighbors | the final models and the high-dimensional round |
| Train on one spatially extended system | the map, and only if it shows the method working beyond 18 dimensions |
| Repeat the comparison with teacher forcing for every method | the forcing test, and only if it shows that forcing decides JacobianODE's result |
| Measure the time, the peak memory and the FLOPs of one training step per method on a fixed batch, one process per method | the final models |

### Stage 4: applications

| Item | Needs |
|---|---|
| Compute the pointwise Jacobian metrics on the final models | stage 3 |
| Run an extended Kalman filter that uses the model's Jacobian | stage 3 |
| Stabilize an unstable periodic orbit by linear feedback from the model's Jacobian | stage 3, and optional |

### Stage 5: theory and writing

| Item | Needs |
|---|---|
| Write up the replication of Park et al. with a well-trained Vanilla model | nothing |
| Derive the bias of the chosen loss and of the trajectory loss for a linear system with Gaussian noise | gate A |
| Rewrite the paper around derivative supervision without derivative labels | stages 3 and 4 |

**Gate C.** Joon picks the venue. ICML needs the map, the comparison with JacobianODE
and one application to show a clear advantage. Otherwise the paper goes to *Chaos*. For
ICML, Joon also decides here whether WP-NODE is ported as a further baseline.

## Open topics

- The trainer now has three copies (`deep_isochron`, `CONTEXT_FLUX_NO`, this
  repository). A common package is the next step when one of them changes.
- Noise-level estimators from the correlation integral (Schreiber 1993, Diks 1996), as
  the fallback for coarsely sampled data.
- A Jacobian matching term whose targets are estimated from neighbors.
- How teacher forcing combines with the neighborhood loss and with DySLIM, if stage 3
  comes to it.
- The data for step 5 of branch 5: the authors' setting has 26 trajectories in raw
  coordinates with their noise definition, which we can simulate or import.
- The notebooks stay as records of the submission and run at the tag
  `iclr2027-submission`; Joon retires them gradually.

## Done

| When | Branch | What | Record |
|---|---|---|---|
| 2026-11-30 | `conventions` | Unit 1: the empty `lyapunov` package removed, CUDA made an optional extra, two notebooks moved to `notebooks/prototyping/` | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `conventions` | Unit 2: the task runner, the hooks, the check scripts, the test configuration and CI, with the style repairs of the existing code that the hooks required | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `conventions` | Unit 3: `CLAUDE.md`, the `implementer` agent, the Claude hooks and rules, and the `docs/` tree | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `prune-and-fold` | Unit 5: the loss histories of 20 training steps recorded for Vanilla, DySLIM and the efficient Neighborhood method, before any deletion | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
| 2026-11-30 | `prune-and-fold` | Unit 6: the tangent-evolution and pushforward losses, the multiterm trainer, the recurrent models, `ODEModel`, the `jet` path and three functions of `io.py` deleted | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
| 2026-11-30 | `prune-and-fold` | Unit 7: the three packages folded into `neighborwatch` under `src/`, with one `pyproject.toml` and the tests at the root | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
| 2026-12-01 | `contracts` | Unit 0: the plan, the roadmap and the glossary text committed; `notebooks/isochrons/`, `continuous/fitzhugh.py` and `preprocessing.py` deleted | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 1: `AbstractVectorField` for true systems and models, `SolverConfig`, and `jacobian(field, u)` as the one route to a Jacobian | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 2: the three model rungs, `predict` from a context, and `build_neural_ode` | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 3: `TimeSeriesDataset` with a content hash, `DatasetView`, `load_view` and `apply_view`, with separate noise for each split | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 4: the noise estimate from second differences, the radii, the chunked search and the fixed-shape `NeighborTable` | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 5: the cache of the neighbor table, the `Batch` record and one `SegmentLoader`; the old loader and `radius_selection.py` deleted | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 6: `Loss` as named weighted terms over one `Prediction`, with three neighbor propagations and two neighborhood discrepancies | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Unit 7: the DySLIM and Jacobian matching terms; every method file targets `Loss`; `loss_functions.py` and `neighborhood/neighborhood.py` deleted after the transition check | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 0: the glossary row on neighborhood evolution, findings F11, F12 and F17, the bibliography entries of the six systems and the noise estimators | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 1: `continuous/solve.py` with `solve_ode_batch`; `calculate_lyapunov` and `predict_batch` on `jax.lax.map`; `context_length` fixed on the vector-field rung | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 2: `VariationalEquations` in `continuous/variational.py`, solved by `solve_ode` in the losses and the Lyapunov functions, with the pair `(center, displacements)` as its state; `TangentODE` deleted | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 3: `evolve_neighborhood` in `losses/evolution.py`, the defaults of `AbstractTerm`, and `JacobianMatchingTerm(system)` | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 4: `Standardization`, `hash_arrays`, `TimeSeriesDataset.to_hdf5`, and one Lorenz63 helper for the tests | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 5: `TimeSeriesDataset` as the file as loaded, `DatasetView` as the owner of every transform, and a `SegmentLoader` that takes arrays | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 6: the generation script builds `TimeSeriesDataset` objects, with one period for all splits and a fixed batch size | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 7: `radius_bins` as a selection setting, `chunk_size` as a keyword, and a search without its own chunking | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 8: `NeighborTable.save` and `load`, `SelectionSettings.cache_key` with the PRNG key under `annulus`; `neighborhood/cache.py` deleted | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-01 | `contracts` | Round 2, unit 9: the documents of the round, with ADR-0002 to ADR-0005 amended | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: `calculate_lyapunov` and `one_step_jacobian` take a required `SolverConfig` | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: one time axis and read-only arrays in `TimeSeriesDataset`, and `generate_ode_dataset` from states on the attractor, used by the generation script and the tests | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: `DatasetView` without `_read_only` | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: `required_model_class` as the one statement of the model class of an evolution method | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: `estimate_noise_level` at a given order, a `NeighborTable` without noise fields, `SELECTOR_VERSION` 3 | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: the neighbor tests in two files, three tests removed, `misc.py` deleted | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `contracts` | Round 3: the documents of the round, with ADR-0003 to ADR-0005 amended | [`changes/2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) |
| 2026-12-02 | `runner` | Unit 0: the plan and the roadmap text committed; the change document of `contracts` merged; row V1 of the verification document rewritten | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 1: the loggers, `OrbaxCheckpointer` with `best_step` and the `Constant` schedule copied from `deep_isochron`; `orbax-checkpoint` at least 0.12.4 | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 2: `Trainer` and `TrainerState`, a pure jitted step over a state that is one checkpoint | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 3: the rollout counted in steps (`rollout_steps`, `neighbor_rollout_steps`), and every mean over time without the initial step | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 4: `SegmentData`, `draw_batch`, `training_batches` and `validation_batches`; `SegmentLoader`, the batching classes, the old trainer and `train_baselines.py` deleted | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 5: `Evaluator`, with `val/trajectory_loss` computed alike for every method | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 6: `Run`, `Experiment`, `run_keys`, `load_run` and `load_model`; the configuration tree `configs/` and `scripts/train.py`; `scripts/training/` deleted | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-02 | `runner` | Unit 7: the documents of the branch, with ADR-0006 new and ADR-0004 and ADR-0005 amended | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: `best_step` from the metrics that Orbax stores, `RunKeys.from_seed`, and class-level annotations of the loggers and the checkpointer | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: `Trainer.train` ends at `num_steps`; the defaults `NullLogger()` and `NullCheckpointer()`; the dtype check of the batch deleted | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: the trajectory term leaves out the neighbors of invalid centers, `AbstractTerm.num_averaged`, one check of the evolution method's model class per loss, `evolution_required_model_type` | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: `Evaluator` weights each term by `num_averaged`, and `val/loss` is the weighted sum of the aggregated terms | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: `NeighborData` as the one optional field of `SegmentData`, one gather per segment, the batch functions as jitted methods, and the revised jit rule | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: the method file `neighborhood.yaml` deleted | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: the experiment layer split into `run.py`, `experiment.py` and `provenance.py`; `DatasetView.training` and `with_dataset`; the wandb group from the configuration; `started_at` in the run's metadata | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: the documents of the round, with ADR-0004 to ADR-0006 amended and finding F19 | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 2: `ty` as the hook `types` at the locked version 1.0.0, with CI running the newest once more | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 3: row V1 of the verification document moved to after the branch `evaluation` | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 3: row V1 placed in the branch `evaluation` as step 4, after its first implementation and before its exit check | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `runner` | Round 3: the test of the run keys deleted | [`changes/2026-12-02-runner.md`](changes/2026-12-02-runner.md) |
| 2026-12-03 | `evaluation` | Unit 0: the plan and the roadmap text committed; the change document of `runner` merged; findings F20 to F22 | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 1: the cost of a run: `time/train_seconds`, `time/eval_seconds`, `time/first_step_seconds` and `memory/peak_bytes` in the log, and the list `costs` in the metadata | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 2: `LyapunovSettings` in the data file, and `power_spectrum1d` standardizes | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 3: `metrics/` in the clean scope with `valid_prediction_time` per trajectory; `AbstractMetric`, `EvaluationReference`, `Rollouts`, `evaluate_model` and the five metrics without a long run | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 4: `gaussian_mixture_kl_divergence` and its design document | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 5: the long run of the true system and of the model, the four distribution metrics and `LyapunovError`; `hellinger_distance` clamped at zero | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 6: `evaluate_run`, `evaluation.nc` with the time of each metric and rollout, `configs/evaluate.yaml` and `scripts/evaluate.py` | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 7: `collect_runs`, `summarize_seeds` and `scripts/collect.py`; `pandas` declared | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 8: `scripts/analysis_lyapunov.py`, `scripts/analysis_sinkhorn.py`, `scripts/configs_analysis/`, `io.py` and `TimeSeriesDataset.downsample` deleted | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
| 2026-12-03 | `evaluation` | Unit 9: the documents of the branch, with ADR-0007 new and ADR-0003 and ADR-0006 amended | [`changes/2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) |
