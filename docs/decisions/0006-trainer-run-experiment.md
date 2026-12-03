---
type: decision
status: amended
updated: 2026-12-03
id: ADR-0006
sources:
  - "../plans/2026-12-02-runner.md"
  - "../plans/2026-12-03-evaluation.md"
  - "Jhko725/deep_isochron at f762816, docs/decisions/0009-trainer-losses-schedules-checkpoints.md"
  - "Jhko725/deep_isochron at f762816, docs/decisions/0011-experiment-layer.md"
---

# ADR-0006: Trainer, run and experiment layer

## Context

### Motivation

- The old training step closed over the loader, whose trajectories and eligibility array were NumPy fields. The dataset and the neighbor table were therefore constants inside the compiled program (`training/vanilla.py:66-70` and `data/loaders.py:240-247` at `787ef77`; finding F18).
- Validation ran on one random batch per step, so the checkpoint that a run kept depended on which batch it drew (plan, decision 10.6).
- A run had several seeds: `model.key.seed` for the initialization and `random_seed` for the batches. Five runs that differed in the model seed shared one order of batches (plan, decision 10.9).
- The run directory was built from `savedir`, `savename` and `subsavedir`, and a second run with the same names wrote over the first (plan, decision 10.11).
- Each method was selected on its own validation loss. The efficient Neighborhood method's trajectory term counts neighbors, so its value is not comparable with Vanilla's (plan, decision 10.8).
- `deep_isochron` already had a trainer, a run object and an experiment layer that Joon had reviewed (its ADR-0009 and ADR-0011).

### Forces

- The method core is Joon's (rule R1). The trainer calls `Loss` as it is and changes nothing that a term computes.
- Nothing JAX-related runs at import or at construction (rule R3), and every random draw has a named key (rule R12).
- Hydra fixes the run directory before the data are loaded, so the directory cannot carry a digest of the data.
- The evaluation script of the branch `evaluation` must reopen a run and load its best model without the training data.

## Decision

The trainer, the run object and the experiment layer of `deep_isochron` at `f762816` are copied into `training/` and `experiment/` and adapted. Each copied file names its source in its module docstring.

- **The trainer.** `Trainer(optimizer, loss, schedule)` holds what defines a step. `TrainerState` holds what changes: the step, the model, the optimizer state and the schedule state. The state is one pytree, and a checkpoint is its array leaves. The step is a pure jitted function of the state and a batch. `Trainer.train` takes the batches from an iterable, a logger, a checkpointer and an evaluator. `num_steps` has no default and is the step at which the run ends, so a restored state takes the steps that remain.
- **Loss weights.** The trainer reads the weights of each step from a schedule and passes them to `Loss`. `Constant` is the only schedule. With no schedule given, the trainer uses `Constant` at the loss's `default_weights`.
- **The data are an argument.** `SegmentData` is one record of device arrays: the times, the trajectories and, with a neighbor table, a `NeighborData` of the table's indices and the eligibility array. Its method `draw_batch(key, batch_size)` is pure and jitted with the record as an argument, so one program serves every record of the same shapes. Centers are drawn uniformly with replacement. Batch `i` of a run is drawn with `jax.random.fold_in(loader_key, i)`.
- **Validation.** `validation_batches` returns the segments that start at steps `0, S, 2S, ...` of every validation trajectory, with `S` the rollout length, so each segment starts where the one before ends. The neighbors of each center are drawn once. The same batches are evaluated every `eval_every` steps, 50 by default.
- **Checkpoint selection.** `Evaluator` reports `val/trajectory_loss`, the mean squared error of the predicted centers over all validation segments, computed with a plain `TrajectoryTerm` for every method. A run is selected on it. Each term of the method's loss is logged beside it as `val/<name>`, weighted over batches by the number of items that the term averaged over (`AbstractTerm.num_averaged`, ADR-0005), and `val/loss` is the sum of these values at the default weights. Checkpoints are written at evaluations only, and the checkpointer keeps the latest and the best.
- **One run seed.** `RunKeys.from_seed(seed)` derives five keys from `seed`: the model initialization, the training table, the validation table, the training batches and the neighbor draws of validation. The noise seed of the data stays separate.
- **The run directory.** Hydra owns it: `results/<dataset>/noise=<level>/<method>/<tag>/seed=<k>`. It holds `config.yaml`, `metadata.json` and `checkpoints/`. The metadata record the time at which the run started and the time of each resume, the content hash and the view digest of both data sets, the cache key of the neighbor table, the git commit and the versions of the numerical packages. The list `costs` of the metadata gains one entry per call of `Experiment.train`: the steps that the call ran, its wall time, the time to build the neighbor tables, and the peak device memory after the tables and at the end, which is `None` on a device without memory statistics.
- **Collisions and resume.** `Run.from_config` raises `FileExistsError` for a directory that already holds a configuration file or checkpoints. A variant of a run gets another `tag`. `resume=true` continues from the latest checkpoint and records the configuration changes in the metadata.
- **One place builds a run.** `Experiment.from_config(cfg, run_dir, resume=...)` turns the configuration into the views, the keys, the model, the tables, the data records, the loss, the trainer, the state, the batches and the evaluator, in that order. `build_logger` is the only other function under `src/` that reads a Hydra object, and `Experiment.train` calls it. The wandb group is the configuration key `training.wandb.group`, by default the data set, the method and the tag. The layer has the modules `run`, `experiment`, `provenance`, `instantiate`, `logging` and `seeds`. A method is a YAML file under `configs/method/`.
- **Reopening a run.** `load_run(run_dir, step)` and `load_model(run_dir, step)` rebuild the state from the stored configuration and read no data file. `step` is `None` for the latest checkpoint, an integer, or `"best"`. `OrbaxCheckpointer.best_step()` returns the best step, read from the metrics that Orbax stores with every kept step.

The port differs from `deep_isochron` in four ways.

- **Weights by name.** The schedule returns a mapping of weights by term name, because `Loss` takes one. The trainer raises when the names of the schedule differ from the names of the loss's terms.
- **No key in the state.** `TrainerState` has no `training_key`. No step draws a random number, and a resumed run continues its batches from `state.step`.
- **No epochs.** A run counts optimizer steps, and `EpochLogger` is not copied.
- **No warm start.** A run cannot start from the checkpoint of another run. `resume` is a boolean.

## Consequences

- Stored runs depend on this layout: the evaluation script of the branch `evaluation` reads `config.yaml`, `metadata.json` and `checkpoints/`.
- Which checkpoint a run keeps changes for every method, because validation uses fixed segments and one metric. Runs of the old trainer are not comparable in their selection.
- A run with another seed has another model initialization, another order of batches and, under the strategy `annulus`, another neighbor table.
- The best step is read from the checkpoint directory, so nothing else records it. `best_step()` raises when the checkpointer has no metric.
- `orbax-checkpoint` is at least 0.12.4, where `Checkpointer` with preservation policies exists under `orbax.checkpoint.v1`.
- The old trainer, the batching classes, `SegmentLoader` and `scripts/training/` are deleted. `scripts/analysis_lyapunov.py`, `scripts/analysis_sinkhorn.py` and `io.py` could not read a run of the new trainer; the branch `evaluation` deleted them, and `scripts/evaluate.py` replaces them ([ADR-0007](0007-evaluation.md)).
- The peak memory of the cost record is of the whole process since it started, so it cannot isolate one training step. The loop waits for the device once after the first step and once before each evaluation, so that the logged times are those of finished work.
- The trainer now has three copies: `deep_isochron`, `CONTEXT_FLUX_NO` and this repository. The roadmap lists a common package as an open topic.
- `Evaluator` predicts the centers twice per batch, once for the method's loss and once for `val/trajectory_loss`, because `Loss` does not hand out its prediction.

## Alternatives rejected

- **A shared package for the trainer.** Extracting one would have stalled the branch (plan, decision 10.3).
- **A loader object that the step closes over.** The compiled program then holds the dataset, and a second dataset compiles a second program.
- **One random validation batch per step.** The selected checkpoint then depends on the batch.
- **Selection on each method's own loss.** The numbers are not comparable across methods.
- **A digest of the data or of the configuration in the run path.** Hydra fixes the directory before the data are loaded, and a digest of the configuration gives names that nobody can read. This revises design round 7 (plan, decision 10.10).
- **Overwriting a run that exists.** A collision is an error.
- **A date in the run directory.** Every launch would get a new directory, so a collision would never be refused and a resume would have to name the date. The start time is in the metadata.
- **`num_steps` as a number of further steps.** *Superseded* on 2026-12-03: the experiment layer subtracted the state's step so that the configuration's `num_steps` was the end of the run, and one name had two meanings.
- **The wandb group from the sweep directory.** *Superseded* on 2026-12-03: the sweep directory is `results` for every multirun.
- **A record of the best step in the run directory.** It would repeat what the checkpoint directory already says (plan, decision 10.13).

## History

- 2026-12-02, `runner`: accepted. Joon settled the port and its adaptations in design rounds 7, 8 and 10 to 12 (plan, decisions 10.1 to 10.13).
- 2026-12-03, `runner`, round 2: amended after Joon's review of round 1. `num_steps` is the final step; the experiment layer has six modules, which lifts assumption C1 of the plan; the wandb group comes from the configuration and the metadata record the start time; the best step is read from the stored metrics; `SegmentData` holds a `NeighborData` and its draws are methods; the evaluator weights each term by `num_averaged` ([`changes/2026-12-02-runner.md`](../changes/2026-12-02-runner.md), *Design*, Round 2).
- 2026-12-03, `evaluation`: amended. A run records its cost: `Trainer.train` logs the training time, the evaluation time and the peak device memory at each evaluation, and `Experiment.train` appends one entry per call to the list `costs` of the metadata (plan of `evaluation`, decision 10.15). The analysis scripts and `io.py` are deleted, and [ADR-0007](0007-evaluation.md) records the evaluation that replaces them.
