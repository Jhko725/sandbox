---
type: decision
status: accepted
updated: 2026-12-03
id: ADR-0007
sources:
  - "../plans/2026-12-03-evaluation.md"
---

# ADR-0007: Evaluation: metrics over shared rollouts, one file per run

## Context

### Motivation

- Evaluation metrics were defined per notebook, and the paper's tables were assembled by hand; no script regenerated them (finding F4).
- The two analysis scripts started the model at noisy test states and compared its states with noisy targets, while the paper's appendix says that every metric uses the clean test set (finding F22).
- The analysis scripts and `io.py` could not read a run of the new trainer ([ADR-0006](0006-trainer-run-experiment.md), *Consequences*).
- `valid_prediction_time` did not follow the paper's definition, and nothing called it (finding F20).
- The scripts compared distributions on the states of the test file at five times, which are too few for a distribution distance (plan, decision 10.12).
- JacobianODE, the baseline of the branch `baselines`, will supply a Jacobian and a prediction and no vector field (plan, decision 10.5).

### Forces

- The method core is Joon's (rule R1). The evaluation reads a model through the three rungs of [ADR-0002](0002-model-contract.md) and changes nothing in `losses/`, `neighborhood/` or `continuous/variational.py`.
- Nothing JAX-related runs at import or at construction (rule R3), and every random draw has a named key (rule R12).
- A stored number must say which code, which data and which settings computed it.
- Six of the ten metrics need a solve of the model, and four of those need the same long solve.

## Decision

A trained run is evaluated by one function, `evaluate_run`, which computes a chosen set of metrics under one contract and returns one dataset. `scripts/evaluate.py` writes it as `evaluation.nc` in the run directory. The code is the subpackage `evaluation/`; `metrics/` keeps the pure functions that the metrics call.

- **The reported metrics.** The six default metrics are the valid prediction time, the Sinkhorn divergence, the KL divergence, the Lyapunov error, the Jacobian error and the vector-field error. The Sinkhorn divergence is reported because the MMD is a training loss of two methods. Four more metrics run when named: the cosine similarity, the flow-map Jacobian error, the MMD and the spectral Hellinger distance.
- **The clean test view, in the training coordinates.** `EvaluationReference` holds the clean standardized states of the test view and the true system wrapped in the view's standardization. Every metric is computed against it, and every forecast starts from a clean test state. A noisy start would measure the model and the initial error together.
- **The contract.** A metric is an `AbstractMetric`. It declares its `name`, the model class that it reads (`required_model_type`) and the shared rollouts that it reads (`needs_forecast`, `needs_long_run`), and its call returns a dataset with a scalar called `name` and detail variables called `<name>_<detail>`.
- **A metric that the model cannot supply is skipped.** `evaluate_model` skips a metric whose `required_model_type` the model is not an instance of, and records the skip in the attribute `skipped`. It does not fail.
- **Shared rollouts.** `evaluate_model` solves each needed rollout once and hands the same `Rollouts` to every metric, as the terms of a `Loss` read one shared `Prediction` ([ADR-0005](0005-loss-of-terms.md)). The forecast is the model's prediction from the first clean state of each test trajectory at the times of the test file. The shared rollouts are assumption C1 of the plan, which Joon has not confirmed yet; the change document carries its marker.
- **The long run.** A horizon longer than the test file is solved from the true system in the training coordinates, with the solver of the settings file. The long run starts at the first clean state of each test trajectory and lasts 100 Lyapunov times of the largest stored exponent. The distribution metrics compare 5000 states of the model's run with 5000 of the true run, drawn at the same trajectories and times from the second half. The three numbers are settings, and Joon fixes them from the first real evaluations.
- **One file per run.** `scripts/evaluate.py RUN_DIR` is a plain command-line script. It evaluates the best step, checks that the digest of the rebuilt training view equals the one in the run's metadata, and writes `<run_dir>/evaluation.nc` with the engine `h5netcdf`. It refuses to write over an existing file unless `--overwrite` is given.
- **What the file records.** Beside the scalars and the details, the file holds the wall time of each metric (`seconds`) and of each rollout (`rollout_seconds`), and as attributes the step, the run directory, the content hash and the view digest of the test data, the git state, the time of the evaluation and the resolved settings.
- **The settings.** `configs/evaluate.yaml` lists every metric with its target and arguments, the default metrics by name, the seed, the solver of the true system and the long run. The key of a metric that draws random numbers is folded from the seed and the metric's name, so a metric computed alone gives the number that it gives in a full evaluation.

## Consequences

- Stored evaluation files depend on this layout. `collect_runs` reads every zero-dimensional variable of a file as a scalar.
- The numbers of the analysis scripts are not comparable with the new ones: those started from noisy states and compared with noisy targets.
- A model of a lower rung gets a file without the metrics of the higher rungs, and the file says which were skipped.
- The cost of an evaluation is set by the long run, the Sinkhorn divergence and the Lyapunov spectrum. The file records the time of each, so the cost is measured at the exit check.
- An evaluation needs the training file, to rebuild the standardization, and the test file. A training file that changed after the run stops the evaluation.
- A metric that raises ends the evaluation of its run, and the script goes on with the next run.

## Alternatives rejected

- **A metric that solves for itself.** The long run would be solved four times.
- **A forecast from a noisy test state.** It can become a metric later (plan, decision 10.2).
- **A longer stored test file.** The horizon would be a setting of the stored file and not of the metric (plan, decision 10.3).
- **Failing on a metric that the model cannot supply.** JacobianODE has no vector field, and its evaluation would then need its own list of metrics.
- **A Hydra script.** The configuration of an evaluation is the run's own, and the settings are one file (plan, decision 10.6).
- **Writing over an existing file.** A silent overwrite would lose which code computed a number.

## History

- 2026-12-03, `evaluation`: accepted. Joon settled decisions 10.1 to 10.6 and 10.12 of the plan in design round 9 of 2026-12-01 and in rounds 13 to 15 of 2026-12-03. The shared rollouts are assumption C1 of the plan, marked in the change document.
