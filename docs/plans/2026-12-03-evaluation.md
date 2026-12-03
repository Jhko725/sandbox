---
type: plan
status: executed
updated: 2026-12-03
sources:
  - "Project document claude/evaluation-handoff-2026-12-03.md"
  - "2026-12-02-runner.md"
  - "../changes/2026-12-02-runner.md, Open issues"
  - "../decisions/0006-trainer-run-experiment.md"
---

# Handoff: `evaluation`

## 1. Header

**Goal.** Give `neighborwatch` one evaluation of a trained run: ten metrics under one contract, computed against the clean test set in the training coordinates, stored as one netCDF file in the run directory, and collected into one table over runs and seeds; and record what a run costs in time and memory.

Implement with `orchestrate-implementation`, in a Claude Code session started inside the repository.

- **Date:** 2026-12-03.
- **Design settled by:** Joon, in design round 9 of the planning chat of 2026-12-01 and in rounds 13 to 15 of 2026-12-03, in the Project "Local neighborhood-based method for training neural ordinary differential equations on chaotic time series data". Section 10 lists the decisions.
- **Repository:** `Jhko725/sandbox`.
- **Branch:** `evaluation`, created from `master` at `4ac94f5`.
- **Line numbers** refer to `4ac94f5`. Confirm each by grep before editing. A path without a directory prefix is under `src/neighborwatch/`.
- **Scope.** This plan is the first implementation of the branch: steps 1 to 3 of its section of the roadmap, and the cost record. Steps 4 and 5, row V1 and the exit check, are Joon's runs and follow his review.
- A reason that this document does not give is a gap in this document. Do not fill it silently; record it as section 9 says.

## 2. Out of scope and assumptions

### Out of scope

- Regenerating the stored data, row V1 and the exit check. They are Joon's (steps 4 and 5 of the roadmap).
- The pointwise Jacobian metrics of stage 1. Each will be one more metric under the contract of unit 3.
- The benchmark of the cost of one training step per method, with FLOPs. It is a row of stage 3 (decision 10.16).
- `losses/`, `neighborhood/` and `continuous/variational.py`, the method core (R1). No unit edits them.
- `empirical_one_step_jacobian`, `lyapunov_naive`, `lyapunov_nonlinear`, `sinkhorn_divergence`, `relative_error_norm` and `plotting/`. They stay as they are (decision 10.11).
- A forecast from a noisy initial state. It can become a metric later (decision 10.2).
- The notebooks.

### Assumptions

Joon decided every item of section 10. The items below are the writer's, and each is marked `[unconfirmed]` where the documents of the branch state it.

- **C1. Metrics read shared rollouts.** Six of the ten metrics need a solve of the model, and four of those need the same long solve. A metric therefore declares what it needs (`needs_forecast`, `needs_long_run`), and `evaluate_model` solves each needed rollout once and hands it to every metric. This is the design of `Loss`, whose terms read one shared `Prediction` (ADR-0005). The alternative, a metric that solves for itself, would solve the long run four times.
- **C2. The long run is 100 Lyapunov times,** not the 100 periods of round 14: the submission compared the distributions at 100 Lyapunov times, and the stored spectrum gives the largest exponent. The distribution metrics draw their 5000 states from the second half of the run, so that the accurate first stretch of a forecast does not flatter the model.
- **C3. Each distribution metric also records its baseline,** the value between two disjoint samples of the true long run, as the submission's Figure 8 did. It is the best value a model can reach.
- **C4. The valid prediction time follows the paper's definition** (unit 3, item 3.5), which the function in the repository does not (finding F20 of unit 0).
- **C5. `power_spectrum1d` is corrected** (item 2.5). Line `metrics/statistical.py:36` reads `x - jnp.mean(x) / jnp.std(x)`, which subtracts the ratio of the mean to the standard deviation and does not standardize. The period that the data files store is estimated through this function, so the correction comes before Joon regenerates the data.
- **C6. Module layout.** The contract, the metrics and the run-level functions are a new subpackage `evaluation/`; `metrics/` stays the pure functions. `evaluation` and `metrics` join the clean scope; `analysis` does not.
- **C7. The settings of an evaluation are one YAML file,** `configs/evaluate.yaml`, read by a plain command-line script (decision 10.6). The file lists every metric with its target, and the six default metrics by name.
- **C8. Names.** The ten metric names of section 6.3, the file name `evaluation.nc`, the logged names `time/train_seconds`, `time/eval_seconds`, `time/first_step_seconds` and `memory/peak_bytes`, and the metadata key `costs`.
- **C9. The scalar of the cosine similarity** is its mean over the forecast times. The repository's function returns one value per time and nothing reported it.
- **C10. The flow-map Jacobian error is computed at 1000 clean test states,** drawn with the evaluation key, since each state costs one differentiated solve.
- **C11. The session implements the whole plan and returns to Joon once,** after the documents unit, as for `runner` (section 9).
- **C12. The plan's file name** is `docs/plans/2026-12-03-evaluation.md`, and the change document is `docs/changes/2026-12-03-evaluation.md`.

## 3. What the implementing session does

| # | Unit | Who |
|---|---|---|
| 0 | Create the branch, commit this handoff, mark `runner` merged, apply the roadmap text of section 11, add three findings | Orchestrator, inline |
| 1 | The cost of a run: times and peak memory in the log and in the metadata | Subagent, `opus` |
| 2 | The data file records how its Lyapunov spectrum was computed; `power_spectrum1d` corrected | Subagent, `sonnet` |
| 3 | The metric contract, the reference, the rollouts, and the five metrics that need no long run | Subagent, `opus` |
| 4 | The KL divergence, from a design document to code | Subagent, `opus` |
| 5 | The four distribution metrics and the Lyapunov error | Subagent, `opus` |
| 6 | `evaluate_run`, the file `evaluation.nc`, `configs/evaluate.yaml` and `scripts/evaluate.py` | Subagent, `opus` |
| 7 | `collect_runs` and `scripts/collect.py` | Subagent, `sonnet` |
| 8 | Delete the analysis scripts, `io.py` and `downsample` | Subagent, `sonnet` |
| 9 | The documents, the full tier, then return to Joon | Orchestrator, inline |

Units 2, 7 and 8 are `sonnet`: their edits are enumerated. The others carry a contract or a derivation.

## 4. Before anything

- **Access.** The clone needs push access to `Jhko725/sandbox`. Fetch `master` and confirm that its tip is `4ac94f5`. If it has moved, read the new commits, re-pin the line numbers of the unit in hand by grep, and say so in the change document. A shallow clone hides the review commits from `check_changes.py`: run `git fetch --depth=120 origin master` before the first check.
- **Setup.** `uv run just setup`, which syncs the environment and installs the git hooks. In a cloud session set `JAX_PLATFORMS=cpu`; it has 2 cores and 7 GB. `uv run just check` reads tracked files only: `git add` a new file first.
- **Save this document** from the Project to `docs/plans/2026-12-03-evaluation.md` verbatim. Unit 0 commits it. Nobody edits its body afterward.
- **Agent.** `.claude/agents/implementer.md` exists. A session that attached the repository after it started runs each unit as `general-purpose` on the unit's model with that file as its first read.
- **Skills.** `orchestrate-implementation`, `code-conventions`, `clear-prose` and `numerical-method` (unit 4) are Joon's account skills. A session that does not list them says so to Joon before unit 1.
- **Baseline.** The change document of `runner` records the fast tier at `159 passed` (`dev` profile) and the slow tier at `9 passed`, with nothing red and no pinned `xfail`. The planning session did not rerun them at `4ac94f5`; the orchestrator runs `uv run just test` and `uv run just test-slow` before unit 1 and records the counts.
- **A known trap.** `tests/test_check_changes.py` fails when `GIT_AUTHOR_NAME` is exported as Claude's. Run the tests without that export.
- **Data.** No data file is in git, and the stored files do not load until Joon regenerates them. Every test builds its data in memory with `lorenz63_dataset` of `tests/helpers.py:112`, and writes files with `TimeSeriesDataset.to_hdf5` where a test needs them on disk.
- **Lessons of the earlier branches that every brief carries.**
  - A rename or a signature change forces edits in files that the unit's list does not name. Such an edit is allowed when the file only then imports and computes the same thing; the implementer lists each line under *Deviations*.
  - ty reads an equinox constructor as returning `Module`; answer with `typing.cast` and a one-line comment, never with a `ty: ignore`.
  - Under the jaxtyping import hook, annotate with class names and not with `Self`.
  - `check-docs` fails when `docs/architecture.md` does not name a new package directory. Unit 3 adds `evaluation/`, so it adds the line in the same commit.
  - "Jit where the host calls in" (`.claude/rules/python.md`): a function that the host calls with arrays carries `eqx.filter_jit` itself.
  - A grep given as evidence can match an unrelated name. Read the matches.

## 5. Rule text

No new rule. Three rules bear on this branch and are quoted in the briefs of units 3 to 6:

- **R3.** Nothing JAX-related runs at import or at construction.
- **R12.** A random draw has a named key. No function has a default PRNG key, and no key is built at import.
- **Containers** (`docs/coding-standards.md`). A value that a JAX transform sees is an `eqx.Module`. A value that stays out of tracing is a frozen dataclass of NumPy and Python values.

## 6. Units

Each unit ends with `uv run just check` passing and with its own test file passing at the `dev` profile. "Passes" means a tail with `passed` and without `failed` or `error`; the implementer records the count. Each unit keeps the fast tier passing and adds its rows to Round 1 of the change document.

### 6.0 Unit 0: open the branch (orchestrator, inline)

| Item | What | Evidence |
|---|---|---|
| 0.1 | Commit this handoff as `docs/plans/2026-12-03-evaluation.md` and list it in `docs/index.md`. | `uv run just check` passes |
| 0.2 | `docs/changes/2026-12-02-runner.md`: status `landed` becomes `merged`. `docs/index.md` follows. Its two `[unconfirmed]` strings are in code font, which `check_docs.py:510-518` does not count. | `uv run just check` passes |
| 0.3 | `docs/roadmap.md` is edited as section 11 says, with the text written there. | `uv run just check` passes |
| 0.4 | `docs/findings.md`, three new rows, each `[unconfirmed]`: **F20**, `valid_prediction_time` (`metrics/pointwise.py:57-64`) thresholds the error averaged over trajectories at 0.2 and returns the first time when no time crosses it, while the paper defines a time per trajectory at 0.3, averaged, in Lyapunov times; nothing in `src`, `scripts` or `tests` calls it, and the notebook `notebooks/evaluation/valid_prediction_time.ipynb` holds a copy. **F21**, `power_spectrum1d` (`metrics/statistical.py:36`) subtracts `mean / std` and does not standardize; the stored period of every data file is estimated through it. **F22**, the analysis scripts started the model at noisy test states and compared its states with noisy targets (`scripts/analysis_sinkhorn.py:46-47`, `scripts/analysis_lyapunov.py:39`), while the paper's appendix says every metric uses the clean test set. | the three rows read so |
| 0.5 | Open `docs/changes/2026-12-03-evaluation.md` from the template, status `in-progress`, with ``### Round 1: from `4ac94f5` ``. | `uv run just check` passes |

### 6.1 Unit 1: the cost of a run

**Goal.** Every run records its training time, its evaluation time and its peak device memory, in the log at each evaluation and in the metadata at the end.

**Why.** A run records only `started_at` (`experiment/run.py:118`). Reviewers of both submissions asked for cost. The loop already blocks on the device at each evaluation, where it converts the validation metrics to floats (`training/trainer.py:331`), so a clock read there costs nothing.

**May change:** a new `training/cost.py`; `training/trainer.py`; `experiment/experiment.py`, `experiment/run.py`; `tests/test_training.py`, `tests/test_experiment.py`. **Must not change:** `losses/`, `training/checkpoint.py`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 1.1 | `training/cost.py`: `peak_memory_bytes() -> int | None`, which returns `jax.local_devices()[0].memory_stats()["peak_bytes_in_use"]`, or `None` when the device reports no statistics, as the CPU does (finding F3). | the test file passes |
| 1.2 | `Trainer.train` (`training/trainer.py:203-303`): at each evaluation it logs, through `logger.log`, `time/train_seconds` (the time spent in training steps since this call started), `time/eval_seconds` (the time spent in evaluations and checkpoints) and, when not `None`, `memory/peak_bytes`. After the first step of the call it blocks once on that step's metrics and logs `time/first_step_seconds`, which holds the compilation. The three time values use `time.perf_counter`. They are not passed to the checkpointer, so the stored metrics of a checkpoint are unchanged. | the test file passes |
| 1.3 | `Experiment.from_config` (`experiment/experiment.py:69-157`) times the two table builds (`:127-136`) and reads the peak memory after them. `Experiment.train` (`:159-197`) times the whole call and reads the peak memory at its end. | the test file passes |
| 1.4 | `Run` gains `record_cost(cost: Mapping[str, Any]) -> None`, which appends one entry to the list `costs` of the metadata and rewrites `metadata.json`. `Experiment.train` records one entry per call: `at` (the time, as `_now` gives it), `from_step`, `to_step`, `train_call_seconds`, `table_seconds` (or `None` without a table), `peak_bytes_after_tables` and `peak_bytes_at_end` (each `None` on the CPU). A resumed run appends a second entry. | the test file passes |

**Tests.**
- `tests/test_training.py`: a `ListLogger` receives `time/first_step_seconds` at step 1, and `time/train_seconds` and `time/eval_seconds` at every evaluation, each nonnegative and `time/train_seconds` nondecreasing. `peak_memory_bytes()` returns `None` or a positive integer.
- `tests/test_experiment.py` (slow): after a run of 4 steps, `metadata.json` has one entry in `costs` with the seven keys; after a resume, two entries. For the method with a table, `table_seconds` is a positive float.

**Decisions it depends on:** 10.15. **Run:** `uv run just test dev tests/test_training.py tests/test_experiment.py`, then `uv run pytest tests/test_experiment.py -m slow --hypothesis-profile=dev`.

### 6.2 Unit 2: the data file records its Lyapunov settings

**Goal.** A data file says with which span, step and tolerances its Lyapunov spectrum was computed, so that the model's spectrum is computed alike.

**May change:** `data/dataset.py`, `scripts/data_generation/generate_ode_data.py`, `metrics/statistical.py` (item 2.5 only), `tests/`, `docs/datasets/lorenz63.md`. **Must not change:** the configuration files under `scripts/data_generation/configs/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 2.1 | `data/dataset.py`: a frozen dataclass `LyapunovSettings` with the fields `t_max`, `dt`, `rtol` and `atol`, all floats. `TimeSeriesDataset` (`:18`) gains the field `lyapunov_settings: LyapunovSettings | None`, `None` beside a `None` spectrum. | the test file passes |
| 2.2 | `to_hdf5` (`:88-117`) writes the four values as the attributes `lyapunov_t_max`, `lyapunov_dt`, `lyapunov_rtol` and `lyapunov_atol`, and raises when the settings are `None`. `from_hdf5` (`:120`) reads them and raises `ValueError` naming the missing attribute for a file without them. The content hash is `hash_arrays(t, u)` (`:60`) and does not change. | the test file passes |
| 2.3 | `generate_datasets` (`scripts/data_generation/generate_ode_data.py:20`) sets the settings from its arguments `lyapunov_t_max`, `lyapunov_dt` and the tolerances of its `solver_config`, where it sets the period and the spectrum (`:112-114`). | `uv run pytest tests/test_data_generation.py -m slow --hypothesis-profile=dev` passes |
| 2.4 | `generate_ode_dataset` (`data/dataset.py:159`) and `lorenz63_dataset` (`tests/helpers.py:112`) follow the new field. | the fast tier passes |
| 2.5 | `power_spectrum1d` (`metrics/statistical.py:32-41`): with `standardize`, the signal is `(x - mean(x)) / std(x)` (assumption C5). | the test file passes |
| 2.6 | `docs/datasets/lorenz63.md`: the file layout names the four attributes. | `uv run just check` passes |

**Tests.**
- `tests/test_dataset_identity.py`: a dataset survives `to_hdf5` and `from_hdf5` with the same settings; a file without one of the four attributes raises.
- `tests/test_data_generation.py` (slow): each split's settings equal the arguments.
- `tests/test_metrics_statistical.py`: for a sine of a known frequency plus a constant offset, `power_spectrum1d(x, standardize=True, smoothing=None)` is zero at the zero frequency to 1e-12 and has its maximum at the sine's frequency bin. The test fails on the code of `4ac94f5`; the implementer watches it fail first.

**Decisions it depends on:** 10.4. **Run:** `uv run just test dev tests/test_dataset_identity.py tests/test_metrics_statistical.py`.

### 6.3 Unit 3: the metric contract and the five metrics without a long run

**Goal.** A metric is one class with a declared need, and five metrics exist under it.

**May change:** a new `evaluation/` (`__init__.py`, `metric.py`, `reference.py`, `rollouts.py`, `pointwise.py`); `metrics/pointwise.py`; `pyproject.toml` (the clean scope); `docs/architecture.md` (the line for `evaluation/` only); `tests/`. **Must not change:** `models/`, `analysis/jacobian.py`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 3.1 | `evaluation/reference.py`, `EvaluationReference`, a frozen dataclass with `eq=False`: `t` and `clean` (the times and the clean standardized states of the test view, NumPy, `[trajectories, time, dim]`), `system` (the true system in the training coordinates, a `TransformedODE` of `transforms/transformed.py:10`), `solver` (the `SolverConfig` of every solve of `system`), `lyapunovs` and `lyapunov_settings` (of the test file), and `long_run`, `None` until unit 5. `EvaluationReference.build(test_view, system, solver)` takes a `DatasetView` and the system in its own coordinates, and wraps the system with the view's standardization. | the test file passes |
| 3.2 | `evaluation/rollouts.py`, `Rollouts`, a frozen dataclass: `forecast`, the model's prediction from the first clean state of each test trajectory at the times `t[1:]`, `[trajectories, time - 1, dim]`, or `None`; `long_run`, `None` until unit 5. `forecast(model, reference, *, batch_size) -> array` solves it with `model.predict(t[:1], clean[i, :1], t[1:])` under `jax.lax.map`, jitted where the host calls it. | the test file passes |
| 3.3 | `evaluation/metric.py`, `AbstractMetric`, an `abc.ABC`: the class attributes `name: str`, `required_model_type: type` (default `AbstractDynamicsModel`), `needs_forecast: bool` and `needs_long_run: bool` (default `False`); and `__call__(self, model, reference, rollouts) -> xarray.Dataset`. The returned dataset has a scalar variable called `name`, and may have detail variables called `<name>_<detail>`. `required_model_type` is the name that the loss terms use (`losses/terms.py`). | the test file passes |
| 3.4 | `evaluate_model(model, reference, metrics, *, batch_size) -> xarray.Dataset` in `evaluation/metric.py`: it skips a metric whose `required_model_type` the model is not an instance of; solves the forecast once when a remaining metric needs it; calls each metric; times each call with `time.perf_counter`; and merges the results. The dataset gets the variable `seconds` over the dimension `metric`, and the attribute `skipped`, a JSON list of `{"metric": name, "reason": text}`. It raises `ValueError` for two metrics of one name. | the test file passes |
| 3.5 | `metrics/pointwise.py`: `valid_prediction_time(t, x_true, x_pred, threshold) -> (times, crossed)` per trajectory (assumption C4, finding F20). The error of a trajectory at a time is the Euclidean norm of the difference over the square root of the dimension. Its valid prediction time is the last time before the error first exceeds `threshold`, measured from the first time of `t`; a trajectory that never exceeds it gets the last time, and `crossed` is false for it. `threshold` has no default. `root_mean_square_error` (`:44-54`) gets a docstring that says what it computes. | the test file passes |
| 3.6 | `evaluation/pointwise.py`, five metrics. **`ValidPredictionTime(threshold=0.3)`**, `name` `valid_prediction_time`, needs the forecast: the scalar is the mean over trajectories of the time of item 3.5 times the largest stored exponent, `max(reference.lyapunovs)`; details `_per_trajectory`, `_crossed` and `_error` (the error of item 3.5 averaged over trajectories, per time). **`CosineSimilarity`**, `cosine_similarity`, needs the forecast: `metrics.cosine_similarity` (`metrics/pointwise.py:5`) per time as the detail `_per_time`, and its mean over time as the scalar (C9). **`JacobianError`**, `jacobian_error`, requires `AbstractJacobianModel`: at every clean test state, the Frobenius norm of the difference between `model.jacobian(u)` and the Jacobian of `reference.system` (by `analysis.jacobian.jacobian`, `analysis/jacobian.py:16`), over the Frobenius norm of the latter; the scalar is the mean of the base-10 logarithm, and the detail `_relative` holds the ratio per state. **`VectorFieldError`**, `vector_field_error`, requires `AbstractVectorFieldModel`: the same with the Euclidean norm of the two vector fields. **`FlowMapJacobianError(num_points=1000)`**, `flow_map_jacobian_error`, requires `AbstractVectorFieldModel`: at `num_points` clean test states drawn without replacement with a key given at the call (C10), the Frobenius relative error between `one_step_jacobian` (`analysis/jacobian.py:25`) of the model, with the model's own solver, and of `reference.system`, with `reference.solver`, over one sampling interval; scalar and detail as for the Jacobian error. | the test file passes |
| 3.7 | A metric that draws random numbers takes its key as a field set at construction by the caller, never a default (R12). `FlowMapJacobianError` has the field `key`. | `grep -n "PRNGKey(0)\|random.key(0)" src/neighborwatch/evaluation` prints nothing |
| 3.8 | `src/neighborwatch/evaluation` and `src/neighborwatch/metrics` join the clean scope: the `clean` list under `[tool.neighborwatch]` of `pyproject.toml` (`:56-68`) and its copy in ruff's per-file ignores (C6). The functions of `metrics/` that this plan keeps get the docstrings and annotations that the checks ask for, and compute what they computed. | `uv run just check` passes |
| 3.9 | `docs/architecture.md` names `evaluation/`. | `uv run just check` passes |

**Tests** (`tests/test_evaluation_metrics.py`). `tests/helpers.py` gains `FieldModel`, an `AbstractVectorFieldModel` that wraps a given vector field and solver, so that a true system can be passed as a model.

- **The true system as the model.** On a Lorenz63 reference of 4 trajectories and 200 points with the standardization of its own states: the relative Jacobian error and the relative vector-field error are below 1e-10 at every state; the flow-map Jacobian error is below 1e-6; every trajectory's valid prediction time is the last time and `crossed` is false everywhere; the cosine similarity is 1 to 1e-10.
- **A linear field against a linear field.** For the fields `A` and `B` of `LinearField` (`tests/helpers.py:92`) with an identity standardization, the relative Jacobian error at every state is `norm(A - B) / norm(B)` in the Frobenius norm, written out in the test, and the flow-map error is the same expression of `expm(A * dt)` and `expm(B * dt)` with SciPy's `expm`, to 1e-8.
- **The standardized Jacobian.** For Lorenz63 with a standardization of scale `s`, the Jacobian of `reference.system` at `u` equals `diag(1/s) @ J(v) @ diag(s)` with `J` of `tests/oracles.py:20` at the unstandardized state `v`, to 1e-10. This pins the convention "in the training coordinates".
- **The valid prediction time on hand-built arrays.** Two trajectories of dimension 2 whose error is written out per time: one crosses 0.3 between two known times, one never crosses.
- **The contract.** `evaluate_model` with a model that is only an `AbstractDynamicsModel` skips the three metrics that need more and names them in `skipped`; it solves the forecast once for two metrics that need it, counted by a model whose `predict` counts its traces; two metrics of one name raise.

**Decisions it depends on:** 10.1, 10.2, 10.5, 10.11. **Run:** `uv run just test dev tests/test_evaluation_metrics.py`.

### 6.4 Unit 4: the KL divergence

**Goal.** A JAX function estimates the KL divergence between two samples of states as dysts does, with an explicit key, and a design document carries its derivation.

**Route.** The `numerical-method` skill: the design document first, then the oracle, then the code.

**Source,** read by the planning session on 2026-12-03 at `https://raw.githubusercontent.com/GilpinLab/dysts/master/dysts/metrics.py`: `estimate_kl_divergence(true_orbit, generated_orbit, n_samples=1000, sigma_scale=1.0, eps=1e-10)`. It builds one Gaussian mixture per orbit, with one component of uniform weight at each point; a scalar `sigma_scale` is the **variance**, since the class `GaussianMixture` multiplies the identity by it and passes the result as `cov=`. It draws `n_samples` points from the mixture of the true orbit, evaluates both mixture densities there, floors the density of the generated orbit at `eps`, and returns the mean of the logarithm of the ratio. Its docstring cites Hess et al., *Generalized teacher forcing for learning chaotic dynamics*, ICML 2023. Its sampling has no seed. The implementer pins the commit of dysts that it reads and names it in the design document and in the function's docstring (R5).

**May change:** a new `docs/design/kl-divergence.md`; `docs/index.md`; `docs/references.bib` and the generated `docs/references.md`; `metrics/measure_distances.py`; `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 4.1 | `docs/design/kl-divergence.md`, of the kind `method`, status `tentative`: the estimator, the choice of the variance, the floor, the closed form of item 4.3, the cost in the two sample sizes, and the differences from dysts (a key; densities in the log domain with `logsumexp`). Hess et al. and dysts enter `docs/references.bib`, and `uv run just references` regenerates `docs/references.md`. | `uv run just check` passes |
| 4.2 | `gaussian_mixture_kl_divergence(p, q, key, *, num_samples, variance, floor)` in `metrics/measure_distances.py`: `p` and `q` are `[points, dim]`; no argument has a default. | the test file passes |

**Tests** (`tests/test_metrics_distances.py`).
- **4.3, closed form.** For `p` and `q` of one point each, `a` and `b`, the divergence is `sum((a - b)**2) / (2 * variance)`. The estimate with 20,000 samples agrees within four standard errors, where the standard error is computed from the samples' log ratios in the test.
- The divergence of a sample with itself is 0 to 1e-12.
- Two calls with one key agree exactly, and two keys differ.
- For two samples far apart, the floor gives a finite value.

**Decisions it depends on:** 10.10. **Run:** `uv run just test dev tests/test_metrics_distances.py`.

### 6.5 Unit 5: the distribution metrics and the Lyapunov error

**Goal.** The four distribution metrics read one long run of the model and of the true system, and the model's Lyapunov spectrum is compared with the stored one.

**May change:** `evaluation/reference.py`, `evaluation/rollouts.py`, a new `evaluation/distribution.py` and `evaluation/lyapunov.py`; `evaluation/metric.py` (the long run in `evaluate_model`); `tests/`. **Must not change:** `analysis/lyapunov.py`, `metrics/measure_distances.py` beyond docstrings.

| Item | Symbol and file | Evidence |
|---|---|---|
| 5.1 | `LongRunSettings`, a frozen dataclass: `lyapunov_times` (100), `num_samples` (5000), `discard_fraction` (0.5), and `seed`. No default in the class; the values in brackets are those of `configs/evaluate.yaml` (unit 6, assumption C2). | the test file passes |
| 5.2 | `LongRun`, a frozen dataclass of NumPy arrays: `t`, `states` `[trajectories, time, dim]`, and `samples` `[num_samples, dim]`. `long_run(field_or_model, reference, settings, key)` solves from the first clean state of each test trajectory at the sampling interval of the test file, for `ceil(lyapunov_times / (max(lyapunovs) * dt))` steps, and draws `num_samples` states without replacement from the part after `discard_fraction` of the time, pooled over trajectories. The true system is solved with `solve_ode_batch` (`continuous/solve.py:121`) and `reference.solver`; a model with `predict`. | the test file passes |
| 5.3 | `EvaluationReference.long_run` holds the true `LongRun` and `baseline_samples`, a second sample of the true run that shares no state with the first. `Rollouts.long_run` holds the model's. `evaluate_model` builds the model's long run once when a remaining metric needs it, and raises `ValueError` when the reference has none. The keys of the three draws are `jax.random.fold_in(jax.random.key(settings.seed), i)` with `i` a named module constant. | the test file passes |
| 5.4 | `evaluation/distribution.py`, four metrics that need the long run and any model. **`SinkhornDivergence`**, `sinkhorn`: `metrics.sinkhorn` (`metrics/measure_distances.py:81`) between the true and the model samples. **`MaximumMeanDiscrepancy(bandwidth)`**, `mmd`: `maximum_mean_discrepancy` (`:8`). **`KLDivergence(num_samples=1000, variance=1.0, floor=1e-10)`**, `kl_divergence`: the function of unit 4, with the true samples as `p`, and a key field. **`SpectralHellinger(smoothing=20)`**, `spectral_hellinger`: `mean_spectral_hellinger_distance` (`metrics/statistical.py:50`) between the true and the model states of each trajectory after the discarded part, averaged over trajectories. Each of the first three has the detail `_baseline`, its value between the true samples and `baseline_samples` (C3). | the test file passes |
| 5.5 | `evaluation/lyapunov.py`, **`LyapunovError(batch_size)`**, `lyapunov_error`, requires `AbstractVectorFieldModel`: the model's spectrum by `calculate_lyapunov` (`analysis/lyapunov.py:125`) from the first clean state of each test trajectory, at the times `arange(0, t_max, dt)` and the tolerances of `reference.lyapunov_settings`; the scalar is the mean absolute difference from `reference.lyapunovs`, both sorted in decreasing order; details `_model` and `_reference`. It raises when the reference has no settings. | the test file passes |

**Tests** (`tests/test_evaluation_metrics.py`; the ones that solve a long run are `slow`).
- `long_run` returns `num_samples` distinct states, all from times after the discarded part, checked against the pooled array with NumPy; one seed gives the same samples twice; `baseline_samples` shares no row with `samples`.
- With the true system as the model and the same seed, the model's samples equal the true samples, so the Sinkhorn divergence, the MMD and the KL divergence are 0 to 1e-8, and the spectral Hellinger distance is 0 to 1e-8.
- `evaluate_model` solves the long run once for four metrics, counted as in unit 3.
- For a linear field with a symmetric matrix, the model's spectrum is the eigenvalues of the matrix, as `tests/test_lyapunov.py:32` checks for `lyapunov_gr`; the Lyapunov error of that field against a reference that stores those eigenvalues is below the tolerance of that test.
- With the true Lorenz63 system as the model and settings of `t_max=20`, `dt=0.2`, the Lyapunov error against a spectrum computed by the same call is 0 to 1e-10. This checks that the metric passes the stored settings, not the accuracy of the spectrum.

**Decisions it depends on:** 10.1, 10.3, 10.10, 10.11, 10.12. **Run:** `uv run just test dev tests/test_evaluation_metrics.py`, then `uv run pytest tests/test_evaluation_metrics.py -m slow --hypothesis-profile=dev`.

### 6.6 Unit 6: evaluating a run

**Goal.** One function evaluates a run directory and writes one file, and one script calls it.

**May change:** a new `evaluation/evaluate.py`; `configs/evaluate.yaml` (new); `scripts/evaluate.py` (new); `tests/`. **Must not change:** `experiment/experiment.py`, `experiment/run.py`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 6.1 | `configs/evaluate.yaml`: `step: best`; `seed: 0`; `batch_size`; `reference_solver` (`rtol: 1e-8`, `atol: 1e-10`, as the generation configurations have); `long_run` (the three values of item 5.1); `metrics`, a mapping from each of the ten names to its target and arguments; and `default`, the list `valid_prediction_time`, `sinkhorn`, `kl_divergence`, `lyapunov_error`, `jacobian_error`, `vector_field_error`. | the test file passes |
| 6.2 | `evaluate_run(run_dir, settings, *, metric_names=None, step=None) -> xarray.Dataset` in `evaluation/evaluate.py`. It opens the run (`Run.open`, `experiment/run.py:148`) and loads the model at the step (`load_model`, `experiment/experiment.py:231`); rebuilds the training view from the run's configuration as `Experiment.from_config` does (`experiment/experiment.py:112-117`) and raises `ValueError` when its digest differs from `metadata["data"]["train"]["view_digest"]`; builds the test view with `with_dataset` from `data.files.test`; builds the reference with the system of `data.system` and the long run when a chosen metric needs it; instantiates the chosen metrics with `experiment.instantiate`, giving each metric with a key field its own key folded from `settings.seed`; and calls `evaluate_model`. | the test file passes |
| 6.3 | The dataset's attributes: `step`; `run_dir`; the content hash and the view digest of the test data; the git state (`provenance.git_state`, `experiment/provenance.py:55`); `evaluated_at`; and the resolved settings as a JSON string. | the test file passes |
| 6.4 | `write_evaluation(dataset, run_dir, *, overwrite=False)` writes `<run_dir>/evaluation.nc` with the engine `h5netcdf`, and raises `FileExistsError` when the file exists and `overwrite` is false. `read_evaluation(run_dir)` loads it. | the test file passes |
| 6.5 | `scripts/evaluate.py`, a plain `argparse` script: `RUN_DIR ...`, `--config` (default `configs/evaluate.yaml`), `--metrics NAME ...`, `--step`, `--overwrite`. It enables `jax_enable_x64`, and for each run directory evaluates, writes and prints the scalars. A run that fails is reported with its error and the script goes on; the exit code is 1 when any run failed. | `uv run python scripts/evaluate.py --help` exits 0 |

**Tests** (`tests/test_evaluate.py`, `slow` where it trains).
- The settings file composes: every name of `default` is a key of `metrics`, and every target imports.
- After the 4-step run of a method on a Lorenz63 dataset of 4 trajectories and 200 points, with a test file written beside it and short long-run and Lyapunov settings: `evaluate_run` returns the six default scalars, finite; the file is written; a second write raises; `read_evaluation` returns equal values; the attributes hold the step that `Run.restore` calls best and the test view's digest.
- A training file changed after the run makes `evaluate_run` raise on the digest.
- `--metrics jacobian_error` computes one metric and solves no rollout.

**Smoke run, reported and not committed.** The implementer trains `vanilla` and `efficient_neighborhood` for 20 steps on a scratch Lorenz63 dataset of 20 trajectories and 500 points, as the smoke runs of `runner` did, and runs `scripts/evaluate.py` on both run directories with all ten metrics and `long_run.lyapunov_times=10`. The orchestrator pastes the printed scalars and the `seconds` of each metric into the change document's *Tests*.

**Decisions it depends on:** 10.2, 10.3, 10.6, 10.14. **Run:** `uv run just test dev tests/test_evaluate.py`, then `uv run pytest tests/test_evaluate.py -m slow --hypothesis-profile=dev`.

### 6.7 Unit 7: collecting runs

**Goal.** One table over runs and one over seeds.

**May change:** a new `evaluation/collect.py`; `scripts/collect.py` (new); `pyproject.toml` and `uv.lock` (only if `pandas` must be declared); `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 7.1 | `collect_runs(results_dir) -> pandas.DataFrame`: one row per run directory under `results_dir` that holds `evaluation.nc`, with the columns `dataset`, `noise_level`, `method`, `tag`, `seed` (from the run's `config.yaml`), `step`, every scalar of the file, and from the metadata `train_call_seconds` summed over the entries of `costs` and the largest `peak_bytes_at_end`. A scalar that a run's file lacks is empty in its row. `pyproject.toml` does not declare `pandas` (`:10-36`); `check-dependencies` asks for it, so the unit adds it and runs `uv lock`. | the test file passes |
| 7.2 | `summarize_seeds(runs) -> pandas.DataFrame`: the mean, the sample standard deviation and the count of every scalar over the seeds of one `dataset`, `noise_level`, `method` and `tag`. | the test file passes |
| 7.3 | `scripts/collect.py RESULTS_DIR [--output DIR]` writes `runs.csv` and `seeds.csv`, to `RESULTS_DIR` by default, and prints the second table. | `uv run python scripts/collect.py --help` exits 0 |

**Tests** (`tests/test_collect.py`). Three run directories are written by hand under `tmp_path`, each with a `config.yaml`, a `metadata.json` and an `evaluation.nc` of two scalars, two of them seeds of one configuration: `collect_runs` returns three rows with the values written, and `summarize_seeds` returns two rows whose mean and standard deviation are written out in the test. A directory without `evaluation.nc` is left out.

**Decisions it depends on:** 10.7, 10.15. **Run:** `uv run just test dev tests/test_collect.py`.

### 6.8 Unit 8: the deletions

**Goal.** One way to read a run.

**May change:** the files named below, and the documents that name them.

| Item | What | Evidence |
|---|---|---|
| 8.1 | Deleted: `scripts/analysis_lyapunov.py`, `scripts/analysis_sinkhorn.py`, `scripts/configs_analysis/`, `src/neighborwatch/io.py`. | `grep -rn "load_experiment\|configs_analysis\|neighborwatch.io\|analysis_lyapunov\|analysis_sinkhorn" src scripts tests configs` prints nothing |
| 8.2 | Deleted: `TimeSeriesDataset.downsample` (`data/dataset.py:82-86`). | `grep -rn "downsample" src scripts tests configs` prints nothing |
| 8.3 | The documents that name the deleted files follow: `docs/architecture.md:76` and `:86`, `CLAUDE.md:78-79`, `docs/datasets/lorenz63.md:113-115`, and the rows of `docs/papers/watch-your-neighbors.md:37` and `:51`, which name `scripts/evaluate.py` with the metric in place of the deleted script. | `uv run just check` passes |
| 8.4 | `tests/test_imports.py` follows, if it lists a deleted module. | the fast tier passes |

**Decisions it depends on:** 10.8. **Run:** `uv run just test`.

## 7. Baseline

Section 4 states it. Nothing is red at `4ac94f5` by the record of `runner`. The open issues of that change document stand; this branch closes "`io.py` and the analysis scripts" and none of the others.

## 8. The documents unit

Before it, the full tier runs once: `uv run just test default`, then `uv run just test-slow`, and `uv run just check`. Their counts go into the change document.

The orchestrator writes:

- `docs/changes/2026-12-03-evaluation.md`: *Summary*; *Design* (the decisions of section 10 that are not in the ADR, C1 to C12 with their markers, each unit's own decisions and deviations, and the sentence that no unit edited the method core); *Tests* (the counts and the smoke run of unit 6); *Open issues*; *Review notes*; status `landed`.
- **ADR-0007**, "Evaluation: metrics over shared rollouts, one file per run": decisions 10.1 to 10.6 and 10.12, with assumption C1 marked.
- ADR-0003 gets a *History* line for the Lyapunov settings in the data file. ADR-0006 gets one for the cost record.
- `docs/verification.md`: one row per oracle of units 3 to 5, V2 onward, each with its test, its oracle, its tolerance, its tier and the commit at which it passed. Row V1 is unchanged.
- `docs/glossary.md`: a row for each of the ten metrics, with its symbol in the paper where it has one and its code name, and rows for "long run" and "baseline value".
- `docs/coding-standards.md`: `evaluation` and `metrics` in the clean scope.
- `docs/architecture.md` and `docs/index.md` for every module, script, configuration file and document added or removed, and the data flow of an evaluation.
- `docs/papers/watch-your-neighbors.md`: the rows of the figures and tables that a metric of this branch now regenerates name the metric, state `planned`.
- `docs/findings.md`: F21 gains a dated line that item 2.5 corrects it; F20 that item 3.5 replaces the function; F22 that `evaluate_run` uses the clean test view.
- `docs/roadmap.md`: the units appended to *Done*.
- This plan's status becomes `executed`.
- A skill proposal, if a correction recurred.

## 9. Gates

The session implements all ten units and returns to Joon once, after unit 9 (C11). It does not stop on a problem that leaves later work possible:

- A unit that would have to edit `losses/`, `neighborhood/` or `continuous/variational.py` leaves that item undone, records it under *Open issues* with an `[unconfirmed]` marker, and the session goes on with every unit that does not depend on it.
- A unit that fails its evidence after two briefs is recorded the same way, with the failing output, and the session goes on where it can.
- A gap in this document is filled by the implementer's best reading, stated under *Design* with an `[unconfirmed]` marker.
- The session stops early only when nothing further can be built: the environment does not install, or the fast tier is red at `4ac94f5`.

The review and the merge are Joon's. After them come row V1 and the exit check, which are his runs.

## 10. Decisions and where they are recorded

| # | Decision | Reason | Recorded in |
|---|---|---|---|
| 10.1 | The reported metrics are the valid prediction time, the Sinkhorn divergence, the Lyapunov spectrum, the Jacobian error and the vector-field error, and with 10.10 the KL divergence. | The paper's metrics; the Sinkhorn divergence because the MMD is a training loss of two methods. | **ADR-0007** (new) |
| 10.2 | Every metric is computed against the clean test view, and every forecast starts from a clean test state. | The paper's appendix, and JacobianODE, which evaluates on held-out trajectories without noise. A noisy start measures the model and the initial error together. | ADR-0007; finding F22 |
| 10.3 | A horizon longer than the test file is solved from the true system in the training coordinates. Joon reconsiders if it is too expensive. | The horizon is then a setting of the metric and not of the stored file. | ADR-0007 |
| 10.4 | The data file records the span, the step and the tolerances of its Lyapunov spectrum. | The model's spectrum must be computed alike; the old script hard-coded them. | ADR-0003, History |
| 10.5 | A metric is an `AbstractMetric` in `evaluation/` that declares its `required_model_type` and returns a dataset of its scalar and its detail. A metric that the model cannot supply is skipped and the skip is recorded. | JacobianODE will supply a Jacobian and a prediction and no vector field. | ADR-0007 |
| 10.6 | `scripts/evaluate.py RUN_DIR` is a plain command-line script that evaluates the best step, writes `evaluation.nc` in the run directory, checks the digest of the training view, and refuses to overwrite. | Its configuration is the run's own; a silent overwrite would lose which code computed a number. | ADR-0007 |
| 10.7 | `scripts/collect.py` writes one table over runs and one over seeds. | The paper's tables were assembled by hand (finding F4). | *Design* |
| 10.8 | The analysis scripts, `io.py` and `TimeSeriesDataset.downsample` are deleted. | They cannot read a run of the new trainer. | *Design* |
| 10.9 | Each metric is tested on the true system as the model and on a linear system with a closed form, and gets a row in the verification document. The session trains nothing beyond the short runs of the tests. | An expected value comes from an independent source. | verification |
| 10.10 | The KL divergence of dysts is ported to JAX with an explicit key, a variance of 1.0 in the training coordinates and 1000 samples, through a design document. | A reviewer of the NeurIPS round asked for it. | `design/kl-divergence.md` |
| 10.11 | The functions of `metrics/` and `analysis/` without a caller stay. Four of them become metrics that run when named: the spectral Hellinger distance, the MMD, the flow-map Jacobian error and the cosine similarity. The estimators, the helpers and `plotting/` stay plain. | Joon's decision of 2026-12-03, against the writer's recommendation to delete them. | *Design* |
| 10.12 | The distribution metrics compare 5000 states of a long run of the model with 5000 of the true system. The numbers are settings, and Joon fixes them from the first real evaluations. | Fifty states are too few for a distribution distance. | ADR-0007 |
| 10.13 | The valid prediction time uses the stored test trajectories and records how many never crossed the threshold. | A saturated value is then visible; a longer horizon follows only if the exit check shows saturation. | *Design* |
| 10.14 | `evaluation.nc` records the wall time of each metric. | Whether the long solve and the spectrum are too expensive is then measured. | *Design* |
| 10.15 | Every run records its training time, its evaluation time, the time to build its tables and its peak memory. | Reviewers asked for cost; the record is nearly free. The peak is of the whole process and cannot isolate one training step. | ADR-0006, History |
| 10.16 | The benchmark of one training step per method, with FLOPs, is a row of stage 3. | Its numbers matter only for the methods that pass gates A and B, and the FLOP count needs its own check. | roadmap |

ADR-0007 meets the three-part test: stored evaluation files depend on its layout, the rule that a model is skipped and not failed surprises without the JacobianODE context, and 10.2 and 10.3 each chose between two conventions.

## 11. Roadmap text

Item 0.3 makes these edits to `docs/roadmap.md` at `4ac94f5`. The *Done* ledger and every section that this list does not name are unchanged. The frontmatter `sources` gains `"plans/2026-12-03-evaluation.md"`, and `updated` becomes the date of the commit.

**1. The heading** `## Branch 4: `runner` (current)` becomes `## Branch 4: `runner` (merged on 2026-12-03)`.

**2. The section *Branch 5: `evaluation`*** is replaced by the text below.

```markdown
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
```

**3. In *Stage 3: comparisons and scaling*,** one row is added at the end of the table: "Measure the time, the peak memory and the FLOPs of one training step per method on a fixed batch, one process per method | the final models".

**4. Unit 9 appends** one row per unit to *Done*, in the form of the existing rows.
