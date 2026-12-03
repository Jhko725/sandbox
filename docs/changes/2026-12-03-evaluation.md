---
type: change
status: landed
updated: 2026-12-03
sources:
  - "../plans/2026-12-03-evaluation.md"
---

# Change: `evaluation`

## Summary

The branch gives `neighborwatch` one evaluation of a trained run and a record of what a
run costs. It implements units 0 to 9 of the plan
[`2026-12-03-evaluation.md`](../plans/2026-12-03-evaluation.md), and
[ADR-0007](../decisions/0007-evaluation.md) records the design of the evaluation.

- **A metric is one class with a declared need.** `AbstractMetric` names the model
  class and the shared rollouts that it reads. `evaluate_model` skips a metric that the
  model cannot supply, solves each rollout once, and merges the datasets that the
  metrics return.
- **Ten metrics exist under the contract.** The six default metrics are the valid
  prediction time, the Sinkhorn divergence, the KL divergence, the Lyapunov error, the
  Jacobian error and the vector-field error. The cosine similarity, the flow-map
  Jacobian error, the MMD and the spectral Hellinger distance run when named.
- **Every metric reads the clean test set in the training coordinates.** The analysis
  scripts read noisy test states (finding F22).
- **The distribution metrics compare long runs.** The true system and the model are
  each solved for 100 Lyapunov times from the clean test states, and 5000 states of
  each run are compared.
- **A run has one evaluation file.** `scripts/evaluate.py RUN_DIR` writes
  `evaluation.nc` in the run directory, with the scalars, their details, the time of
  each metric and rollout, and the provenance of the evaluation.
- **`scripts/collect.py` writes one table over runs and one over seeds.**
- **A run records its cost.** The trainer logs the training time, the evaluation time
  and the peak device memory, and the metadata gain the list `costs`.
- **The data file records the settings of its Lyapunov spectrum,** so that the
  spectrum of a model is computed alike. The stored files do not load until Joon
  regenerates them.
- **The KL divergence of dysts is ported to JAX,** from the design document
  [`design/kl-divergence.md`](../design/kl-divergence.md).
- **The analysis scripts, `io.py` and `TimeSeriesDataset.downsample` are deleted.**

No unit edited the method core (`losses/`, `neighborhood/`,
`continuous/variational.py`).

## Design

Joon settled the decisions of section 10 of the plan. ADR-0007 records decisions 10.1
to 10.6 and 10.12, ADR-0003 records 10.4, and ADR-0006 records 10.15. The others are
recorded here.

- **`scripts/collect.py` writes one table over runs and one over seeds (10.7).** The
  paper's tables were assembled by hand (finding F4).
- **The analysis scripts, `io.py` and `TimeSeriesDataset.downsample` are deleted
  (10.8),** because they cannot read a run of the new trainer.
- **Each metric is tested on the true system as the model and, where a closed form
  exists, on a linear system (10.9).** The verification document has one row per
  oracle, V2 to V13. The session trained nothing beyond the short runs of the tests and
  the smoke run.
- **The functions of `metrics/` and `analysis/` without a caller stay (10.11).** Joon
  decided this on 2026-12-03, against the writer's recommendation to delete them. Four
  of them became metrics that run when named.
- **The valid prediction time uses the stored test trajectories (10.13)** and records
  per trajectory whether the threshold was crossed, so a saturated value is visible.
- **`evaluation.nc` records the wall time of each metric (10.14).**
- **The benchmark of one training step per method is a row of stage 3 (10.16).**

The branch can be undone by reverting it, except for data files: a file written after
unit 2 holds four more attributes, which the older code ignores, and a file written
before it does not load in the new code.

### Assumptions of the plan

Each assumption is the writer's, and Joon has not confirmed it.

- **C1. Metrics read shared rollouts.** A metric declares `needs_forecast` and
  `needs_long_run`, and `evaluate_model` solves each rollout once. A metric that solves
  for itself would solve the long run four times. [unconfirmed]
- **C2. The long run is 100 Lyapunov times,** and the samples come from its second
  half. The values are in `configs/evaluate.yaml`. [unconfirmed]
- **C3. Each of the Sinkhorn divergence, the MMD and the KL divergence records its
  baseline,** the value between two disjoint samples of the true long run. [unconfirmed]
- **C4. The valid prediction time follows the paper's definition,** per trajectory at
  0.3, in Lyapunov times (finding F20). [unconfirmed]
- **C5. `power_spectrum1d` is corrected** to `(x - mean(x)) / std(x)` (finding F21).
  [unconfirmed]
- **C6. `evaluation/` is a new subpackage, and `metrics/` stays the pure functions.**
  Both joined the clean scope; `analysis/` did not. [unconfirmed]
- **C7. The settings of an evaluation are one YAML file,** `configs/evaluate.yaml`,
  read by a plain command-line script. [unconfirmed]
- **C8. The names:** the ten metric names, `evaluation.nc`, the logged names
  `time/train_seconds`, `time/eval_seconds`, `time/first_step_seconds` and
  `memory/peak_bytes`, and the metadata key `costs`. [unconfirmed]
- **C9. The scalar of the cosine similarity is its mean over the forecast times.**
  [unconfirmed]
- **C10. The flow-map Jacobian error is computed at 1000 clean test states,** drawn
  with the evaluation key. [unconfirmed]
- **C11. The session implemented the whole plan and returns to Joon once.** The
  `orchestrate-implementation` skill stops after every three commits unless the handoff
  says otherwise; the handoff does. [unconfirmed]
- **C12. The file names of the plan and of this document.** [unconfirmed]

### Decisions and deviations of each unit

The implementers took the decisions below where the plan was silent, or the
orchestrator took them when an implementer stopped. Joon has confirmed none of them.

- **Unit 0, the evidence of finding F22.** The plan cites
  `scripts/analysis_sinkhorn.py:46-47` and `scripts/analysis_lyapunov.py:39`. At
  `4ac94f5` the two reads of the noisy test states were at `:52` and `:42`, and the row
  cites those lines.
- **Unit 1, two more waits for the device.** `Trainer.train` waits once after the first
  step, as the plan says, and once before each evaluation, so that steps still queued
  on the device count as training time. `Experiment.from_config` waits for the two
  neighbor tables before their clock stops. [unconfirmed]
- **Unit 1, where the cost is logged.** `time/first_step_seconds` is merged into the
  first step's own log record, because a test of `runner` asserts one record per step.
  The other times are a second record at the step of each evaluation, after the
  checkpoint, and are logged only when the call has an evaluator. `Run.record_cost`
  adds the key `at`; a call that raises records nothing. [unconfirmed]
- **Unit 2, `lyapunov_settings` is a required field of `TimeSeriesDataset`,** without a
  default. In `generate_datasets` the solver's tolerances pass through `typing.cast`,
  since `SolverConfig` types them as optional.
- **Unit 3 is two commits.** The orchestrator split it, because one diff would have
  held the whole of `metrics/` and the new package: `ddb9f2c` brings `metrics/` into
  the clean scope with the new `valid_prediction_time`, and `a900f08` adds
  `evaluation/`.
- **Unit 3, `AbstractMetric` is an `eqx.Module`,** where the plan says an `abc.ABC`. A
  metric that draws random numbers holds a JAX key, and rule R2 lets only an
  `eqx.Module` hold a JAX array. Abstract methods work as before, since the metaclass
  of equinox derives from `ABCMeta`. [unconfirmed]
- **Unit 3, the edges of the valid prediction time.** "Exceeds" is a strict
  inequality. A trajectory whose error exceeds the threshold at the first time gets 0
  and counts as crossed. The metric puts the clean first state in front of the
  forecast, so the time is measured from the first time of the test file.
  [unconfirmed]
- **Unit 3, annotations that the import hook forced in `metrics/`.** The bandwidths of
  `maximum_mean_discrepancy` are floats or scalar arrays, `sigma` of the Gaussian
  filter is a float or an integer, and four return shapes were corrected. No function
  computes anything else. The docstring of `cosine_similarity` now says that the
  function ignores its `axis` argument.
- **Unit 3, the solve-once test counts runs of `predict`,** through
  `jax.debug.callback`, where the plan says traces. A second forecast of the same model
  reuses the compiled program, so a count of traces would not see it.
- **Unit 3, names where the plan was silent.** The detail dimensions are `trajectory`,
  `forecast_time`, `time` and `point`. `evaluate_model` merges with an exact join, so
  two metrics that give one dimension different coordinates raise. Each metric raises
  `TypeError` when called with a model of the wrong class, and `FlowMapJacobianError`
  raises when it is asked for more states than the reference has.
- **Unit 3, `docs/architecture.md` got two edits,** the tree entry and the name in the
  sentence that lists the directories, because `check-docs` reads the sentence.
- **Unit 4, the floor in the log domain** is `log p - max(log q, log(floor))`, which
  equals flooring the density as dysts does. [unconfirmed]
- **Unit 4, the function carries no jit.** The metric `KLDivergence` is where the host
  calls in, and it jits with `num_samples` static. The points are processed one at a
  time with `jax.lax.map`, so the memory is that of one point against both samples.
- **Unit 4, the source and its citation.** The port reads `dysts/metrics.py` at commit
  `ee0a0e0`, and the bibliography cites the repository at that commit as Gilpin 2026.
  The README of dysts asks for a citation of the paper (Gilpin 2021). Hess et al. 2023
  is labeled as cited through dysts, since the session did not read the paper.
  [unconfirmed]
- **Unit 5, the draws of the long run.** Two fold-in indices exist. The first draws
  the sample of the true run and of the model's run, so both are taken at the same
  trajectories and times, which the plan's test of the true system as the model
  requires. The second draws the baseline sample from the states that the first sample
  does not hold. Both estimates of `KLDivergence` use the metric's own key.
  [unconfirmed]
- **Unit 5, the plan's `long_run` is two functions.**
  `EvaluationReference.with_long_run(settings, batch_size=...)` solves the true system
  and returns a reference that holds the run, the baseline sample and the settings.
  `rollouts.long_run(model, reference, batch_size=...)` solves the model with
  `predict`. `with_long_run` raises when fewer than twice `num_samples` states remain
  after the discarded part.
- **Unit 5, the solver of the Lyapunov error** is the reference solver with the
  tolerances of the stored settings, so the model's field is solved as the stored
  spectrum was. The exponents are compared without a conversion, because the
  standardization scales each coordinate and leaves the exponents unchanged.
  [unconfirmed]
- **Unit 5, two tolerances of the plan were loosened.** The plan asks for 0 to 1e-8
  for all four distribution metrics with the true system as the model. The Sinkhorn
  divergence of a sample with itself is about 4e-8, the residual of the convergence
  threshold 0.001 of ott-jax, so its check is 1e-6 and below 1e-3 of its baseline. The
  spectral Hellinger distance is a square root of a rounding error of 1e-16, so its
  check is 1e-6. The MMD and the KL divergence keep 1e-8. [unconfirmed]
- **Unit 5, one edit outside the unit's list:** the clamp of `hellinger_distance`,
  under *Bugs fixed*. [unconfirmed]
- **Unit 6, values that the plan did not give.** `batch_size` is 0, one `vmap` over
  the test trajectories. The MMD bandwidths are 0.2, 0.5, 0.9 and 1.3, those of finding
  F15. The reference solver has `max_steps: 262144`, about six times the steps of a
  long run of Rossler76; the bound is finite because the flow-map Jacobian
  differentiates a solve in reverse mode. [unconfirmed]
- **Unit 6, the key of a metric** is the seed's key folded with a CRC-32 checksum of
  the metric's name, so a metric computed alone gives the number that it gives in a
  full evaluation. [unconfirmed]
- **Unit 6, the rollout times.** `evaluation.nc` also holds `rollout_seconds` over the
  dimension `rollout` and the attribute `reference_long_run_seconds`. Decision 10.14
  wants to measure whether the long solve is too expensive, and the per-metric
  `seconds` leave the shared rollouts out. The orchestrator asked for the follow-up
  commit `360621c`. [unconfirmed]
- **Unit 6, the settings are a frozen dataclass,** `EvaluationSettings`, read with
  OmegaConf. `evaluation_path` refuses an existing file before the evaluation starts,
  so the script spends no time on a run that it would not write.
- **Unit 6, the test data files store an illustrative spectrum,** 0.9056, 0 and
  -14.5723, because a long run needs a positive largest exponent.
  `write_lorenz63_files` moved from `tests/test_experiment.py` to `tests/helpers.py`.
- **Unit 7, columns that the plan did not name.** `collect_runs` adds `run_dir`, finds
  the run directories recursively and sorts them. `summarize_seeds` names its columns
  `<scalar>_mean`, `<scalar>_std` and `<scalar>_count`, with the sample standard
  deviation. A run without `costs` has empty cost columns. [unconfirmed]
- **Unit 8 followed its list.** `tests/test_imports.py` listed no deleted module.
- **Unit 9, the paper record.** The rows of Fig. 4 and Fig. 8 name the metric of this
  branch beside the notebook, each with a question mark, since the session did not
  confirm what the figures show. [unconfirmed]
- **Unit 9, ADR-0007 states assumption C1 in prose.** `check-docs` refuses the marker
  in an accepted ADR, so the marker is in this section.
- **Unit 9, the glossary rows of the metrics** are the session's wording and carry one
  marker for all twelve.

## Bugs fixed

- **`power_spectrum1d` did not standardize.** It subtracted `mean / std` from the
  signal. The symptom is a spectrum that keeps the power of the mean at the zero
  frequency, and so a period estimate and a spectral Hellinger distance that depend on
  the offset of the signal (finding F21, unit 2).
- **`hellinger_distance` returned NaN for two equal spectra.** Rounding can put
  `sum(sqrt(p * q))` above 1 by 2e-16, and the square root of the negative difference
  is NaN. The argument of the square root is now clamped at zero. The symptom would be
  a NaN spectral Hellinger distance for a model whose spectrum equals the true one to
  rounding (unit 5). [unconfirmed]
- **`valid_prediction_time` did not follow the paper's definition** (finding F20,
  unit 3). Nothing called it.

## Tests

The full tier ran once at the end, at `65e6c3a`, on the CPU, on 2026-12-03:
`uv run just test default` gives `185 passed`, `uv run just test-slow` gives
`17 passed`, and `uv run just check` exits 0. Nothing is red and no `xfail` is pinned.
The baseline at `3f4d15f` was `159 passed` and `9 passed`. The documents of unit 9
change no code.

Two tests of earlier branches fail intermittently in the fast tier; *Open issues*
gives the measurement. The full-tier run above had neither failure.

The counts as each unit landed, at the `dev` profile:

| Unit | Commit | Fast tier | Slow tier | Test files of the unit |
|---|---|---|---|---|
| 1 | `8042635` | 161 passed | not run in full | `tests/test_training.py` and `tests/test_experiment.py`: 56 passed, and 4 passed in the slow part of the latter |
| 2 | `c720b0b` | 167 passed | 10 passed | `tests/test_dataset_identity.py` and `tests/test_metrics_statistical.py`: 30 passed; `tests/test_data_generation.py`, slow: 6 passed |
| 3 | `ddb9f2c`, `a900f08` | 168, then 173 passed | 10 passed | `tests/test_evaluation_metrics.py`: 6 passed |
| 4 | `e548078` | 177 passed | not run | `tests/test_metrics_distances.py`: 4 passed |
| 5 | `f10d45c` | 180 passed | 14 passed | `tests/test_evaluation_metrics.py`: 4 passed in its slow part |
| 6 | `09393f1`, `360621c` | 182 passed | 17 passed | `tests/test_evaluate.py`: 2 passed, and 3 passed in its slow part |
| 7 | `5ff61d5` | 185 passed | not run | `tests/test_collect.py`: 3 passed |
| 8 | `65e6c3a` | 185 passed | 17 passed | none of its own |

What the tests pin down:

- **The cost record** (`tests/test_training.py`, `tests/test_experiment.py`): the
  logged times are nonnegative, the training time does not decrease, the times do not
  reach the checkpointer, and the metadata hold one entry of seven keys per call of
  `Experiment.train`, two after a resume.
- **The Lyapunov settings** (`tests/test_dataset_identity.py`,
  `tests/test_data_generation.py`): they survive the file, and a file without one of
  the four attributes raises.
- **The metrics** (`tests/test_evaluation_metrics.py`, `tests/test_metrics_distances.py`):
  rows V2 to V13 of [`verification.md`](../verification.md), each against the true
  system as the model or a closed form.
- **The contract** (`tests/test_evaluation_metrics.py`): a model of the lowest rung
  skips three metrics and the skip is recorded; the forecast and the long run are each
  solved once; two metrics of one name raise.
- **The evaluation of a run** (`tests/test_evaluate.py`): after a 4-step run, the six
  default scalars are finite, the file is written and read back equal, a second write
  raises, a changed training file raises on the digest, and `jacobian_error` alone
  solves no rollout.
- **The tables** (`tests/test_collect.py`): three run directories written by hand give
  three rows and two summary rows with the values written out.

To run them: `uv run just test dev tests/test_evaluation_metrics.py tests/test_evaluate.py tests/test_collect.py tests/test_metrics_distances.py`,
and `uv run pytest tests/test_evaluation_metrics.py tests/test_evaluate.py -m slow --hypothesis-profile=dev`.

### Smoke run of unit 6

The implementer of unit 6 ran it at `09393f1` on the CPU, and nothing of it is
committed. It shows that the script runs end to end on two methods; a model of 20
steps says nothing about a method.

- **Data:** Lorenz63, 20 trajectories of 500 points per split at a step of 0.00758,
  written by `generate_ode_data.py` with a Lyapunov span of 40 in place of 400.
- **Training:** `scripts/train.py` with `method=vanilla` and
  `method=efficient_neighborhood`, 20 steps each, evaluated every 10 steps.
- **Evaluation:** `scripts/evaluate.py` with all ten metrics and a copy of the
  settings in which `long_run.lyapunov_times` is 10.

For the efficient method, `lyapunov_error` raised "The maximum number of solver steps
was reached" in the model's variational solve, and the script wrote no file for the
run (*Open issues*). Its column below is a second evaluation with the other nine
metrics. The rollout times are not in the table: the smoke run predates the commit
that records them.

| Metric | Vanilla | Seconds | Efficient Neighborhood | Seconds |
|---|---|---|---|---|
| `valid_prediction_time` | 0.0595 | 0.08 | 0.0776 | 0.09 |
| `cosine_similarity` | 0.0013 | 0.06 | 0.1589 | 0.06 |
| `jacobian_error` | -0.0386 | 0.23 | -0.0227 | 0.23 |
| `vector_field_error` | -0.0412 | 0.13 | -0.0855 | 0.11 |
| `flow_map_jacobian_error` | -1.0733 | 10.03 | -1.0567 | 8.33 |
| `sinkhorn` | 1.2069 | 11.05 | 38.3434 | 9.62 |
| `mmd` | 2.5775 | 0.75 | 0.3835 | 0.68 |
| `kl_divergence` | 0.5742 | 0.42 | 0.7763 | 0.41 |
| `spectral_hellinger` | 0.0411 | 0.19 | 0.0413 | 0.17 |
| `lyapunov_error` | 5.2901 | 2.34 | raised | none |

The baselines were the same for both runs, since they depend on the true system only:
0.0015 for the Sinkhorn divergence, 0.0010 for the MMD and -0.0006 for the KL
divergence.

## Open issues

The open issues of the change document of `runner` stand, except "`io.py` and the
analysis scripts", which unit 8 closes.

- **A metric that raises ends the evaluation of its run.** In the smoke run,
  `lyapunov_error` hit the step limit of the solver on the 20-step model of the
  efficient method, and the script wrote no file for that run. Item 6.5 of the plan
  says that a run that fails is reported and the script goes on. Whether a failing
  metric should instead be recorded and the other metrics kept is Joon's decision. It
  bears on the exit check, since `lyapunov_error` is a default metric. [unconfirmed]
- **A perfect model scores minus infinity on the three relative errors.** The scalar
  is the mean of the base-10 logarithm, as the plan defines it, and a ratio of exactly
  zero has no logarithm. It happens with the true system as the model. A trained model
  does not reach zero.
- **The Jacobian error and the vector-field error take no batch size.** They `vmap`
  over every clean test state at once, which may need a bound on a large test set.
- **`cosine_similarity` ignores its `axis` argument** and always centers and averages
  over the first axis. The plan keeps the functions of `metrics/` as they compute, so
  the function is documented and unchanged.
- **Two tests of earlier branches fail intermittently in the fast tier.** In five runs
  from cold bytecode at `360621c`, two failed in
  `tests/test_training.py::test_orbax_checkpointer_round_trip`, where a restore did not
  find a checkpoint on disk, and one in
  `tests/test_lyapunov.py::test_lyapunov_gr_of_linear_field`, on the `filter_too_much`
  health check of hypothesis. This branch changed neither test nor
  `training/checkpoint.py` nor `analysis/lyapunov.py`. The session did not run
  `4ac94f5` repeatedly, so that the failures predate the branch follows from the
  unchanged code and was not measured.
- **Stale bytecode can hide the jaxtyping import hook.** After `metrics/` joined the
  clean scope, a cached `.pyc` in this clone kept the module unchecked until the cache
  was deleted. A fresh clone and CI are not affected. A recipe that clears the cache
  when the `clean` list changes would prevent it.
- **The stored data files do not load** until Joon regenerates them, since they lack
  the four attributes of unit 2. This is step 1 of his closing steps.
- **The paper record names the metrics for four rows only:** Fig. 4, Fig. 5, Fig. 8
  and Table 11. The other rows keep their notebooks until Joon reads them against the
  metrics.
- **Two sentences still count the old steps of the branch.** Section 11 of the plan
  renumbers Joon's closing steps of this branch from 4 and 5 to 1 and 2, and says that
  every section it does not name is unchanged. `docs/roadmap.md`, *Open topics*, still
  reads "step 5 of branch 5", and row V1 of `docs/verification.md` still reads "step
  4". Both are left for Joon. [unconfirmed]
- **The subagent of unit 7 returned an empty report.** The orchestrator reviewed its
  commit `5ff61d5` and reran its evidence in place of the report.

## Review notes

### Round 1: from `4ac94f5`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-03-evaluation.md` — this document, opened in unit 0. Unit 9: *Summary*, *Design*, *Bugs fixed*, *Tests* and *Open issues* written; status `landed`. | | |
| `docs/plans/2026-12-03-evaluation.md` — the handoff, saved from the Project; its frontmatter status is `planned`. Unit 9: status `executed`. | | |
| `docs/index.md` — lists the plan and this document; the change document of `runner` is `merged`. Unit 4: the table of design documents, with `design/kl-divergence.md`. Unit 9: ADR-0007 listed, the decisions of ADR-0003 and ADR-0006 extended, this document `landed` and the plan `executed`. | | |
| `docs/changes/2026-12-02-runner.md` — status `merged`. | | |
| `docs/roadmap.md` — unit 0: the text of section 11 of the plan. `runner` is merged, `evaluation` is current with its ten units and Joon's two closing steps, and stage 3 gains the benchmark of one training step. Unit 9: the ten units appended to *Done*. | | |
| `docs/findings.md` — unit 0: rows F20 (`valid_prediction_time` against the paper's definition), F21 (`power_spectrum1d` does not standardize) and F22 (the analysis scripts read noisy test states), each marked as unconfirmed. Unit 9: a dated paragraph says how the branch answers F20, F21 and F22. | | |
| `src/neighborwatch/training/cost.py` — unit 1: new; `peak_memory_bytes` returns the first local device's `peak_bytes_in_use`, or `None` on a device without memory statistics, such as the CPU. | | |
| `src/neighborwatch/training/trainer.py` — unit 1: `Trainer.train` logs `time/first_step_seconds` with the first step's metrics, after one wait on them, and at each evaluation logs `time/train_seconds`, `time/eval_seconds` and, where the device reports it, `memory/peak_bytes`; the private `_Clock` keeps the evaluation time, and `_evaluate_and_save` waits for the queued steps before its clock starts. The checkpointer receives the validation metrics alone, as before. | | |
| `src/neighborwatch/experiment/run.py` — unit 1: `Run.record_cost` appends an entry with its time `at` to the metadata list `costs` and rewrites `metadata.json`; a resume keeps the earlier entries. | | |
| `src/neighborwatch/experiment/experiment.py` — unit 1: `from_config` times the two neighbor tables, waiting for them, and reads the peak memory after them, into the new fields `table_seconds` and `peak_bytes_after_tables`; `train` times its call and records one cost entry through `Run.record_cost`. | | |
| `tests/test_training.py` — unit 1: the cost of a call is logged at the first step and at each evaluation, nonnegative, with a nondecreasing training time, and is kept from the checkpointer; `peak_memory_bytes` returns `None` or a positive integer. | | |
| `tests/test_experiment.py` — unit 1 (slow): a run of 4 steps has one cost entry of seven keys, with a positive table time for the method with neighbor tables, and a resumed run has a second entry. Unit 2: the data files of the fixture are written with settings, since `to_hdf5` requires them. Unit 6: the data files, the composition of `configs/train.yaml` and the small configuration of a run move to `tests/helpers.py`, and the fixture calls them; the spectrum of the files is now the published Lorenz63 one instead of zeros. | | |
| `src/neighborwatch/data/dataset.py` — unit 2: the frozen dataclass `LyapunovSettings` (`t_max`, `dt`, `rtol`, `atol`) and the field `lyapunov_settings` of `TimeSeriesDataset`; `to_hdf5` writes the four `lyapunov_*` attributes and raises when the settings are `None`; `from_hdf5` raises `ValueError` naming a missing attribute; `generate_ode_dataset` passes `None`. Unit 8: `TimeSeriesDataset.downsample` is deleted. | | |
| `scripts/data_generation/generate_ode_data.py` — unit 2: `generate_datasets` sets `lyapunov_settings` from `lyapunov_t_max`, `lyapunov_dt` and the tolerances of `solver_config`. | | |
| `src/neighborwatch/metrics/statistical.py` — unit 2: `power_spectrum1d` standardizes as `(x - mean(x)) / std(x)`; the parentheses were missing (F21). Unit 3: a module docstring and docstrings for every function; the annotations the import hook enforces: `sigma` takes a float or an integer, since the period estimate passes an integer smoothing; `power_spectrum1d` returns `N//2+1` frequencies and `gaussian_kernel_1d` `2 * radius + 1` values. Nothing computes differently. Unit 5: `hellinger_distance` clamps `1 - sum(sqrt(p * q))` at 0, since rounding gave NaN for a spectrum against itself; an edit outside the unit's list, authorized by the orchestrator. | | |
| `tests/test_dataset_identity.py` — unit 2: the fixture carries settings; a round trip keeps them; a file without one of the four attributes raises naming it; `to_hdf5` raises without settings. | | |
| `tests/test_data_generation.py` — unit 2 (slow): each split's settings equal the arguments and the solver tolerances, and survive the file. | | |
| `tests/test_metrics_statistical.py` — unit 2: a sine plus an offset has zero power at the zero frequency after standardization and its maximum at its own bin; the test fails on the code of `4ac94f5` Unit 3: the two calls pass JAX arrays, which the import hook now requires. Unit 5: the Hellinger distance of the uniform distribution on 9 points with itself is finite and below 1e-6; the test failed with NaN before the clamp. | | |
| `tests/helpers.py` — unit 2: the docstring of `lorenz63_dataset` names the missing settings; the dataset follows from `generate_ode_dataset`. Unit 3: `FieldModel`, an `AbstractVectorFieldModel` of a given field and solver, built by `field_model`; the solver `tight_bounded`, which reverse-mode differentiation of a solve needs; four tolerances of the evaluation tests. Unit 4: the tolerances `kl_sampling_sigmas` (4 standard errors) and `kl_self` (1e-12). Unit 5: the tolerances `true_system_distribution` (1e-8), `true_system_sinkhorn` (1e-6), `sinkhorn_baseline_ratio` (1e-3), `hellinger_self` (1e-6) and `true_system_lyapunov` (1e-10). Unit 6: `write_lorenz63_files`, `compose_train` and `small_train_config`, moved from `tests/test_experiment.py` with `CONFIGS`, `SPLITS` and `NEIGHBOR_METHODS`; the files store the Lorenz63 spectrum 0.9056, 0, -14.5723 of `tests/test_evaluation_metrics.py`, since a long run is measured in Lyapunov times of a positive exponent. | | |
| `docs/datasets/lorenz63.md` — unit 2: the file layout names the four `lyapunov_*` attributes. Unit 8: the known problem about the analysis scripts names `scripts/evaluate.py` as their replacement; `updated` is 2026-12-03. | | |
| `pyproject.toml` — unit 3: `src/neighborwatch/metrics` joins the `clean` list and its copy in ruff's per-file ignores, and `src/neighborwatch/evaluation` joins both after it. Unit 7: `pandas>=3.0.1` joins the dependencies, after `ott-jax`; `uv.lock` records it in the dependencies of `neighborwatch`. | | |
| `src/neighborwatch/metrics/pointwise.py` — unit 3: `valid_prediction_time(t, x_true, x_pred, threshold)` returns per trajectory the last time before the error first exceeds `threshold`, measured from `t[0]`, and whether it exceeds it at all; the error is the Euclidean norm of the difference over the square root of the dimension (C4, F20); a trajectory above `threshold` at `t[0]` gets 0. `root_mean_square_error` has a docstring that says what it computes, and every function has docstrings and annotations; `cosine_similarity`'s docstring says that `axis` is not used. | | |
| `src/neighborwatch/metrics/error.py` — unit 3: a module docstring, a docstring, and the return annotation of `relative_error_norm`, which keeps the axes outside `axis`. | | |
| `src/neighborwatch/metrics/measure_distances.py` — unit 3: a module docstring and docstrings for the three functions; `sinkhorn` and `sinkhorn_divergence` are annotated and take samples of different sizes; the bandwidths of `maximum_mean_discrepancy` are annotated as floats or scalar arrays, since `jax.jit` traces them. Unit 4: `gaussian_mixture_kl_divergence(p, q, key, *, num_samples, variance, floor)`, the KL divergence of dysts at commit `ee0a0e0` with a key and log-domain densities; the floor acts as `max(log q, log floor)`, which equals flooring the density; the points are processed one at a time with `jax.lax.map`; no jit of its own. | | |
| `tests/test_evaluation_metrics.py` — unit 3: new; on hand-built arrays of two trajectories of dimension 2, the valid prediction time is 1.5 for the trajectory that crosses 0.3 between the times 2.5 and 3.0 and the last time, 2.5, for the one that never crosses; the test fails on the code of `c720b0b`. The true system of a Lorenz63 reference of 4 trajectories and 200 points, evaluated as a model, has relative Jacobian and vector-field errors below 1e-10, a flow-map Jacobian error below 1e-6, the whole span as the valid prediction time of every trajectory and a cosine similarity of 1; a linear model against a linear system has the Jacobian and flow-map errors written out with SciPy's `expm`; the reference's Jacobian is `diag(1/s) J(v) diag(s)` with the oracle `J`; `evaluate_model` skips the three metrics that a model of the base rung cannot supply, runs its `predict` once per trajectory for two forecast metrics, and raises on two metrics of one name. Unit 5: the long run's sample holds distinct states from after the discarded part, repeats with one seed, and shares no state with the baseline (slow); the true system as the model has the true samples, MMD and KL below 1e-8, Sinkhorn below 1e-6 and below 1e-3 of its baseline, and spectral Hellinger below 1e-6 (slow); the long run runs once for four metrics (slow); a long-run metric without the reference's long run raises; a diagonal linear field's spectrum is its eigenvalues sorted; the true Lorenz63 system's Lyapunov error against the same call at `t_max=20`, `dt=0.2` is below 1e-10 (slow). Unit 6: the two solve-once tests assert that `rollout_seconds` holds only the rollout solved, `forecast` or `long_run`, with a nonnegative time. | | |
| `src/neighborwatch/evaluation/` — unit 3: new. `EvaluationReference` holds the times and clean standardized states of the test view, the true system wrapped in its standardization, the solver and the stored spectrum; `Rollouts` holds the forecast, which `forecast` solves from the first clean state of each trajectory; `AbstractMetric` declares `name`, `required_model_type`, `needs_forecast` and `needs_long_run`; `evaluate_model` skips and records a metric the model cannot supply, solves the forecast once, times each metric and merges the results; the five metrics `ValidPredictionTime`, `CosineSimilarity`, `JacobianError`, `VectorFieldError` and `FlowMapJacobianError`, the last with a key set by the caller. Unit 5: `reference.py` adds `LongRunSettings`, `LongRun` (with `from_states`, which draws the sample with the key of the seed folded with `_SAMPLE_DRAW`), `ReferenceLongRun` (the true run, a disjoint baseline sample drawn with `_BASELINE_DRAW`, and the settings) and `EvaluationReference.with_long_run`, which solves the true system for `ceil(lyapunov_times / (max(lyapunovs) * dt))` steps; `rollouts.py` adds `long_run`, the model's run sampled at the same indices; `evaluate_model` solves it once when a metric needs it and raises `ValueError` when the reference has none; `distribution.py` holds `SinkhornDivergence`, `MaximumMeanDiscrepancy` and `KLDivergence`, each with a `_baseline`, and `SpectralHellinger`; `lyapunov.py` holds `LyapunovError`, whose solves take `reference.solver` with the tolerances of the stored settings. Unit 6: `evaluate.py` holds `EvaluationSettings`, a frozen dataclass read from YAML with OmegaConf, which builds each metric with `metric(name)` and gives a metric with a `key` argument the seed's key folded with the CRC-32 of its name; `evaluate_run` checks the digest of the rebuilt training view, builds the test view, the reference and its long run when a metric needs it, loads the model at the resolved step and calls `evaluate_model`, adding the attributes `step`, `run_dir`, `test_content_hash`, `test_view_digest`, `git`, `evaluated_at` and `settings`; `write_evaluation` and `read_evaluation` store and load `<run_dir>/evaluation.nc`, and `evaluation_path` refuses an existing file without `overwrite`. `__init__.py` exports the four public names. Unit 6: `evaluate_model` times each rollout that it solves into the variable `rollout_seconds` over the dimension `rollout` (`forecast`, `long_run`, or empty), and `evaluate_run` stores the time of `with_long_run` as the attribute `reference_long_run_seconds` when it builds the long run; both times include compilation. Unit 7: `collect.py` holds `collect_runs`, one row per run directory under the results directory that holds `evaluation.nc`, found recursively in sorted order, with `dataset`, `noise_level`, `method`, `tag`, `seed`, `step`, every zero-dimensional variable of the file, `train_call_seconds` (the sum over `costs`), `peak_bytes_at_end` (the largest value that is not `None`) and `run_dir`, with NaN for what a run lacks; `summarize_seeds` groups by `dataset`, `noise_level`, `method` and `tag` and gives `<scalar>_mean`, `<scalar>_std` (`ddof=1`) and `<scalar>_count` for each scalar; `__init__.py` exports both. | | |
| `configs/evaluate.yaml` — unit 6: new; `step: best`, `seed: 0`, `batch_size: 0`, the reference solver at the generation tolerances with `max_steps: 262144`, the long run of 100 Lyapunov times and 5000 samples from its second half, the ten metrics with their arguments (the MMD bandwidths 0.2, 0.5, 0.9 and 1.3 of finding F15), and the six default metrics. | | |
| `scripts/evaluate.py` — unit 6: new; a plain `argparse` script that evaluates each run directory with `evaluate_run`, refuses an existing `evaluation.nc` before evaluating unless `--overwrite`, writes the file, prints the scalars and the seconds of each metric, reports a failed run and goes on, and exits with code 1 when any run failed. | | |
| `tests/test_evaluate.py` — unit 6: new; the settings file builds each of its ten metrics under its own name and its default list is the plan's six; an unknown name raises. After a 4-step vanilla run (slow): the six default scalars are finite, the attributes hold the best step and the test view's digest, a second write raises, and the file reads back identical; a training file replaced after the run raises on the digest; `jacobian_error` alone runs with every rollout patched to fail. The last two fail when the digest check or the condition of the long run is removed. Unit 6: the slow test asserts both rollout times and `reference_long_run_seconds` for the default metrics; with `jacobian_error` alone the attribute is absent, the dimension `rollout` is empty, and the file reads back identical. | | |
| `uv.lock` — unit 7: regenerated with `uv lock`; it gains `pandas` in the dependencies of `neighborwatch` and in its requirements. | | |
| `scripts/collect.py` — unit 7: new; a plain `argparse` script that writes `runs.csv` and `seeds.csv` to `RESULTS_DIR` or to `--output` and prints the second table. | | |
| `tests/test_collect.py` — unit 7: new; three run directories written by hand, two seeds of one configuration: three rows with the values written, a directory without `evaluation.nc` left out, empty cost columns for a run without `costs`, and two summary rows with the mean, standard deviation and count written out. | | |
| `docs/architecture.md` — unit 3: the list of directories and the tree name `evaluation/`, the tree with its four modules. Unit 8: the tree drops `io.py` and names `evaluate.py` and `collect.py` in place of the analysis scripts. Unit 9: the tree names every module of `evaluation/`, `training/cost.py`, the KL divergence, `configs/evaluate.yaml` and the new test files; the two scripts are described as `argparse` scripts; a new section gives the data flow of one evaluation. | | |
| `docs/design/kl-divergence.md` — unit 4: new, a method document of status `tentative`: the estimator of dysts at commit `ee0a0e0`, the four stages, the floor in the log domain, the cost in the two sample sizes, the bounds, the four oracles and the limits. | | |
| `docs/references.bib` — unit 4: Hess et al. 2023 (ICML, PMLR 202) and the dysts repository at commit `ee0a0e0` as Gilpin 2026. | | |
| `docs/references.md` — unit 4: regenerated by `just references`. | | |
| `src/neighborwatch/metrics/__init__.py` — unit 4: exports `gaussian_mixture_kl_divergence`. | | |
| `tests/test_metrics_distances.py` — unit 4: new; two single points against the closed form `sum((a - b)**2) / (2 * variance)` within four standard errors at 20,000 samples, with a variance of 0.7; a sample against itself is 0 to 1e-12; one key gives one value and two keys two; two points far apart give the finite floored value within four standard errors. The tests failed on import before the function existed, and the first and the last fail when the variance is read as a standard deviation or the floor is dropped. | | |
| `scripts/analysis_lyapunov.py` — unit 8: deleted; it cannot read a run of the new trainer, and `scripts/evaluate.py` with the metric `lyapunov_error` replaces it. | | |
| `scripts/analysis_sinkhorn.py` — unit 8: deleted; `scripts/evaluate.py` with the metric `sinkhorn` replaces it. | | |
| `scripts/configs_analysis/` — unit 8: the directory is deleted with the two scripts that read it. | | |
| `src/neighborwatch/io.py` — unit 8: deleted; `load_model` of `experiment/experiment.py` is the one way to read a run. | | |
| `CLAUDE.md` — unit 8: *Repository facts* names `scripts/evaluate.py` with `configs/evaluate.yaml`, and `scripts/collect.py`. | | |
| `docs/papers/watch-your-neighbors.md` — unit 8: the rows of Fig. 5 and Table 11 name `scripts/evaluate.py` with the metric `lyapunov_error` and `sinkhorn`; `updated` is 2026-12-03. Unit 9: the rows of Fig. 4 and Fig. 8 name `scripts/evaluate.py` with `jacobian_error` and with the baselines of the distribution metrics, each with a question mark. | | |
| `docs/decisions/0007-evaluation.md` — unit 9: new; ADR-0007, the evaluation: decisions 10.1 to 10.6 and 10.12 of the plan, with assumption C1 stated in prose. | | |
| `docs/decisions/0003-dataset-identity.md` — unit 9: *Decision* names `lyapunov_settings`, and *History* gains the line of this branch. | | |
| `docs/decisions/0006-trainer-run-experiment.md` — unit 9: *Decision* and *Consequences* name the cost record and the deleted scripts, and *History* gains the line of this branch. | | |
| `docs/verification.md` — unit 9: rows V2 to V13, one per oracle of the metrics; row V1 is unchanged. | | |
| `docs/glossary.md` — unit 9: a row for each of the ten metrics, for the long run and for the baseline value. | | |
| `docs/coding-standards.md` — unit 9: the clean scope names `src/neighborwatch/evaluation` and `src/neighborwatch/metrics`. | | |
