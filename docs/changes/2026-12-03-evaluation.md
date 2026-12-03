---
type: change
status: in-progress
updated: 2026-12-03
sources:
  - "../plans/2026-12-03-evaluation.md"
---

# Change: `evaluation`

## Summary

The branch gives `neighborwatch` one evaluation of a trained run: ten metrics under one
contract, computed against the clean test set in the training coordinates, stored as
one netCDF file in the run directory and collected into one table over runs and seeds.
It also records what a run costs in time and memory. It implements units 0 to 9 of the
plan [`2026-12-03-evaluation.md`](../plans/2026-12-03-evaluation.md). The work is under
way, and this section is completed in unit 9.

## Design

The decisions of the branch are in section 10 of the plan. This section is written in
unit 9, with the decisions and the deviations of each unit.

**Unit 0, the evidence of finding F22.** The plan cites
`scripts/analysis_sinkhorn.py:46-47` and `scripts/analysis_lyapunov.py:39`. At
`4ac94f5` the two reads of the noisy test states are at `:52` and `:42`, and the row
cites those lines.

## Bugs fixed

None so far.

## Tests

The baseline at `3f4d15f`, which differs from `4ac94f5` by the plan and its line in the
index, run by the session of unit 0 on 2026-12-03 on the CPU: `uv run just test` gives
`159 passed`, `uv run just test-slow` gives `9 passed`, and `uv run just check` passes.
Nothing is red and no `xfail` is pinned. The counts of each unit are added as it lands.

## Open issues

The open issues of the change document of `runner` stand.

- **Two sentences still count the old steps of the branch.** Section 11 of the plan
  renumbers Joon's closing steps of this branch from 4 and 5 to 1 and 2, and says that
  every section it does not name is unchanged. `docs/roadmap.md`, *Open topics*, still
  reads "step 5 of branch 5", and row V1 of `docs/verification.md` still reads "step
  4". Both are left for Joon. [unconfirmed]

## Review notes

### Round 1: from `4ac94f5`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-03-evaluation.md` — this document, opened in unit 0. | | |
| `docs/plans/2026-12-03-evaluation.md` — the handoff, saved from the Project; its frontmatter status is `planned`. | | |
| `docs/index.md` — lists the plan and this document; the change document of `runner` is `merged`. Unit 4: the table of design documents, with `design/kl-divergence.md`. | | |
| `docs/changes/2026-12-02-runner.md` — status `merged`. | | |
| `docs/roadmap.md` — unit 0: the text of section 11 of the plan. `runner` is merged, `evaluation` is current with its ten units and Joon's two closing steps, and stage 3 gains the benchmark of one training step. | | |
| `docs/findings.md` — unit 0: rows F20 (`valid_prediction_time` against the paper's definition), F21 (`power_spectrum1d` does not standardize) and F22 (the analysis scripts read noisy test states), each marked as unconfirmed. | | |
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
| `docs/architecture.md` — unit 3: the list of directories and the tree name `evaluation/`, the tree with its four modules. Unit 8: the tree drops `io.py` and names `evaluate.py` and `collect.py` in place of the analysis scripts. | | |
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
| `docs/papers/watch-your-neighbors.md` — unit 8: the rows of Fig. 5 and Table 11 name `scripts/evaluate.py` with the metric `lyapunov_error` and `sinkhorn`; `updated` is 2026-12-03. | | |
