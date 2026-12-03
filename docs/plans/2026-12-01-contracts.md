---
type: plan
status: executed
updated: 2026-12-01
sources:
  - "Project document claude/contracts-handoff-2026-12-01.md"
  - "Project document claude/roadmap-and-glossary-contracts-2026-11-30.md, third revision"
  - "Project document claude/neighbor-selection-reading-list-2026-12-01.md"
---

# Handoff: `contracts`

## 1. Header

**Goal.** Give every method of `neighborwatch` one model interface, one dataset identity, one neighbor table and one way to compose a loss, without changing what the submitted method computes except where section 10 names a decision.

Implement with `orchestrate-implementation`.

- **Date:** 2026-12-01. Second revision: Joon confirmed A1 to A3, and decisions 10.22 and 10.23 were added to units 5 and 6.
- **Design settled by:** Joon, in design rounds 1 to 10 of the planning chat of 2026-11-30 and 2026-12-01 in the Project "Local neighborhood-based method for training neural ordinary differential equations on chaotic time series data". Section 10 lists the decisions.
- **Repository:** `Jhko725/sandbox`.
- **Branch:** `contracts`, created from `master` at `eda16b7`.
- **Line numbers** refer to `eda16b7`. Confirm each by grep before editing. A path without a directory prefix is under `src/neighborwatch/`.
- **Reference repositories,** read-only: `Jhko725/deep_isochron` at `f762816` for the shape of `AbstractLoss` (`src/deep_isochron/training/losses.py`) and for the container rules; `google-research/swirl-dynamics` at `2371d8f` for DySLIM's `mmd`.
- **The next branch,** `runner`, replaces the trainer, the configuration and the analysis scripts. This branch keeps them running and changes them as little as the contracts force.
- A reason that this document does not give is a gap in this document. Do not fill it silently; follow section 9.

## 2. Out of scope and assumptions

### Out of scope

- The trainer, the run directory, seeds as one run seed, validation on fixed windows, resume, the Hydra groups and `scripts/evaluate.py`. They are the branch `runner`.
- `scripts/analysis_lyapunov.py`, `scripts/analysis_sinkhorn.py`, `misc.load_experiment` and `TimeSeriesDataset.downsample`, beyond the edits that keep them importable. `runner` deletes them.
- Every notebook. They stay as records of the submission and run at the tag `iclr2027-submission` (Joon, round 9).
- JacobianODE, teacher forcing, and a Jacobian matching term with estimated targets. The contracts admit them; nothing implements them.
- Patch neighbors, the covariance term and latent-space neighbors. The selection metric is a parameter with one implemented value (unit 4).
- New metrics, and any change to `metrics/` or `analysis/lyapunov.py` beyond the rename of unit 1.
- Loading checkpoints written before this branch. The model's constructor changes (unit 2), and no goldens are kept (Joon, 2026-11-30).
- One rollout length for all methods. The method files keep their segment lengths until `runner`.
- Changing what the submitted method computes in three places that rounds 5 and 6 chose to preserve: the means over time include the initial step, the MMD is a V-statistic, and its bandwidths are fixed.

### Assumptions

Joon decided the items marked *decided*. The rest are the writer's, and each is recorded with an `[unconfirmed]` marker where the documents state it.

- **A1. The existing training script keeps running after every unit.** *Decided* (2026-12-01). Each unit edits `scripts/training/train_baselines.py`, `training/base.py`, `training/vanilla.py`, `misc.py` and the method and model YAML files only as far as its contract forces. A bridge test (unit 2) runs two steps of each method on a small in-memory dataset.
- **A2. The paired displacement discrepancy with squared error is implemented** as the second kind of neighborhood discrepancy (unit 6). *Decided* (2026-12-01). The glossary defines it, stage 2 of the experiments needs it, and a second kind is what shows that the interface is exchangeable. It is method-core code that Joon has not prototyped, so the change document's *Design* names it.
- **A3. The new and rewritten modules join the clean scope** of rule R6 in the unit that writes them: `src/neighborwatch/continuous`, `models`, `data`, `neighborhood`, `losses`. *Decided* (2026-12-01). The previous handoff's A6 said a module joins in the branch that rewrites it.
- **A4. Names.** *Not confirmed.* `AbstractVectorField`, `SolverConfig`, `DatasetView`, `NeighborTable`, `SelectionSettings`, `Batch`, `Prediction`, `Loss` and the file names of sections 6.1 to 6.7 are the writer's. The three model class names are Joon's (round 2).
- **A5. `solve_ode` stays the one solve route** for true systems and for models: it takes a vector field, times, an initial state and a `SolverConfig`. *Not confirmed in this form.* Round 2 removed `solve_ode(model, ...)` with its own tolerances; a model's `predict` calls `solve_ode` with the model's own `SolverConfig`.
- **A6. A dataset file gains a content hash on load when it has none.** *Not confirmed.* The stored files under `data/take3/` predate the hash. The hash is computed from the arrays, so regenerating data is not required.
- **A7. The neighbor table stores indices into the flattened training set** and the per-center count, as NumPy arrays in an `.npz` file beside the dataset, under a directory named by the cache key. *Not confirmed.*
- **A8. R1 holds for this branch as a refactor.** *Decided* (rounds 5 and 10). Units 4, 6 and 7 rearrange `neighborhood/` and `loss_functions.py`, which are Joon's. The change document's *Design* says so for each, and Joon reviews those files line by line.

## 3. What the implementing session does

| # | Unit | Who |
|---|---|---|
| 0 | Create the branch, commit this handoff, apply the roadmap and glossary text, delete the agreed files | Orchestrator, inline |
| 1 | One vector-field base class and one route to a Jacobian | Subagent, `opus` |
| 2 | The model contract | Subagent, `opus` |
| 3 | Dataset identity | Subagent, `opus` |
| 4 | Neighbor selection and the neighbor table | Subagent, `opus` |
| 5 | The cache, the batch record and one loader | Subagent, `opus` |
| 6 | The loss: prediction, propagation, trajectory and neighborhood terms | Subagent, `opus` |
| 7 | The remaining terms, the transition check, deletion of the old classes | Subagent, `opus` |
| 8 | The documents, the full tier, then stop for Joon's review | Orchestrator, inline |

Every unit is `opus`: each one carries a contract whose meaning changes, and none is mechanical.

## 4. Before anything

- **Access.** The clone needs push access to `Jhko725/sandbox`. Fetch `master` and confirm that its tip is `eda16b7`; if it has moved, re-pin the line numbers of the unit in hand by grep and say so in the change document.
- **Save this document** from the Project to `docs/plans/2026-12-01-contracts.md` verbatim. Unit 0 commits it. Nobody edits its body afterward.
- **Environment.** `uv sync`, then `JAX_PLATFORMS=cpu`. A cloud session has 2 cores and 7 GB. `uv run just check` runs on tracked files only: `git add` a new file first.
- **Agent.** `.claude/agents/implementer.md` exists and preloads `code-conventions` and `clear-prose`.
- **Baseline at `eda16b7`,** run on 2026-12-01: `uv run pytest tests -n 2 -m "not slow" --hypothesis-profile=dev` gives `2 passed`. The test files are `tests/test_imports.py` and `tests/test_metrics_statistical.py`. Nothing is red, and there is no pinned `xfail`.
- **Data.** No data file is in git. Every test builds its data in memory from a short simulation with `generate_ode_dataset` (`data/utils.py:12`).

## 5. Rule text

These rules are applied by this branch and are not yet in the repository's documents. The briefs carry them verbatim. Unit 8 adds them to `docs/coding-standards.md`.

- **R1, new wording of its second sentence.** "Joon writes `neighborhood/` and `losses/` of `src/neighborwatch`, and every claim of the paper."
- **R10. One route to a derivative.** The Jacobian of a vector field is obtained by differentiating `vector_field`. A class does not carry a hand-written Jacobian; a hand-written one lives under `tests/` as an oracle.
- **R11. A cache names what it was computed from.** A cached array is stored with the key of its inputs and a hash of the array it was computed on. A reader that finds a different hash raises; it does not recompute silently.
- **R12. A random draw has a named key.** No function has a default PRNG key, and no key is built at import.

## 6. Units

Each unit ends with `uv run just check` clean and with its own test file passing at the `dev` profile. "Passes" below means a tail with `passed` and without `failed` or `error`; the implementer records the count in the change document.

### 6.1 Unit 1: one vector-field base class and one route to a Jacobian

**Goal.** True systems and models share one base class with an autonomous `vector_field(u)`, and every Jacobian comes from differentiating it.

**May change:** `continuous/`, `transforms/transformed.py`, `analysis/jacobian.py`, `analysis/lyapunov.py`, `data/utils.py`, `scripts/data_generation/generate_ode_data.py`, `models/neuralode.py`, `neighborhood/neighborhood.py` (the two `rhs` sites only), `loss_functions.py` (imports and the two `jacobian` calls only), `misc.py`, `tests/`. **Must not change:** what any function computes.

| Item | Symbol and file | Evidence |
|---|---|---|
| 1.1 | `AbstractODE` (`continuous/ode_base.py:8`) becomes `AbstractVectorField` with `dim` and an abstract `vector_field(u)`. The file is renamed `continuous/vector_field.py`. | `grep -rn "AbstractODE" src scripts tests` prints nothing |
| 1.2 | `rhs(t, u, args)` becomes `vector_field(u)` in `Lorenz63` and `Lorenz96` (`lorenz.py:17`, `:40`), `Chen99` and `HyperChen05` (`chen.py:17`, `:48`), `Rossler76` and `Rossler79` (`rossler.py:17`, `:49`), `TangentODE` (`tangent.py:16`), `TransformedODE` (`transformed.py:14`), `NeuralODE` (`models/neuralode.py:55`), `NeuralNeighborhoodFlow` (`neighborhood.py:241`, `:248`) | `grep -rn "\.rhs\b\|def rhs" src scripts tests` prints nothing |
| 1.3 | The diffrax call sites wrap the field: `ode_base.py:70`, `neuralode.py:72`, `neighborhood.py:284`, `lyapunov.py:28`, `:69`, `:132`, `jacobian.py:50` | the test file of this unit passes |
| 1.4 | `SolverConfig`, a static record with `solver`, `dt0`, `rtol`, `atol`, `max_steps` and `throw`, with `_infer_stepsize_controller` (`ode_base.py:33`) as its method. `solve_ode` (`ode_base.py:54`) takes it in place of four arguments. Callers: `data/utils.py:44`, `:51`, `generate_ode_data.py:52`, `misc.py:54`. | `tests/test_vector_field.py` passes |
| 1.5 | `jacobian` (`analysis/jacobian.py:14`) becomes `jacobian(field, u)` by `jax.jacfwd` of `vector_field`; the `hasattr` branch (`:22-23`) goes. The hand-written `jacobian` methods (`lorenz.py:27`, `chen.py:27`, `:59`, `rossler.py:27`, `:60`) move to `tests/oracles.py` as free functions. Callers: `loss_functions.py:66`, `:86`. | `grep -rn "def jacobian" src` prints only `analysis/jacobian.py` |

**Tests** (`tests/test_vector_field.py`):
- `jacobian(system, u)` equals the hand-written oracle for each of the six systems, at states drawn by Hypothesis.
- The vector field of a standardized Lorenz63 (`TransformedODE` with `Standardize`) equals `(f(std * u + mean)) / std`, written out in the test.
- `solve_ode` on a linear system `x' = A x` equals `expm(A t) x0` from SciPy.
- `SolverConfig` raises on the argument combinations that `_infer_stepsize_controller` rejects (`ode_base.py:47-50`).

**Decisions it depends on:** autonomous systems only; differentiation is the single route (round 2). **Run:** `uv run just test dev tests/test_vector_field.py`.

### 6.2 Unit 2: the model contract

**Goal.** A model is one of three rungs, each adding one capability, and prediction always starts from a context.

**May change:** `models/`, `loss_functions.py` and `neighborhood/neighborhood.py` (the `model.solve` call sites only), `misc.py`, `io.py`, `training/base.py` (`:78` only), `scripts/training/configs/model/`, `scripts/training/train_baselines.py`, `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 2.1 | `AbstractDynamicsModel` (`models/abstract.py:18`): abstract `dim`, `context_length`, and `predict(ts_context, context, ts_target)` that returns `[len(ts_target), dim]`. `step` (`:25`), the scan `solve` (`:39`) and the pytree state aliases (`:12-15`) are deleted. | `grep -rn "def step\|StackedModelState\|LatentState" src` prints nothing |
| 2.2 | `AbstractJacobianModel(AbstractDynamicsModel)` adds an abstract `jacobian(u)`. `AbstractVectorFieldModel(AbstractJacobianModel, AbstractVectorField)` has a `solver: SolverConfig`, implements `jacobian` through `analysis.jacobian.jacobian`, and implements `predict` by one `solve_ode` from the last context point at `ts_context[-1]` to `ts_target`. | the test file passes |
| 2.3 | `NeuralODE` (`models/neuralode.py:19`) becomes an `AbstractVectorFieldModel` with the fields `network` and `solver`, and `context_length = 1`. It no longer builds its MLP (`:41-48`), and `_diffeqsolve`, `step` and `solve` (`:60-101`) go. | `grep -n "eqx.nn.MLP" src/neighborwatch/models/neuralode.py` prints nothing |
| 2.4 | `models/build.py`: `build_mlp(dim, width, depth, activation, *, key)` and `build_neural_ode(dim, width, depth, activation, solver, *, key)`. `scripts/training/configs/model/neuralode.yaml` targets `build_neural_ode`, with the solver settings as a nested `SolverConfig`. `key` has no default (R12). | the bridge test passes |
| 2.5 | Call sites of `model.solve`: `loss_functions.py:47`, `:81`, `:119`; `neighborhood.py:320`; `misc.py:52-56`. Each becomes `model.predict(ts[:1], u[:1], ts)`. `NeuralNeighborhoodFlow` (`neighborhood.py:207`) reads the solver from `model.solver` in place of its four properties (`:225-239`) and keeps its own `solve` until unit 6. | `grep -rn "\.solve(" src scripts` prints only `neighborhood.py` |
| 2.6 | `training/base.py:78` no longer fails when `config` is `None`. `io.load_model` (`io.py:27`) is unchanged; it rebuilds through the YAML target. | the bridge test passes |

**Tests** (`tests/test_models.py`):
- A `NeuralODE` whose network is one linear layer with weight `A` predicts `expm(A t) u0`, and its `jacobian(u)` equals `A`.
- `predict` returns `[len(ts_target), dim]`, and the first target time need not be the last context time.
- Changing any context row but the last leaves a vector-field model's prediction unchanged.
- `throw=False` returns non-finite values where `throw=True` raises, on a field that blows up in finite time.

**Bridge test** (`tests/test_training_bridge.py`, marked `slow`): for each of `vanilla`, `dyslim`, `neighborhood` and `efficient_neighborhood`, build a Lorenz63 dataset of 4 trajectories and 200 points in memory, and run two steps of `VanillaTrainer` with `wandb_mode="disabled"`. The loss is finite at both steps. Later units keep this test passing.

**Decisions it depends on:** the three-rung chain, `predict` with three arguments, networks passed in, one static `SolverConfig` (rounds 2 and 3). **Run:** `uv run just test dev tests/test_models.py`, then `uv run pytest tests/test_training_bridge.py -m slow --hypothesis-profile=dev`.

### 6.3 Unit 3: dataset identity

**Goal.** A training set is fixed by a clean dataset with a content hash and by a view that names the trajectory count, the noise level, the noise seed and the coordinates.

**May change:** `data/dataset.py`, a new `data/identity.py`, `data/utils.py`, `scripts/data_generation/generate_ode_data.py`, `scripts/training/train_baselines.py`, `scripts/training/configs/data/base.yaml`, the two analysis scripts (the load lines only), `docs/datasets/` (new), `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 3.1 | `TimeSeriesDataset` (`data/dataset.py:14`) becomes a frozen dataclass of NumPy arrays (it never enters a JAX transform; rule R2). `metadata: dict` (`:24`) becomes named fields `period`, `lyapunovs`, `content_hash` and `coordinates`. | the test file passes; `check-containers` is clean |
| 3.2 | `content_hash`: SHA-256 over the bytes of `t` and `u` in C order with their shapes and dtypes. `from_hdf5` (`:94`) reads the file attribute and compares; when the attribute is missing it computes the hash (A6). `generate_ode_data.py:33` writes it into `attrs`. | the test file passes |
| 3.3 | `DatasetView` in `data/identity.py`, a frozen dataclass: `content_hash`, `num_trajectories`, `noise_level`, `noise_seed`, `coordinates` (the mean and scale per coordinate, and from which set they were computed). `view.digest()` is a short hash of those fields. | the test file passes |
| 3.4 | `load_view(train_path, view_settings)` returns the noisy standardized training set and its `DatasetView`; `apply_view(path, view)` returns another split under the same view, in a clean and a noisy form. Standardization uses the clean training statistics, then noise is added at `noise_level` times one, per coordinate. This is the order of `train_baselines.py:23-26`. | the test file passes |
| 3.5 | `add_noise` (`:66`) takes `seed` without a default. `train_baselines.py:26` passes `cfg.data.noise_seed`; `configs/data/base.yaml` gains `noise_seed: 0`. Validation data is noised under the view (`train_baselines.py:28-30`). | the bridge test passes |
| 3.6 | `split_along_time` (`:61`) is deleted. `downsample` (`:56`) stays for the analysis scripts. `# TODO: implement to_hdf5 method` (`:108`) goes. | `grep -rn "split_along_time" src scripts tests` prints nothing |
| 3.7 | `docs/datasets/lorenz63.md`: one dataset record by `docs/document-conventions.md` (origin, system and noise, files, preprocessing), for the system the exit check uses. | `uv run just check` is clean |

**Tests** (`tests/test_dataset_identity.py`):
- After standardization from clean statistics and noise at level `p`, the standard deviation of each coordinate is `sqrt(1 + p**2)` within the sampling tolerance of the dataset size; the tolerance is derived in the test from the number of points.
- The same seed gives the same array; two seeds give different arrays; the clean array is unchanged.
- The content hash is stable across a write and a load, and changes when one value changes in the last bit.
- Two views that differ in any one field have different digests.
- A file whose stored hash disagrees with its content raises.

**Decisions it depends on:** two layers; one noise realization with an explicit seed, fixed across model seeds; standardization from clean statistics; noisy validation; test data in both forms (round 3). **Run:** `uv run just test dev tests/test_dataset_identity.py`.

### 6.4 Unit 4: neighbor selection and the neighbor table

**Goal.** One function turns a training set and selection settings into a fixed-shape neighbor table.

**Method core.** This unit rewrites `neighborhood/radius_selection.py` and the selection half of `neighborhood/neighborhood.py`. The change document's *Design* says so, and names the three decisions of Joon's that change behavior: the noise estimate (10.4), the nearest-neighbor strategy (10.5) and the Theiler window (10.6).

**May change:** `neighborhood/` (new `noise.py`, `selection.py`, `table.py`; `radius_selection.py` is deleted at the end of the unit), `tests/`. **Must not change:** the loss classes, the loader's `load_batch`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 4.1 | `estimate_noise_level(u)` in `noise.py`: second differences along time, `(u[i-1] - 2 u[i] + u[i+1]) / sqrt(6)`, per trajectory and coordinate, scaled by the median absolute deviation times 1.4826, then the mean over coordinates and trajectories. It also returns the third-order estimate, from `(-u[i-1] + 3 u[i] - 3 u[i+1] + u[i+2]) / sqrt(20)`. It replaces `estimate_noise_stdev` (`radius_selection.py:12`). | the test file passes |
| 4.2 | `SelectionSettings`, a frozen dataclass: `strategy` (`"annulus"` or `"nearest"`), `inner_multiplier` (default 8, the value of `neighborhood.yaml:15`), `outer_fraction` (default 0.05, `neighborhood.yaml:18`), `max_neighbors` (default 256), `theiler_window` (default 50 steps), `metric` (`"full_state"` only). An unknown `strategy` or `metric` raises at construction. | the test file passes |
| 4.3 | Radii: the inner radius is `inner_multiplier` times the noise estimate (`find_r_min`, `radius_selection.py:35`). The outer radius is the radius at which the annulus holds `outer_fraction` of the points on average (`find_r_max`, `:59`), found from distances computed in chunks; `r_max_init` and `num_sweep` go. | the test file passes |
| 4.4 | The search: squared distances between a chunk of centers and all points, in JAX, on the device; no KD-tree (`neighborhood.py:139-148`). Points of the same trajectory within `theiler_window` steps of the center are excluded. Every point of every trajectory is a center and a candidate; the truncation of candidates by the segment length (`:142`) goes, so the table does not depend on a rollout length. The loader applies it at draw time (item 5.5). | the test file passes |
| 4.5 | `NeighborTable` in `table.py`, an `eqx.Module`: `indices [centers, max_neighbors]` into the flattened training set, `counts [centers]`, and the two radii and the noise estimates as scalars. With `"nearest"`, a row holds the nearest points at a distance of at least the inner radius and at most the outer radius. With `"annulus"`, it holds a uniform random subset of the annulus, drawn with a key that the caller passes. Unused slots hold the center's own index and are never read. | the test file passes |
| 4.6 | `build_neighbor_table(u, settings, *, key)` composes 4.1 to 4.5. `AdjacencyMatrix` (`neighborhood.py:32`) and `_build_adjacency_matrix` (`:139`) are deleted when unit 5 has moved the loader. | the test file passes |

**Tests** (`tests/test_neighbor_selection.py`):
- The noise estimate is exactly zero on a straight line, and recovers a known Gaussian noise level on a line plus noise within the sampling tolerance, derived in the test.
- On a sine sampled at 8 points per period, the second- and third-order estimates differ by more than 10%; at 100 points per period they agree within 5%.
- The table equals the result of `scipy.spatial.cKDTree.query_ball_point` followed by the same filtering, on a small Lorenz63 set. The KD-tree is the oracle and is not in the package.
- No stored neighbor lies in the same trajectory within the Theiler window, closer than the inner radius, or farther than the outer radius.
- With `"nearest"`, no unstored point in the allowed range is closer than the farthest stored one.
- `counts` equals the number of valid slots, and is `max_neighbors` wherever the allowed range holds at least that many points.

**Decisions it depends on:** 10.4 to 10.8. **Run:** `uv run just test dev tests/test_neighbor_selection.py`.

### 6.5 Unit 5: the cache, the batch record and one loader

**Goal.** The neighbor table is cached under a key of its inputs, and one loader yields one batch record for every method.

**May change:** `neighborhood/` (new `cache.py`; the loader half of `neighborhood.py`), `data/loaders.py`, `scripts/training/train_baselines.py`, `training/vanilla.py` (the lines that unpack a batch), `scripts/training/configs/method/`, `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 5.1 | `cache_key(view, settings)`: a digest of `view.digest()`, every field of `SelectionSettings` and a `SELECTOR_VERSION` constant in `selection.py`. | the test file passes |
| 5.2 | `load_or_build_table(u, view, settings, cache_dir, *, key)`: reads `cache_dir/<key>/table.npz` when it exists and its stored hash of `u` equals the hash of the array passed in; raises when the hash differs (R11); otherwise builds, writes and returns. It replaces the cache path of `NeighborhoodSegmentLoader` (`neighborhood.py:113-127`) and `save_loader_cache` (`:150-157`), which nothing calls. | the test file passes |
| 5.3 | `validation_table(u_validation, training_table, settings, *, key)` builds a table for another split with the training table's radii and noise estimate. | the test file passes |
| 5.4 | `Batch` in `data/loaders.py`, an `eqx.Module`: `ts [batch, time]`, `centers [batch, time, dim]`, `neighbors [batch, time, K, dim]` or `None`, `valid [batch]`. | `check-containers` is clean |
| 5.5 | `SegmentLoader` (`data/loaders.py:141`) takes an optional `NeighborTable` and `num_neighbors`, and `load_batch` (`:219`) returns a `Batch`. A stored neighbor is eligible when its trajectory has enough later points for the neighbor rollout, which is what the truncation at `neighborhood.py:142` ensured (10.22). The loader computes the eligibility array `[centers, max_neighbors]` once at construction from the neighbor rollout length; the array is not cached. A center is valid when it has at least `num_neighbors` eligible neighbors. A draw gives each slot a uniform random score, sets the score of an ineligible or unused slot to minus infinity, and takes the `num_neighbors` slots with the highest scores, so the drawn neighbors are distinct and eligible and the shape is fixed. The loader state holds the batching state and a key; `init(key)` takes the key (`neighborhood.py:167` built it as `jax.random.key(0)`). `aux_data` and `get_auxdata` (`:188`) go. | the test file passes |
| 5.6 | `NeighborhoodSegmentLoader` (`neighborhood.py:81`) and `sample_neighbor_inds` (`:38`) are deleted, with the default key built at import (`:44`), the draws with replacement (`:57-62`), and the fallback for too few neighbors (`:55`, `:72-76`). The batch-splitting rule of the efficient method (`:101-104`: the batch size divided by `num_neighbors`, and one neighbor fewer) leaves the code and is written out in `efficient_neighborhood.yaml` as `batch_size: 64` and `num_neighbors: 31`, so that the method uses as many points per step as before. | `grep -rn "NeighborhoodSegmentLoader\|sample_neighbor_inds\|AdjacencyMatrix" src scripts tests` prints nothing |
| 5.7 | `train_baselines.py:32-34` builds the table for the two neighborhood methods and passes a key from `cfg.model.key`. The four method files keep their loader settings; `r_min_kwargs` and `r_max_kwargs` (`neighborhood.yaml:14-19`) become a `selection` block. The old loss classes read `Batch` fields in place of tuples (`loss_functions.py:43`, `:77`, `:113`; `neighborhood.py:346`, `:420`). | the bridge test passes |

**Tests** (`tests/test_neighbor_cache.py`):
- Changing any one field of the view or of the settings, or the selector version, changes the key.
- A second call with the same inputs returns an equal table and does not rebuild; the test counts calls of `build_neighbor_table` through a wrapper passed in.
- A cache whose stored hash disagrees with the array raises.
- The validation table carries the training radii.
- Two loaders with the same key give the same batches; two keys give different neighbors for the same centers.
- A center with fewer eligible neighbors than `num_neighbors` has `valid == False`, and every drawn neighbor of a valid center is one of its stored neighbors, with no repeat.
- No drawn neighbor starts within the neighbor rollout length of the end of its trajectory.
- Over many draws for one center, every eligible stored neighbor is drawn, and the frequencies agree with a uniform draw within the sampling tolerance derived in the test.

**Addition to the bridge test:** for `efficient_neighborhood`, the number of centers times `num_neighbors + 1` equals the batch size of `vanilla` (10.23).

**Decisions it depends on:** 10.7 to 10.10. **Run:** `uv run just test dev tests/test_neighbor_cache.py`, then the bridge test.

### 6.6 Unit 6: the loss

**Goal.** A loss is a set of named weighted terms over one shared prediction, and the propagation of neighbors is a choice separate from the discrepancy.

**Method core.** This unit moves the content of `NeighborhoodMSELoss` and `NeuralNeighborhoodFlow` into `losses/`. The change document's *Design* says so. The MMD discrepancy, the propagation and the masked mean compute what they computed at `eda16b7`.

**May change:** a new `losses/` (`loss.py`, `terms.py`, `discrepancies.py`, `propagation.py`), `tests/`. **Must not change:** `loss_functions.py`, the loss classes in `neighborhood.py`, `metrics/measure_distances.py`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 6.1 | `Prediction` in `loss.py`, an `eqx.Module`: `centers [batch, time, dim]`, `neighbors [batch, time_neighbors, K, dim]` or `None`, and `neighbors_exact` of the same shape or `None`. `rollout(model, batch, propagation, neighbor_rollout_length, *, exact_neighbors)` builds it once: centers by `model.predict`, neighbors by the chosen propagation, and `neighbors_exact` by the exact neighbor solve only when a term asks for it. When the propagation is `exact`, `neighbors_exact` is the same array as `neighbors`, so the neighbors are solved once (10.23); the old classes solved them twice in that case (`neighborhood.py:316-321` and `:435-438`). | the test file passes |
| 6.2 | `propagation.py`: `second_order`, `first_order` and `exact` as three functions with one signature, `(model, ts, center0, neighbors0) -> (centers, neighbors)`. The first two carry the content of `NeuralNeighborhoodFlow.rhs` (`neighborhood.py:241-270`) and need an `AbstractVectorFieldModel`; `exact` carries `:316-321`. A registry maps the three names to them, and an unknown name raises. | the test file passes |
| 6.3 | `discrepancies.py`: `AbstractNeighborhoodDiscrepancy` with `__call__(predicted_neighbors, observed_neighbors, predicted_center, observed_center) -> scalar`, each argument at one time step. `MMDDiscrepancy(bandwidth)` calls `maximum_mean_discrepancy` on the neighbor positions and ignores the centers, as `neighborhood.py:379-381` does. `PairedDisplacementDiscrepancy` is the mean squared difference of paired displacements (A2). | the test file passes |
| 6.4 | `terms.py`: `AbstractTerm` with `__call__(prediction, batch) -> scalar` and the declarations `needs_neighbors: bool` and `required_model_type` (a model class). `TrajectoryTerm(include_neighbors=False)` is the mean squared error of the centers (`neighborhood.py:371`), and with `include_neighbors` also of every neighbor solved exactly, as `:434-453` computes; it then declares `needs_exact_neighbors` and reads `prediction.neighbors_exact`. `NeighborhoodTerm(discrepancy)` is the mean over time and the masked mean over centers of the discrepancy (`:375-383`). | the test file passes |
| 6.5 | `Loss(terms, default_weights, propagation, neighbor_rollout_length)`, where `terms` and `default_weights` are mappings with the same keys (checked at construction). `Loss.terms(model, batch) -> (values, aux)` and `__call__(model, batch, weights=None) -> (total, values | aux)`, the shape of `deep_isochron`'s `AbstractLoss`. `Loss.check(model, loader)` raises, naming the term, when a term needs neighbors that the loader does not yield or a model rung that the model lacks. | the test file passes |

**Tests** (`tests/test_losses.py`):
- Each discrepancy is zero when the predicted and observed arguments are equal.
- The total equals the sum of weight times value over the terms, for weights drawn by Hypothesis.
- With a linear `NeuralODE` and data equal to the exact solution plus a constant vector `c`, the trajectory term equals `mean(c**2)` times `(T - 1) / T`, written out in the test: the initial step contributes zero and is counted in the mean (10.14).
- For a quadratic vector field, `second_order` equals `exact` to rounding; for a smooth nonlinear field, the error of `first_order` against `exact` falls by a factor near 4 and that of `second_order` by a factor near 8 when the displacement is halved.
- With the propagation `exact` and a trajectory term that includes neighbors, `prediction.neighbors_exact` is `prediction.neighbors`; with `second_order` the two differ, and `neighbors_exact` is `None` when no term asks for it.
- `Loss.check` raises for a neighborhood term with a loader that has no table, and for a propagation by variational equations with a model that is not an `AbstractVectorFieldModel`.

**Decisions it depends on:** 10.11 to 10.16. **Run:** `uv run just test dev tests/test_losses.py`.

### 6.7 Unit 7: the remaining terms, the transition check, deletion

**Goal.** Every method is a configuration of `Loss`, and the old loss classes are gone.

**Method core,** as unit 6.

**May change:** `losses/terms.py`, `loss_functions.py` (deleted), `neighborhood/neighborhood.py` (deleted at the end), `training/base.py` and `training/vanilla.py` (the loss call and its type only), `scripts/training/configs/method/`, `scripts/training/train_baselines.py`, `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 7.1 | `UnconditionalRegularization(bandwidth)`: per time step, the MMD between the predicted centers of the batch and the observed initial states (`loss_functions.py:125-130`). `ConditionalRegularization(bandwidth)`: between predicted and observed centers at the same time (`:132-137`). | the test file passes |
| 7.2 | `JacobianMatchingTerm(targets)`, where `targets` maps states to Jacobians; `true_system_targets(system)` is the one provider. It carries `loss_functions.py:84-88`, evaluated at the first state of each segment, and requires an `AbstractJacobianModel`. | the test file passes |
| 7.3 | **Transition check.** Before any deletion, a script under the scratch directory builds one fixed batch and evaluates each old class and its new configuration: `MSELoss`, `DySLIMLoss` (weights 1 and 100), `JacobianMatchingMSE`, `NeighborhoodMSELoss` at `taylor_order` 2, 1 and `None`, `EfficientNeighborhoodMSELoss`. The orchestrator pastes the totals and term values into the change document's *Tests*. They agree to a relative 1e-10. The script is not committed. | the pasted table |
| 7.4 | The method files target `Loss`: `vanilla` (trajectory), `dyslim` (trajectory, unconditional at 1, conditional at 100), `neighborhood` (trajectory, neighborhood at the file's weight, `second_order`), `efficient_neighborhood` (the same with `include_neighbors`). `training/vanilla.py:50`, `:72` and `:86` call `loss(model, batch)`. | the bridge test passes |
| 7.5 | `loss_functions.py` and `neighborhood/neighborhood.py` are deleted. | `grep -rn "loss_functions\|NeighborhoodMSELoss\|NeuralNeighborhoodFlow\|DySLIMLoss\|JacobianMatchingMSE" src scripts tests` prints nothing |

**Tests** (added to `tests/test_losses.py`):
- Both DySLIM terms are zero when prediction and data coincide and the batch is the same at every time.
- The Jacobian matching term is zero when the true system, wrapped as a model, is passed with its own targets, and equals `mean((A - B)**2)` for two linear fields `A` and `B`, written out in the test.

**Decisions it depends on:** 10.12, 10.17, 10.18. **Run:** `uv run just test dev tests/test_losses.py`, then the bridge test.

## 7. Baseline

At `eda16b7` the fast tier is `2 passed` (section 4). Nothing is red. The three loss histories that `prune-and-fold` recorded are in `docs/verification.md`; this branch changes the batch stream (unit 5 draws neighbors without replacement and from a table), so they are not expected to match and are not compared.

## 8. The documents unit

Before it, the full tier runs once: `uv run just test`, then `uv run just test-slow`, and `uv run just check`. Their counts go into the change document.

The orchestrator writes:

- `docs/changes/2026-12-01-contracts.md` by `docs/document-conventions.md` § Change documents: *Summary*, *Design* (the decisions of section 10 that are not ADRs, the three method-core units by name, and A1 to A7 with their markers), *Tests*, *Open issues*, *Review notes*.
- ADR-0002 to ADR-0005 (section 10).
- `docs/coding-standards.md`: the new wording of R1, rules R10 to R12, and the clean scope.
- `docs/architecture.md` and `docs/index.md` for every module added, moved or removed.
- `docs/findings.md`, each `[unconfirmed]`:
  - DySLIM's paper states an unbiased MMD estimator while its code at `2371d8f` (`measure_distances.py:93`) and ours take a plain mean over all pairs.
  - The analysis scripts add noise and then standardize (`analysis_lyapunov.py:18-23`), while training standardizes and then adds noise (`train_baselines.py:23-26`).
  - The three preserved behaviors of round 5.
  - From about 12 dimensions the nearest neighbor of a point lies at 30% to 60% of the distance between random points, on simulations at the repository's data shape; `find_r_max` at `r_max_init: 1.5` may raise on the stored 18-dimensional data, which stage 1 checks.
- `docs/roadmap.md`: the units of this branch appended to *Done*.
- A skill proposal, if a correction recurred.

## 9. Gates

The orchestrator stops for Joon after unit 3, after unit 5, and after unit 8. Units 4, 6 and 7 are method-core rearrangements: each of their briefs says that a behavior not named in section 10 must not change, and a subagent that finds it must change one stops and reports. The review and the merge are Joon's.

## 10. Decisions and where they are recorded

| # | Decision | Reason | Recorded in |
|---|---|---|---|
| 10.1 | Three model rungs: `AbstractDynamicsModel` (prediction from a context), `AbstractJacobianModel`, `AbstractVectorFieldModel`. `predict(ts_context, context, ts_target)`. No rung for discrete-time models. | JacobianODE outputs a Jacobian and reads 15 context points; a Neural ODE reads one. The three-argument form keeps the target times the same for every model. | **ADR-0002** (new) |
| 10.2 | One base class for true systems and models, autonomous only; the Jacobian by differentiation only; one static `SolverConfig`; networks passed in through `build_*`. | One route to each result; hand-written Jacobians become oracles. | ADR-0002 |
| 10.3 | A clean dataset with a content hash, and a view with trajectory count, noise level, noise seed and coordinates. One noise realization per dataset, fixed across model seeds. Standardization from clean training statistics. Noisy validation. Test data in both forms. | A real dataset has one noise realization; clean statistics keep the meaning of the noise level. | **ADR-0003** (new) |
| 10.4 | The noise level is estimated by second differences with a MAD scale; the third-order estimate is stored as a check. | No smoothing parameter; recovers 1% and 10% noise on Lorenz63 to within 3% (reading list, section 8). | **ADR-0004** (new) |
| 10.5 | Two selection strategies until the exit check: the annulus, and the nearest neighbors outside the inner radius up to the annulus's outer radius. The loser is deleted. | The nearest strategy gives a fixed count per center; on Lorenz63 it matched the annulus in a training-free check. One training comparison decides. | ADR-0004 |
| 10.6 | A Theiler window of half a period (50 steps). The inner radius stays 8 times the noise estimate. | Temporal neighbors carry no information on the Jacobian (F8); the configured multiplier held up in the check. | ADR-0004 |
| 10.7 | A fixed-shape neighbor table with per-center counts, 256 stored neighbors by default, independent of the rollout length. | Memory: 256 against about 2000 indices per center. Fit error stopped improving near 256. | ADR-0004 |
| 10.8 | One search route: chunked brute-force distances in JAX. | Its cost does not grow with dimension; the KD-tree wins only below about 12 dimensions. | ADR-0004 |
| 10.9 | The cache key is the view's digest, the selection settings and a selector version; the content includes the radii, the noise estimates and a hash of the noisy array. Validation gets its own table with the training radii. | F7: the old cache was never written and had no key. | ADR-0004 |
| 10.10 | Neighbor draws follow a key passed in; no default keys. Per-center validity only. The selection metric is a parameter with only the full state implemented. | Seeds must vary the draws; a masked MMD needs weights that nothing uses yet; patch neighbors have no loss yet. | ADR-0004; R12 |
| 10.11 | One `Loss` of named weighted terms; a method is a configuration. Weights are passed in at the call, with defaults on the loss. | Four copies of the trajectory loss; the trainer of `runner` passes weights from a schedule. | **ADR-0005** (new) |
| 10.12 | One shared prediction per batch; terms are pure functions of it and the batch. Terms declare their needs, and a check runs before training. | One solve of the centers; a missing piece fails with the term's name. | ADR-0005 |
| 10.13 | Neighbor propagation is a named choice of three, separate from the discrepancy. | Any discrepancy with any propagation (stage 2). | ADR-0005 |
| 10.14 | Preserved: the initial step in the means over time, the V-statistic MMD, the fixed bandwidths. | Changing any of them shifts every number and is a method decision. | *Design*; findings |
| 10.15 | A discrepancy receives positions and centers; the MMD discrepancy stays on positions. | Moving it to displacements would change the submitted method. | *Design* |
| 10.16 | A common rollout length and a neighbor rollout length. | The neighbor rollout sets how far a displacement spreads. | *Design* |
| 10.17 | `EfficientNeighborhoodMSELoss` becomes `include_neighbors` on the trajectory term. | It differs from the plain class by that one term. | *Design* |
| 10.18 | DySLIM is two terms, named unconditional and conditional regularization after its paper; the estimator matches the authors' code. | The baseline matches something citable. | *Design*; glossary |
| 10.19 | The Jacobian oracle is a Jacobian matching term with a target provider; estimated targets are deferred. | Joon deferred the estimated-Jacobian baseline. | *Design*; roadmap open topics |
| 10.20 | The branch is split: `contracts` is the library, `runner` follows. Five ADRs in all; ADR-0006 belongs to `runner`. | One review per reviewable size. | roadmap |
| 10.21 | No goldens; a transition check on one fixed batch, reported and not kept. | Goldens would pin behavior that the next branch changes. | *Tests* |
| 10.22 | A neighbor's future is checked when it is drawn, not when the table is built. | The table then serves every rollout length; about 1% of stored neighbors are ineligible at an 11-step rollout of 1000-point trajectories. Rejected: truncating at build (a table per rollout length) and reserving a fixed future (wrong once a rollout exceeds it). | ADR-0004 |
| 10.23 | The efficient method is two explicit numbers in its method file (64 centers, 31 neighbors), a parity test against Vanilla's batch size, and one shared exact neighbor solve. | The old rule was arithmetic inside the loader; no custom batching is needed. | *Design* |

ADR-0002 to ADR-0005 meet the three-part test: each is hard to reverse once checkpoints and caches exist, each surprises without its context, and each came from a trade-off that the rounds weighed. The rest go into the change document's *Design*.
