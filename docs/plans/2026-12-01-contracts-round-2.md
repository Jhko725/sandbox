---
type: plan
status: executed
updated: 2026-12-01
sources:
  - "Project document claude/contracts-round-2-handoff-2026-12-01.md"
  - "2026-12-01-contracts.md"
  - "../changes/2026-12-01-contracts.md, Review notes, Round 1"
---

# Handoff: `contracts`, round 2

## 1. Header

**Goal.** Apply Joon's review of round 1 of `contracts`: one solve route, the variational equations as a vector field, the dataset as the raw file with a view that owns every transform, a simpler neighbor selection, and a smaller loss interface.

Implement with `orchestrate-implementation`.

- **Date:** 2026-12-01.
- **Design settled by:** Joon, in his review commit `7d79038` (the *Thoughts* and *Modifications* cells of Round 1 in `docs/changes/2026-12-01-contracts.md`) and in the chat of 2026-12-01 that followed it in the Project "Local neighborhood-based method for training neural ordinary differential equations on chaotic time series data": an assessment of his review, then three rounds of questions. Section 10 lists the decisions.
- **Repository:** `Jhko725/sandbox`.
- **Branch:** `contracts`. The planning session committed this plan on top of Joon's review commit `7d79038`, in a commit that touches documents only. The branch is not merged; `master` is at `eda16b7`.
- **Line numbers** refer to `7d79038`. Confirm each by grep before editing. A path without a directory prefix is under `src/neighborwatch/`.
- **The first plan** of the branch is `docs/plans/2026-12-01-contracts.md`. Its decisions stand unless section 10 of this document changes them.
- **This document is self-contained.** The implementing session needs no file outside the repository: the bibliography entries that it adds are written out in section 11.
- A reason that this document does not give is a gap in this document. Do not fill it silently; stop and ask Joon.

## 2. Out of scope and assumptions

### Out of scope

- `data/loaders.py` beyond item 5.5. A clearer loader is designed in the handoff of `runner`, which rewrites the trainer that drives it (Joon, round 1 of the questions).
- `misc.load_experiment`, and the two analysis scripts beyond items 1.3 and 5.7. `runner` deletes them.
- The trainer, the Hydra groups and the run directory. They are `runner`.
- `build_mlp` against `build_neural_ode`. Joon reassesses after the branch `baselines`.
- `losses/prediction.py` and `losses/discrepancies.py` beyond the renames of unit 3. Joon confirmed them "for now".
- The choice between the strategies `annulus` and `nearest`, the bandwidths of the MMD, and the initial step in the means over time. They are decided by experiments (roadmap, branch 4 step 7 and stage 2).
- Regenerating the stored data. Joon does it on his machine after the merge (decision 10.20).
- The notebooks.

### Assumptions

Joon decided every item of section 10. The items below are the writer's. Each is marked `[unconfirmed]` where the documents of the round state it.

- **B1. The file name of this plan** is `docs/plans/2026-12-01-contracts-round-2.md`, by the pattern `plans/<YYYY-MM-DD>-<branch>[-<suffix>].md` of `docs/document-conventions.md`.
- **B2. The change document of the branch continues.** `docs/changes/2026-12-01-contracts.md` returns to `in-progress`, and the work opens ``### Round 2: from `7d79038` ``. Round 1 is closed, and its rows are not edited.
- **B3. One hash helper.** `utils/hashing.py` gets `hash_arrays(*arrays) -> str`, the SHA-256 over dtype, shape and C-order bytes of each array. `hash_trajectories` (`data/dataset.py:14`), `_hash_array` (`neighborhood/cache.py:71`) and `Standardization.compute` use it. The content hash of a dataset must not change value: `hash_arrays(t, u)` equals `hash_trajectories(t, u)` of today, which a test pins on one array.
- **B4. `TimeSeriesDataset.downsample` stays** (`data/dataset.py:134`), because the two analysis scripts call it before they build a view.
- **B5. The analysis scripts keep a literal noise seed of 0,** which unit 3 of round 1 wrote out from the old default.
- **B6. `solve_ode` passes `ts` to `SolverConfig.stepsize_controller`** (`continuous/vector_field.py:169` passes `None`). A configuration with `dt0`, `rtol` and `atol` all `None` then steps to the times `ts`, as the old neighborhood flow did, where today it raises. No configuration in the repository has that combination.
- **B7. `load_or_build_table` and `validation_table` move to `neighborhood/selection.py`,** and `neighborhood/cache.py` is deleted. Joon asked for the functions of `cache.py` to become methods of the relevant class; the two that compose a build with a read or a search stay functions, beside the functions they call.
- **B8. `ode_term` stays public** in `continuous/vector_field.py`, although `solve_ode` is its only caller after unit 2.
- **B9. A model requirement for each evolution method** is a private function of `losses/evolution.py` that `Loss.check` reads. Joon asked for the dispatch in the function body and for no registry.
- **B10. `transforms/` joins the clean scope** in unit 4, by assumption A3 of the first plan: unit 4 rewrites `transforms/bijections.py`.
- **B11. The orchestrator stops for Joon once,** after the documents unit, as he asked for round 1 on 2026-12-01 ("I'll review them in one go"). A decision that is his stops it at once.
- **B12. Roadmap.** The section *Branch 3* of `docs/roadmap.md` gains the units of this round as a second table, and the finished units are appended to *Done*.
- **B13. The bibliography keys** of section 11 are the writer's, in the form of the existing keys of `docs/references.bib`.

## 3. What the implementing session does

| # | Unit | Who |
|---|---|---|
| 0 | The glossary row, the findings, the roadmap and the bibliography; citations in the docstrings of the six systems. The planning session has done items 0.1 and 0.2 | Orchestrator, inline |
| 1 | One solve route: `continuous/solve.py`, `solve_ode_batch`, and `context_length` fixed on the vector-field rung | Subagent, `opus` |
| 2 | The variational equations as a vector field; the Lyapunov code on `solve_ode` | Subagent, `opus` |
| 3 | The loss interface: `evolve_neighborhood`, defaults on `AbstractTerm`, `JacobianMatchingTerm(system)` | Subagent, `opus` |
| 4 | `Standardization`, `TimeSeriesDataset.to_hdf5`, one hash helper, one Lorenz63 helper for the tests | Subagent, `opus` |
| 5 | The dataset as the raw file and `DatasetView` as the owner of every transform; the loader takes arrays | Subagent, `opus` |
| 6 | The generation script writes a `TimeSeriesDataset` | Subagent, `opus` |
| 7 | Neighbor selection without module constants and without its own chunking | Subagent, `opus` |
| 8 | Table input and output as methods; the cache key with the PRNG key | Subagent, `opus` |
| 9 | The documents, the full tier, then stop for Joon's review | Orchestrator, inline |

Every subagent unit is `opus`: each changes a contract or rewrites method-core code.

## 4. Before anything

- **Access.** The clone needs push access to `Jhko725/sandbox`. Check out `contracts` and confirm that `git log --oneline -2` shows the planning session's commit, "Plan round 2 of contracts", directly above `7d79038`. If other commits are there, read them, re-pin the line numbers of the unit in hand by grep, and say so in the change document.
- **This document is already committed** as `docs/plans/2026-12-01-contracts-round-2.md`, with items 0.1 and 0.2 of unit 0. Nobody edits its body. Its frontmatter status is `planned` until the documents unit.
- **Environment.** `uv sync`. In a cloud session set `JAX_PLATFORMS=cpu`; it has 2 cores and 7 GB. `uv run just check` runs on tracked files only: `git add` a new file first. A shallow clone hides the review commits from `check_changes.py`: run `git fetch --depth=60 origin master contracts` before the first check.
- **Agent.** `.claude/agents/implementer.md` exists and preloads `code-conventions` and `clear-prose`. A Claude Code session started inside the repository registers it as an agent type. A session that attaches the repository after it started does not; in round 1 each unit then ran as `general-purpose` on `opus` with that file as its first read.
- **Skills.** `orchestrate-implementation`, `code-conventions` and `clear-prose` are Joon's account skills. A session that does not list them says so to Joon before unit 1, because a missing skill is skipped without an error.
- **Baseline at `7d79038`,** run on 2026-12-01: `uv run pytest tests -n 2 -m "not slow" --hypothesis-profile=dev` gives `66 passed`; `uv run pytest tests/test_training_bridge.py -m slow --hypothesis-profile=dev` gives `4 passed, 1 deselected`; `uv run just check` exits 0. Nothing is red, and there is no pinned `xfail`.
- **Data.** No data file is in git. Every test builds its data in memory.
- **Lessons of round 1 that every brief carries.**
  - A rename or a signature change forces edits in files that the unit's list does not name. Such an edit is allowed when the file only then imports and computes the same thing; the implementer lists each line under *Deviations*.
  - ty rejects a `ClassVar` that overrides an equinox `AbstractVar`, and reads an equinox constructor as returning `Module`. Round 1 answered the second with `typing.cast` and a one-line comment, never with a `ty: ignore`.
  - Under the jaxtyping import hook, annotate with class names and not with `Self`.
  - `check-docs` fails when `docs/architecture.md` does not name a new package directory. No unit of this round adds one.
  - A grep given as evidence can match an unrelated name. Each grep below was read against the tree at `7d79038`.

## 5. Rule text

These rules are applied by this round and are not yet in the repository's documents. The briefs carry them verbatim. Unit 9 puts them into `docs/coding-standards.md`, `CLAUDE.md` and `.claude/agents/implementer.md`.

- **R1, new wording of its second sentence.** "Joon writes `neighborhood/` and `losses/` of `src/neighborwatch`, and `continuous/variational.py`, and every claim of the paper."
- **R2, one sentence added at its end.** "A frozen dataclass may hold an `eqx.Module` whose leaves are NumPy arrays."

Rules R10 to R12 are in `docs/coding-standards.md` since round 1.

## 6. Units

Each unit ends with `uv run just check` exiting 0 and with its own test file passing at the `dev` profile. "Passes" means a tail with `passed` and without `failed` or `error`; the implementer records the count. Each unit also keeps the fast tier and the bridge test passing, and adds its rows to Round 2 of the change document.

### 6.0 Unit 0: open the round (orchestrator, inline)

| Item | What | Evidence |
|---|---|---|
| 0.1 | Done by the planning session: this handoff is committed as `docs/plans/2026-12-01-contracts-round-2.md` and listed in `docs/index.md`. | `uv run just check` exits 0 |
| 0.2 | Done by the planning session: `docs/changes/2026-12-01-contracts.md` has the status `in-progress`, its `sources` name this plan, and ``### Round 2: from `7d79038` `` is open under *Review notes* (B2). | `uv run just check` exits 0 |
| 0.3 | `docs/glossary.md` gains the row **neighborhood evolution**: "The way the center and its neighbors are advanced over the neighbor rollout: by the second-order variational equations, by the variational equations at first order, or by the exact neighbor solve." Code name: `evolve_neighborhood` in `losses/evolution.py` (from unit 3). Avoid: "propagation", "propagator", "neighbor solve". | the row is in the table |
| 0.4 | `docs/findings.md`: rows F11 and F12 are added with the text of the first plan's table (`docs/plans/2026-11-30-conventions.md:208-209`), and the sentence that says the numbers are left free is removed. F16's second sentence becomes: "The submission's runs on the 18-dimensional data passed `r_max_init=6.0` on the command line (Joon's lab note, 2026-12-01); no configuration file records it." Its marker goes, since Joon supplied the fact. A new row F17: "On Lorenz63 at a step of 0.01 and a true noise level of 0.01, the second-order noise estimate reads 0.0105 and the third-order estimate 0.0098; the inner radius is 8 times the second-order estimate." Evidence: the fixture of `tests/test_neighbor_selection.py`, unit 4 of round 1. State: open; the second-order estimate is kept (decision 10.19). F15 gains the note that Joon expects to revise the bandwidths and the initial step. | `uv run just check` exits 0 |
| 0.5 | `docs/roadmap.md`: the second table of B12; stage 2 gains the item "Revise the fixed bandwidths of the MMD discrepancy, and decide whether the initial step stays in the means over time (finding F15)", needing stage 1. | `uv run just check` exits 0 |
| 0.6 | `docs/references.bib` gains the nine entries of section 11, as written there, and the author of the existing entry `diks1996estimating` becomes `Diks, C.`, as the registry has it. `uv run just references` regenerates `docs/references.md`. | `uv run just check` exits 0 |
| 0.7 | The class docstrings cite their system by the key of section 11, in the citation form that `check_references.py` reads: `Lorenz63` cites `lorenz1963deterministic` and `Lorenz96` cites `lorenz1996predictability` (`continuous/lorenz.py`); `Chen99` cites `chen1999yet` and `HyperChen05` cites `li2005generating` (`continuous/chen.py`); `Rossler76` cites `rossler1976equation` and `Rossler79` cites `rossler1979equation` (`continuous/rossler.py`). | `uv run just check` exits 0 |

### 6.1 Unit 1: one solve route

**Goal.** The solver settings and both solve functions live in one module, every batched solve uses one helper, and a vector-field model cannot be given a context length.

**May change:** `continuous/`, `data/utils.py`, `misc.py`, `analysis/lyapunov.py` (the function that item 1.3 moves in, only), `models/abstract.py`, `models/neuralode.py`, `scripts/analysis_lyapunov.py` and `scripts/analysis_sinkhorn.py` (the import and the call of items 1.3 and 1.4), `tests/`. **Must not change:** `losses/`, `neighborhood/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 1.1 | `SolverConfig` (`continuous/vector_field.py:71`) and `solve_ode` (`:142`) move to a new `continuous/solve.py`. `vector_field.py` keeps `AbstractVectorField` (`:13`) and `ode_term` (`:44`). `continuous/__init__.py` exports the same names. `solve_ode` passes `ts` to `stepsize_controller` (B6). | `grep -rn "^class SolverConfig\|^def solve_ode" src` prints only lines of `continuous/solve.py` |
| 1.2 | `solve_ode_batch(field, ts, u0s, config, *, batch_size)` in `solve.py`: `jax.lax.map` of `solve_ode` over the initial states. `batch_size` has no default and follows `jax.lax.map`: `None` solves one trajectory at a time, `0` is a plain `vmap`, and a positive number solves in batches. `generate_ode_dataset` (`data/utils.py:13`) calls it in place of its inner `solve_batch` (`:51-57`). | the test file passes |
| 1.3 | `calculate_lyapunov` (`misc.py:41-47`) moves to `analysis/lyapunov.py` and uses `jax.lax.map` in place of `ott.utils.batched_vmap`. `scripts/analysis_lyapunov.py:8` imports it from there. | `grep -rn "batched_vmap" src scripts tests` prints nothing |
| 1.4 | `solve_batch` (`misc.py:50-55`) becomes `predict_batch(model, t, u0_batch, *, batch_size)`, with `jax.lax.map`; `scripts/analysis_sinkhorn.py:9` and `:47` follow, passing the 5000 that the function held. | `grep -rn "solve_batch" src scripts tests` prints nothing |
| 1.5 | `AbstractVectorFieldModel` (`models/abstract.py`, beside `solver` at `:81`) declares `context_length: int = eqx.field(default=1, init=False, static=True)`. `NeuralODE` loses its own declaration (`models/neuralode.py:31`). | the test file passes |

**Tests.** In `tests/test_vector_field.py`: `solve_ode_batch` equals `solve_ode` on each initial state within `TOL["linear_solve"]`, for `batch_size` of `None`, `0` and a size that does not divide the number of states. The comparison has a tolerance because a vmapped and a single solve differ in the last bits: on 2026-12-01 the same seed gave three content hashes at three batch sizes. In `tests/test_models.py`: `NeuralODE(..., context_length=2)` raises `TypeError`, and a built model has `context_length == 1`.

**Decisions it depends on:** 10.1, 10.2, 10.3. The planning session tried item 1.5 in a scratch tree: ty passes, and the constructor rejects the argument. **Run:** `uv run just test dev tests/test_vector_field.py tests/test_models.py`.

### 6.2 Unit 2: the variational equations as a vector field

**Goal.** One class in `continuous/` holds the variational equations at first and second order, the losses and the Lyapunov code solve it with `solve_ode`, and no module but `continuous/solve.py` calls diffrax.

**Method core.** `continuous/variational.py` is Joon's (R1, new wording). The arithmetic of the equations must not change; a behavior not named in section 10 that must change is a stop.

**May change:** `continuous/` (new `variational.py`; `tangent.py` deleted; `__init__.py`), `analysis/lyapunov.py`, `losses/propagation.py` (the class and the solve of item 2.3 only), `scripts/data_generation/generate_ode_data.py` (the `lyapunov_gr` call at `:77-79` only), `tests/`. **Must not change:** `losses/terms.py`, `losses/loss.py`, `losses/prediction.py`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 2.1 | **First, before any other edit:** `tests/test_lyapunov.py`. For a linear field `x' = A x` with distinct real parts of its eigenvalues, the exponents of `lyapunov_gr` (`analysis/lyapunov.py:48`) at a long time equal the sorted real parts of the eigenvalues of `A`; the tolerance is derived in the test from the time span. The test passes on the code of `7d79038` plus unit 1. | the test passes before items 2.2 to 2.5, and the implementer records that run |
| 2.2 | `VariationalEquations(AbstractVectorField)` in `continuous/variational.py`: the fields `field` (an `AbstractVectorField`), `order` (1 or 2, static) and `num_displacements` (static). The state is one flat array of `field.dim * (1 + num_displacements)` numbers, the center followed by the displacements. `pack(center, displacements)` and `unpack(u)` convert, and `unpack` accepts a leading time axis. `vector_field(u)` carries the arithmetic of `_VariationalEquations.vector_field` (`losses/propagation.py:24-63`) unchanged. | the test file passes |
| 2.3 | `_solve_variational` (`losses/propagation.py:66-93`) calls `solve_ode` on a `VariationalEquations` with `model.solver`; `_VariationalEquations` is deleted. | `grep -rn "diffeqsolve(" src scripts` prints only a line of `continuous/solve.py` |
| 2.4 | `lyapunov_naive` (`analysis/lyapunov.py:10`) and `lyapunov_gr` (`:48`) evolve `VariationalEquations(ode, order=1, num_displacements=ode.dim)` from identity displacements with `solve_ode`, and take a `SolverConfig` in place of `solver`, `rtol`, `atol` and `**diffeqsolve_kwargs`. `TangentODE` held the tangent vectors as columns (`continuous/tangent.py:27-29`); the displacements are rows, so the matrix is transposed where `svdvals` and `gram_schmidt` read it. `lyapunov_nonlinear` (`:105`) uses `solve_ode_batch`, and its `key` (`:114`) loses its default (R12). `calculate_lyapunov` and `generate_ode_data.py:77-79` pass a `SolverConfig`. | the test of item 2.1 passes after the rewrite |
| 2.5 | `continuous/tangent.py` is deleted, with its export (`continuous/__init__.py:6`). | `grep -rn "TangentODE" src scripts tests` prints nothing |

**Tests.** `tests/test_vector_field.py` gains: `unpack(pack(c, d))` returns `c` and `d`; at order 1 the displacement derivative equals `jacobian(field, c) @ d` for Lorenz63 at states drawn by Hypothesis. The existing tests of `tests/test_losses.py` on `second_order` and `first_order` keep passing unchanged.

**Scratch comparison, reported and not committed.** Before item 2.3, the implementer saves the outputs of `second_order` and `first_order` on one fixed batch and of `lyapunov_gr` on Lorenz63; after item 2.4 the same calls agree to a relative 1e-12. The planning session solved the equations with a tuple state and with a flat state on one batch of 8 neighbors: the same number of steps, and a largest difference of 4e-17.

**Decisions it depends on:** 10.4, 10.5, 10.6. **Run:** `uv run just test dev tests/test_lyapunov.py tests/test_vector_field.py tests/test_losses.py`.

### 6.3 Unit 3: the loss interface

**Goal.** The way a neighborhood is evolved is one function that dispatches on a name, a term declares only what differs from the default, and the Jacobian matching term takes the true system.

**Method core.** `losses/` is Joon's. What a term computes must not change.

**May change:** `losses/`, `scripts/training/configs/method/` (the key of item 3.2 only), `tests/test_losses.py`, `tests/helpers.py`, `tests/test_training_bridge.py` (only if it names the key). **Must not change:** `losses/discrepancies.py` beyond a docstring that names a renamed symbol.

| Item | Symbol and file | Evidence |
|---|---|---|
| 3.1 | `losses/propagation.py` is renamed `losses/evolution.py` (`git mv`). It has one public entry, `evolve_neighborhood(model, ts, center0, neighbors0, *, method) -> (centers, neighbors)`, which dispatches in its body on `"second_order"`, `"first_order"` and `"exact"` and raises `ValueError` on another name. `exact_neighbor_solve` stays public, since `rollout` calls it (`losses/prediction.py:123`). `second_order`, `first_order`, `exact`, `Propagation`, `PROPAGATIONS` and `get_propagation` are removed. A private function gives the model class that a method needs (B9), and `Loss.check` (`losses/loss.py:144-149`) reads it. | the test file passes |
| 3.2 | The field and the argument `propagation` become `evolution`: `Loss` (`losses/loss.py:40`, `:47`, `:78`, `:172`), `rollout` (`losses/prediction.py:40`), the four method files (`vanilla.yaml:11`, `dyslim.yaml:26`, `neighborhood.yaml:21`, `efficient_neighborhood.yaml:22`), the exports of `losses/__init__.py`, the key `"propagation"` of `TOL` (`tests/helpers.py:45`), and the tests. | `grep -rni "propagat" src scripts tests` prints nothing |
| 3.3 | `AbstractTerm` (`losses/terms.py:28`) gives concrete defaults: `needs_neighbors`, `needs_exact_neighbors` and `needs_jacobians` are false, and `required_model_type` is `AbstractDynamicsModel`. A term overrides only what differs. `_CenterTerm` (`:173-195`) is deleted, and the two regularization terms derive from `AbstractTerm`. | `grep -rn "_CenterTerm" src tests` prints nothing |
| 3.4 | `JacobianMatchingTerm(system)` (`losses/terms.py:274`) takes the true system, an `AbstractVectorField`, and computes the target by `analysis.jacobian.jacobian(system, u)`. `true_system_targets` (`:258`) and `JacobianTargets` are removed, with their exports (`losses/__init__.py:24`, `:27`). | `grep -rn "true_system_targets\|JacobianTargets" src tests` prints nothing |
| 3.5 | `test_total_is_weighted_sum_of_terms` (`tests/test_losses.py:147`) is deleted: with the total as a plain `sum`, it tests a formula against a copy of itself (R9). `test_trajectory_term_of_offset_rotation` (`:175`) is replaced by a test with a model whose vector field is zero, so that the prediction holds the first observed state: for data equal to `x0` at the first time and `x0 + c` afterward, the trajectory term equals `mean(c**2) * (T - 1) / T`, written out in the test. | the test file passes |

**Tests.** `evolve_neighborhood` raises on an unknown method. The tests on the orders of `first_order` and `second_order` against `exact`, on the shared exact neighbor solve and on `Loss.check` are kept and call the new names.

**Decisions it depends on:** 10.7, 10.8, 10.9, 10.10. **Run:** `uv run just test dev tests/test_losses.py`, then the bridge test.

### 6.4 Unit 4: `Standardization`, `to_hdf5`, and two helpers

**Goal.** The pieces that the view of unit 5 needs exist, and nothing that exists is removed yet, so that this unit and the next are each one reviewable diff.

**May change:** `transforms/`, `utils/` (new `hashing.py`), `data/dataset.py` (items 4.2 and 4.3 only), `neighborhood/cache.py` (the hash helper only), `pyproject.toml` (B10 only), `tests/`. **Must not change:** `data/identity.py`, `data/loaders.py`, the scripts.

| Item | Symbol and file | Evidence |
|---|---|---|
| 4.1 | `Standardization` replaces `Standardize` (`transforms/bijections.py:19-33`). It is an `AbstractBijection` and an `eqx.Module` with the leaves `mean` and `scale`, which the constructor converts to float64 NumPy arrays, and a static string field `source`, the hash of the array the statistics were computed from. `__call__` and `inverse` are those of `Standardize`. `Standardization.compute(u)` takes `[trajectories, time, dim]` and returns the mean and the standard deviation over trajectories and time, with `source = hash_arrays(u)`. Readers of `Standardize`: `transforms/__init__.py:3`, `tests/test_vector_field.py:28` and `:88`. | `grep -rn "Standardize\b" src scripts tests` prints nothing |
| 4.2 | `utils/hashing.py` with `hash_arrays(*arrays)` (B3). `hash_trajectories` (`data/dataset.py:14`) and `_hash_array` (`neighborhood/cache.py:71`) are replaced by calls of it. | a test pins `hash_arrays(t, u)` to the value of `hash_trajectories(t, u)` at `7d79038` on one small array, as a hexadecimal literal |
| 4.3 | `TimeSeriesDataset.to_hdf5(path)` (`data/dataset.py`, beside `from_hdf5` at `:182`) writes the layout that `from_hdf5` reads: the variable `trajectories` with the coordinate `time`, the variable `lyapunovs`, and the attributes `period` and `content_hash` (the layout of `generate_ode_data.py:20-41`). It raises when the rows of `t` differ, since the file stores one time axis. `from_hdf5` raises when the file has no `content_hash` attribute. | the test file passes |
| 4.4 | `lorenz63_dataset(num_trajectories, t_end, seed, ...)` in `tests/helpers.py` replaces the four generators of the tests: `tests/test_dataset_identity.py:40`, `tests/test_neighbor_cache.py:57`, `tests/test_neighbor_selection.py:132`, `tests/test_training_bridge.py:58`, and the dataset inside `_segment_loader` of `tests/test_losses.py:322`. `write_hdf5` (`tests/test_dataset_identity.py:21`) is removed in favor of `to_hdf5`. | `grep -rn "generate_ode_dataset" tests` prints only lines of `tests/helpers.py` |
| 4.5 | `src/neighborwatch/transforms` joins the clean scope, in `clean` under `[tool.neighborwatch]` of `pyproject.toml` and in the copy in ruff's per-file ignores (B10). | `uv run just check` exits 0 |

**Tests.** In `tests/test_dataset_identity.py`: `Standardization.compute(u)` followed by `__call__` gives zero mean and unit standard deviation per coordinate to rounding, and `inverse` returns `u`; a `Standardization` built from JAX arrays holds NumPy arrays; a dataset survives `to_hdf5` and `from_hdf5` with the same hash; a file without the attribute raises; a file whose stored hash disagrees raises. In `tests/test_vector_field.py` the standardized Lorenz63 test builds a `Standardization`.

**Decisions it depends on:** 10.11, 10.12, 10.13. **Run:** `uv run just test dev tests/test_dataset_identity.py tests/test_vector_field.py`.

### 6.5 Unit 5: the dataset as the raw file, and the view

**Goal.** `TimeSeriesDataset` is the file as loaded, `DatasetView` owns the trajectory count, the standardization and the noise, and the loader takes arrays.

**May change:** `data/`, `neighborhood/cache.py` (the reads of the view only), `scripts/training/train_baselines.py`, `scripts/analysis_lyapunov.py` and `scripts/analysis_sinkhorn.py` (the load lines `:20-31` and `:21-32` only), `tests/`. **Must not change:** `neighborhood/selection.py`, `losses/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 5.1 | `TimeSeriesDataset` (`data/dataset.py:80`) has the fields `t`, `u`, `period`, `lyapunovs` and `content_hash`. `Coordinates` (`:38-77`), the field `coordinates` (`:101`), `add_noise` (`:140`) and `standardize` (`:166`) are removed. `downsample` (`:134`) stays (B4). | `grep -rn "Coordinates\|\.add_noise(\|\.standardize(" src scripts tests` prints nothing |
| 5.2 | `DatasetView` (`data/identity.py:18`) is a frozen dataclass with `eq=False` and the fields `dataset`, `standardization`, `num_trajectories` (`None` for all), `noise_level` and `noise_seed`, built by its plain constructor. `t`, `clean` and `noisy` are cached properties that return NumPy arrays of the first `num_trajectories` trajectories: `clean` is the standardized states, and `noisy` adds noise of standard deviation `noise_level` to each coordinate. | the test file passes |
| 5.3 | The noise is drawn by NumPy's default generator seeded with `noise_seed` and the first 64 bits of `dataset.content_hash`, for the whole array of the file in C order, and then cut to the trajectories of the view. This is the rule of `split_noise_seed` (`:70`) and of the old `add_noise`: two splits get different noise, and the noise of the first `n` trajectories does not depend on `n`. | the test file passes |
| 5.4 | `view.digest()` hashes `dataset.content_hash`, the resolved trajectory count, `noise_level`, `noise_seed`, and the mean, the scale and the source of the standardization. `view.is_statistics_source` is true when `standardization.source` equals `hash_arrays` of the view's unstandardized states. `ViewedSplit` (`:57`), `split_noise_seed` (`:70`), `load_view` (`:90`) and `apply_view` (`:140`) are removed, with their exports (`data/__init__.py:2-9`). | `grep -rn "load_view\|apply_view\|ViewedSplit\|split_noise_seed" src scripts tests` prints nothing |
| 5.5 | `SegmentLoader` (`data/loaders.py:209`) takes `t` and `u` as its first two arguments in place of `dataset` (`:240`, `:250`), and its helpers follow (`:24-34`, `:303-308`, `:356-448`). The four method files call the partial positionally and do not change. Nothing else in the loader changes. | the bridge test passes |
| 5.6 | `scripts/training/train_baselines.py:22-48`: two `from_hdf5` loads, `Standardization.compute` on the unstandardized training states of the view's trajectories, a training view and a validation view with the same standardization, and loaders from `view.t` and `view.noisy`. The script raises when the training view is not the source of its statistics. | the bridge test passes; it copies this wiring |
| 5.7 | The two analysis scripts build the same two views, after `downsample`, with `noise_std_relative` as the noise level and the literal seed 0 (B5). Their order becomes standardization, then noise. | both scripts import: `uv run python -c "import runpy; runpy.run_path('scripts/analysis_lyapunov.py', run_name='import_only')"` exits 0, and the same for `scripts/analysis_sinkhorn.py`; both exit 0 at `7d79038` |

**Tests** (`tests/test_dataset_identity.py`, rewritten for the new names, with the laws of round 1 kept):
- The standard deviation of each coordinate of `view.noisy` is `sqrt(1 + p**2)` within the bound derived from the number of points.
- The same seed gives the same noise; two seeds give different noise; `view.clean` is unchanged by the seed.
- Two files of the same shape under one standardization, level and seed get different noise.
- The noise of the first `n` trajectories is the same for two trajectory counts.
- Two views that differ in any one field, or in the mean of the standardization, have different digests.
- `is_statistics_source` is true for the training view and false for the view of another file.

`tests/test_neighbor_cache.py` and `tests/test_training_bridge.py` follow the new names.

**Decisions it depends on:** 10.11 to 10.15. **Run:** `uv run just test dev tests/test_dataset_identity.py tests/test_neighbor_cache.py`, then the bridge test.

### 6.6 Unit 6: the generation script

**Goal.** The script that generates the stored data builds `TimeSeriesDataset` objects with the library's functions and saves them with `to_hdf5`.

**May change:** `scripts/data_generation/` (the script and `configs/config.yaml`), `data/utils.py`, `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 6.1 | `scripts/data_generation/generate_ode_data.py`: `to_xarray` (`:20-41`), the local `solve_ode_batch` (`:53-63`) and `estimate_lyapunov_spectrum` (`:73-81`) are removed in favor of `solve_ode_batch`, `calculate_lyapunov` and `TimeSeriesDataset.to_hdf5`. The script holds no solve and no file layout of its own. | `grep -n "xr\.\|filter_vmap\|diffrax" scripts/data_generation/generate_ode_data.py` prints nothing |
| 6.2 | The period is estimated once, on the split named `train`, and used for every split (the loop at `:86-99` estimates it per split). | the test file passes |
| 6.3 | `configs/config.yaml` gains `batch_size: 0`, a plain `vmap`, with a comment that the content hash of a file depends on it. Every batched solve of the script passes it. | the test file passes |
| 6.4 | The work of `main` moves into a function that takes the resolved settings and returns the datasets by split name, so that a test calls it without Hydra and without a disk. `main` instantiates the system, calls it and saves each dataset. The initial states keep `init_mean` and `init_std` of the system configuration (`:67-68`). | the test file passes |

**Tests** (`tests/test_data_generation.py`, marked `slow`): for Lorenz63 with 3 trajectories per split and short spans, the three datasets share one `period` and one sampling interval; each has a Lyapunov spectrum of length 3; two calls with the same settings give the same content hashes; a dataset survives `to_hdf5` and `from_hdf5`.

**Decisions it depends on:** 10.16, 10.17, 10.20. **Run:** `uv run pytest tests/test_data_generation.py -m slow --hypothesis-profile=dev`.

### 6.7 Unit 7: neighbor selection without constants and without its own chunking

**Goal.** `neighborhood/selection.py` has no module-level tuning constant and no padding logic, and computes the tables it computed.

**Method core.** `neighborhood/` is Joon's. The table for given settings must not change, except through the bin count where item 7.1 says so.

**May change:** `neighborhood/selection.py`, `neighborhood/noise.py`, `neighborhood/table.py`, `neighborhood/cache.py` (calls that pass the new arguments only), the two method files with a `selection` block (the new field only), `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 7.1 | `_HISTOGRAM_BINS` (`neighborhood/selection.py:39`) becomes the field `radius_bins: int = 1024` of `SelectionSettings` (`:43`), validated to be at least 2, written out in the `selection` blocks of `neighborhood.yaml` and `efficient_neighborhood.yaml`. `_CENTER_CHUNK` (`:35`) becomes the keyword `chunk_size: int = 256` of `find_outer_radius` (`:198`), `search_neighbors` (`:302`) and `build_neighbor_table` (`:371`). | `grep -n "^_CENTER_CHUNK\|^_HISTOGRAM_BINS" src/neighborwatch/neighborhood/selection.py` prints nothing |
| 7.2 | The histogram of `find_outer_radius` (`_histogram_chunk` at `:110`, `_histogram` at `:145`) is a `vmap` over the centers of a chunk and a `jax.lax.scan` over the chunks with the histogram as carry, plus one `vmap` for the centers left over when the chunk size does not divide their number. `_padded_chunks` (`:133`) and the masks for padded centers are removed. | the test file passes |
| 7.3 | The search (`_select_chunk` at `:255`) becomes a function of one center, mapped with `jax.lax.map(..., batch_size=chunk_size)`. | the test file passes |
| 7.4 | `SELECTOR_VERSION` (`:26`) becomes 2. | the constant reads 2 |
| 7.5 | `NoiseLevel.relative_spread()` (`neighborhood/noise.py:22`) replaces the test helper `relative_spread` (`tests/test_neighbor_selection.py:53`), and `NeighborTable.stored(center)` (`neighborhood/table.py:7`) replaces the test helper `stored` (`:174`). | `grep -n "^def relative_spread\|^def stored" tests/test_neighbor_selection.py` prints nothing |
| 7.6 | The docstring of `estimate_noise_level` (`neighborhood/noise.py:47`) cites `gasser1986residual` for the estimate from second differences and `dai2017choice` for difference sequences of higher order. The docstring of `_robust_scale` (`:37`) cites `hampel1974influence` for the median absolute deviation as a robust scale. The implementer writes only what section 11 says each source is cited for. | `uv run just check` exits 0 |

**Tests** (`tests/test_neighbor_selection.py`): the tests of round 1 keep passing, the KD-tree oracle among them. New: two chunk sizes, one of which does not divide the number of centers, give equal tables under both strategies and equal outer radii; an unknown or too small `radius_bins` raises.

**Timing, reported and not committed.** `build_neighbor_table` on 10,000 points in 54 dimensions, against the 15 s that one run of unit 4 of round 1 measured on a cloud CPU. On 2026-12-01 the planning session timed the histogram alone at that size: 5.7 s for the scan over chunks, 5.0 s for `jax.lax.map` followed by a sum, 4.6 s for a scan over single centers. Joon chose the scan over chunks because a GPU should prefer it and it holds `[bins]` numbers and not `[centers, bins]`.

**Decisions it depends on:** 10.18, 10.19. **Run:** `uv run just test dev tests/test_neighbor_selection.py`.

### 6.8 Unit 8: table input and output, and the cache key

**Goal.** A neighbor table saves and loads itself, the settings give the cache key, and the key includes the PRNG key when the strategy draws with it.

**Method core,** as unit 7.

**May change:** `neighborhood/`, `scripts/training/train_baselines.py` (the import and the two calls at `:7` and `:38-42`), `tests/`.

| Item | Symbol and file | Evidence |
|---|---|---|
| 8.1 | `NeighborTable.save(path, *, u_hash)` and `NeighborTable.load(path, *, u_hash)` (`neighborhood/table.py`) replace `_write_table` and `_read_table` (`neighborhood/cache.py:79-110`) and `_TABLE_FIELDS` (`:30`). `load` raises when the stored hash differs (R11). | the test file passes |
| 8.2 | `SelectionSettings.cache_key(view, *, key)` replaces `cache_key(view, settings)` (`neighborhood/cache.py:43`). It digests `view.digest()`, every field of the settings and `SELECTOR_VERSION`, and, only when `strategy` is `"annulus"`, the data of the PRNG key. | the test file passes |
| 8.3 | `load_or_build_table` (`neighborhood/cache.py:112`) and `validation_table` (`:156`) move to `neighborhood/selection.py`, and `neighborhood/cache.py` is deleted (B7). `train_baselines.py` imports them from there. | `grep -rn "neighborhood.cache\|neighborhood/cache" src scripts tests` prints nothing |

**Tests** (`tests/test_neighbor_cache.py`): the tests of round 1 keep passing under the new names. New: under `annulus`, two PRNG keys give two cache keys; under `nearest`, they give one; a table survives `save` and `load` with equal arrays and scalars; `load` with another hash raises.

**Decisions it depends on:** 10.21, 10.22. **Run:** `uv run just test dev tests/test_neighbor_cache.py`, then the bridge test.

## 7. Baseline

At `7d79038` the fast tier is `66 passed` and the slow tier `4 passed` (section 4). Nothing is red. The change document's *Open issues* of round 1 stand until unit 9 rewrites them; this round closes three of them (the cache key, the default key of `lyapunov_nonlinear`, the sampling intervals) and leaves the others.

## 8. The documents unit

Before it, the full tier runs once: `uv run just test`, then `uv run just test-slow`, and `uv run just check`. Their counts go into the change document.

The orchestrator writes:

- `docs/changes/2026-12-01-contracts.md`: *Summary* and *Design* gain round 2 (the decisions of section 10 that are not ADR amendments, the method-core units 2, 3, 7 and 8 by name, B1 to B13 with their markers, and each unit's own decisions); *Tests* gains the counts, the scratch comparison of unit 2 and the timing of unit 7; *Open issues* is rewritten; status `landed`.
- ADR-0002 to ADR-0005: *Decision* and *Consequences* rewritten for the amendments of section 10, a *History* line each, status `amended`. ADR-0003 loses the force that the stored files need not be regenerated.
- `docs/coding-standards.md`: the wording of R1 and R2 of section 5, and `transforms` in the clean scope. `CLAUDE.md` and `.claude/agents/implementer.md`: the wording of R1.
- `docs/architecture.md`, `docs/index.md` and the code names of `docs/glossary.md` for every module and symbol added, moved, renamed or removed.
- `docs/findings.md`: a dated line that F14 is closed for the analysis scripts by unit 5, and that F7 now includes the PRNG key.
- `docs/datasets/lorenz63.md`: the preprocessing section follows unit 5, and a line says that the record is rewritten when Joon regenerates the files (decision 10.20).
- `docs/verification.md`: an empty row for the first run on stored data (decision 10.23), with what it records: 100 steps of each of the four methods, and the time to build one table on the GPU.
- `docs/roadmap.md`: the units of this round appended to *Done*.
- This plan's status becomes `executed`.
- A skill proposal, if a correction recurred.

## 9. Gates

The orchestrator stops for Joon after unit 9 (B11). Units 2, 3, 7 and 8 are method-core rearrangements: each of their briefs says that a behavior not named in section 10 must not change, and a subagent that finds it must change one stops and reports. The review and the merge are Joon's.

## 10. Decisions and where they are recorded

Joon made each decision on 2026-12-01, in his review cells of `7d79038` or in the chat that followed.

| # | Decision | Reason | Recorded in |
|---|---|---|---|
| 10.1 | `SolverConfig`, `solve_ode` and a new `solve_ode_batch` live in `continuous/solve.py`. Batched solves use `jax.lax.map`; the project writes no `batched_vmap` of its own. | One helper is the only place that needs batching; `jax.lax.map` takes a batch size. | ADR-0002, amended |
| 10.2 | `calculate_lyapunov` belongs with the Lyapunov functions, and the batched model prediction is named `predict_batch`. `load_experiment` waits for `runner`. | `misc.py` was a collection without a subject. | *Design* |
| 10.3 | `context_length` is fixed at 1 on `AbstractVectorFieldModel` and cannot be passed to a constructor. | A vector-field model reads one point by construction. | ADR-0002, amended |
| 10.4 | The variational equations are one `AbstractVectorField` in `continuous/variational.py`, at order 1 or 2, with a flat state. `TangentODE` is its order 1 and is deleted. | One implementation of one set of equations; `solve_ode` and `SolverConfig` then serve it. A flat state changes the solution only at rounding. | ADR-0002, amended |
| 10.5 | R1 names `continuous/variational.py` as method core. | The file holds Eq. 7 of the paper, wherever it lives. | coding standards, R1 |
| 10.6 | Only `solve_ode` calls diffrax. The Lyapunov code gets a linear-system oracle test before it is rewritten. | The helpers exist to be the one route; the Lyapunov code had no test. | ADR-0002, amended; *Tests* |
| 10.7 | The way a neighborhood is evolved is called neighborhood evolution, and the function is `evolve_neighborhood`. It dispatches on the method name in its body; the three functions and the registry go. | "Propagation" was the first plan's word and never agreed; the documents already say "evolve a neighborhood". Three wrappers around one class added nothing. | ADR-0005, amended; glossary |
| 10.8 | `AbstractTerm` has concrete defaults, and `_CenterTerm` goes. | A term on the centers is the usual form of a loss, so it is the default and not a special class. | *Design* |
| 10.9 | `JacobianMatchingTerm` takes the true system. The target provider of decision 10.19 of the first plan is dropped until estimated targets are built. | A helper with one use. | ADR-0005, amended |
| 10.10 | The weighted-sum test is deleted, and the rotation test is replaced by a model that holds its state. | The first is trivial; the second pinned a simple fact through a construction. | *Tests* |
| 10.11 | `TimeSeriesDataset` is the file as loaded. `DatasetView` owns the trajectory count, the standardization and the noise, with `clean` and `noisy` as cached properties. There is one class for a view, built by its plain constructor. | Two classes for a view, and a dataset that also knew its transforms, split one responsibility. | ADR-0003, amended |
| 10.12 | `Coordinates` and `transforms.Standardize` become one class, `Standardization`: the bijection, with NumPy leaves and the source hash as a static field. `Standardization.compute(u)` builds it. | One source for a mean and a scale. | ADR-0003, amended |
| 10.13 | R2 allows a frozen dataclass to hold a module whose leaves are NumPy arrays. | `DatasetView` holds a `Standardization`. | coding standards, R2 |
| 10.14 | A view hands out arrays, and the loader takes `t` and `u`. If the code reads badly, dicts or small modules are considered then. | The loader then knows nothing of views; the neighbor table already works on an array. | *Design* |
| 10.15 | A file without a stored content hash raises. | The stored files are regenerated, so no file needs the fallback. This reverses assumption A6 of the first plan. | ADR-0003, amended |
| 10.16 | The generation script fixes its batch size and the dataset record states it. The content hash identifies a stored file and not the recipe; no bit-for-bit regeneration is promised. | The hash changes with the batch size: three sizes gave three hashes for one seed. | ADR-0003, amended; dataset record |
| 10.17 | The period is estimated once, on the training split, and used for all splits. The script builds a `TimeSeriesDataset` and saves it with `to_hdf5`. | Three estimates gave three sampling intervals; the script had its own file layout. | ADR-0003, amended |
| 10.18 | `selection.py` has no module constants. `radius_bins` is a field of `SelectionSettings` and enters the cache key; `chunk_size` is a keyword and does not. The histogram is a `vmap` over a chunk and a `scan` over chunks; the search uses `jax.lax.map`. | The bin count changes the outer radius, and the chunk size is batching only. `jax.lax.map` and `scan` replace padding written by hand. | ADR-0004, amended |
| 10.19 | The 5% bias of the second-order noise estimate on Lorenz63 is a finding, and the second-order estimate still sets the inner radius. | The multiplier of 8 dominates a 5% error; the choice is revisited with the finding. | findings F17 |
| 10.20 | Joon regenerates the stored data after the merge. Round 2 makes the script ready and tests it in memory. | The files are on his machine. | *Design*; dataset record |
| 10.21 | The PRNG key joins the cache key under the strategy `annulus` only. | The stored subset of the annulus depends on the key; under `nearest` the key changes nothing and would force a rebuild. Known cost: each model seed builds its own table, and the spread over seeds includes the stored subset. | ADR-0004, amended |
| 10.22 | Saving and loading are methods of `NeighborTable`, and the cache key is a method of `SelectionSettings`. | The functions of `cache.py` each belonged to one class. | *Design* |
| 10.23 | After the regeneration, Joon runs 100 steps of each of the four methods once on his machine before `runner` starts, and the outcome and the table build time are recorded. | `train_baselines.py` has not run on stored data on this branch, and the table has not been built on a GPU. | verification |
| 10.24 | The loader's own redesign is deferred to the handoff of `runner`. | It is a design of its own, and `runner` rewrites the trainer that drives it. | roadmap |
| 10.25 | The docstrings of the six systems and of the noise estimators cite their sources, by the entries of section 11. | Joon asked for the references. | docstrings; references |
| 10.26 | `ode_term` wraps the field in a closure, and `one_step_jacobian` uses `solve_ode` (Joon's edits in `7d79038`). | The planning session found the gradient through a prediction bit-identical with and without the wrapper module, and no recompilation. | *Design* |

The amendments of ADR-0002 to ADR-0005 meet the three-part test as the ADRs did: each changes a contract that checkpoints, caches or stored files depend on, each surprises without its context, and each came from a trade-off that the review weighed. No decision of this round needs a new ADR.

## 11. Bibliography entries

Item 0.6 adds these nine entries to `docs/references.bib` as written. On 2026-12-01 the planning session resolved each DOI at Crossref: the title, the authors, the year, the journal, the volume, the issue and the pages below are the registry's, and no record carries a retraction or a correction. The two entries that round 1 added, `schreiber1993determination` and `diks1996estimating`, were resolved in the same pass and match, except that the registry gives the second author as "C. Diks".

`lorenz1996predictability` has no DOI and is in no registry that the session read. Its fields are those of the reference list of the ICLR 2027 submission.

The check compared citations with a registry and did not read the papers. What each source is cited for is stated beside its key, and a docstring claims no more than that.

| Key | Cited for | In |
|---|---|---|
| `lorenz1963deterministic` | the Lorenz63 system | `Lorenz63` |
| `lorenz1996predictability` | the Lorenz96 system | `Lorenz96` |
| `rossler1976equation` | the Rössler system of 1976 | `Rossler76` |
| `rossler1979equation` | the hyperchaotic Rössler system of 1979 | `Rossler79` |
| `chen1999yet` | the Chen system | `Chen99` |
| `li2005generating` | the hyperchaotic Chen system | `HyperChen05` |
| `gasser1986residual` | a noise variance estimate from second differences of an equally spaced series | `estimate_noise_level` |
| `dai2017choice` | difference sequences of higher order for the same estimate, of which the third-order sequence is one | `estimate_noise_level` |
| `hampel1974influence` | the median absolute deviation as a robust estimate of scale | `_robust_scale` |

```bibtex
@article{lorenz1963deterministic,
  author = {Lorenz, Edward N.},
  title = {Deterministic nonperiodic flow},
  journal = {Journal of the Atmospheric Sciences},
  volume = {20},
  number = {2},
  pages = {130--141},
  year = {1963},
  doi = {10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2},
}

@inproceedings{lorenz1996predictability,
  author = {Lorenz, Edward N.},
  title = {Predictability: A problem partly solved},
  booktitle = {Proceedings of the Seminar on Predictability},
  volume = {1},
  pages = {1--18},
  address = {Reading},
  year = {1996},
}

@article{rossler1976equation,
  author = {R{\"o}ssler, O. E.},
  title = {An equation for continuous chaos},
  journal = {Physics Letters A},
  volume = {57},
  number = {5},
  pages = {397--398},
  year = {1976},
  doi = {10.1016/0375-9601(76)90101-8},
}

@article{rossler1979equation,
  author = {R{\"o}ssler, O. E.},
  title = {An equation for hyperchaos},
  journal = {Physics Letters A},
  volume = {71},
  number = {2-3},
  pages = {155--157},
  year = {1979},
  doi = {10.1016/0375-9601(79)90150-6},
}

@article{chen1999yet,
  author = {Chen, Guanrong and Ueta, Tetsushi},
  title = {Yet another chaotic attractor},
  journal = {International Journal of Bifurcation and Chaos},
  volume = {9},
  number = {7},
  pages = {1465--1466},
  year = {1999},
  doi = {10.1142/S0218127499001024},
}

@article{li2005generating,
  author = {Li, Yuxia and Tang, Wallace K. S. and Chen, Guanrong},
  title = {Generating hyperchaos via state feedback control},
  journal = {International Journal of Bifurcation and Chaos},
  volume = {15},
  number = {10},
  pages = {3367--3375},
  year = {2005},
  doi = {10.1142/S0218127405013988},
}

@article{gasser1986residual,
  author = {Gasser, Theo and Sroka, Lothar and Jennen-Steinmetz, Christine},
  title = {Residual variance and residual pattern in nonlinear regression},
  journal = {Biometrika},
  volume = {73},
  number = {3},
  pages = {625--633},
  year = {1986},
  doi = {10.1093/biomet/73.3.625},
}

@article{dai2017choice,
  author = {Dai, Wenlin and Tong, Tiejun and Zhu, Lixing},
  title = {On the choice of difference sequence in a unified framework for variance estimation in nonparametric regression},
  journal = {Statistical Science},
  volume = {32},
  number = {3},
  pages = {455--468},
  year = {2017},
  doi = {10.1214/17-sts613},
}

@article{hampel1974influence,
  author = {Hampel, Frank R.},
  title = {The influence curve and its role in robust estimation},
  journal = {Journal of the American Statistical Association},
  volume = {69},
  number = {346},
  pages = {383--393},
  year = {1974},
  doi = {10.1080/01621459.1974.10482962},
}
```
