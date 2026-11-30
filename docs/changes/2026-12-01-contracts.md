---
type: change
status: in-progress
updated: 2026-12-01
sources:
  - "../plans/2026-12-01-contracts.md"
---

# Change: `contracts`

## Summary

The branch gives every method of `neighborwatch` one model interface, one dataset
identity, one neighbor table and one way to compose a loss. It implements the plan
[`2026-12-01-contracts.md`](../plans/2026-12-01-contracts.md), unit by unit. This
section is completed in unit 8.

## Design

Written in unit 8. Until then, the decisions are section 10 of the plan.

**The plan's frontmatter.** The handoff in the Project carries `status: current`,
which is not a status of a plan (`docs/document-conventions.md` § Frontmatter and
status). The committed copy carries `planned`; its body is the Project's, verbatim.

**Unit 0 deletions.** Joon agreed them on 2026-11-30 (Project document
`claude/roadmap-and-glossary-contracts-2026-11-30.md`): `notebooks/isochrons/`,
`continuous/fitzhugh.py` and `preprocessing.py`. Nothing imported the two modules.
`Chen99` stays, because it is a chaotic system. The deletions are undone by reverting
the commit of unit 0.

**The marker rule of `check_docs.py`.** The change document of `prune-and-fold` could
not become `merged`: a *Modifications* cell of Joon's (its line 196) names the
`[unconfirmed]` marker in plain font, and rule 7 forbids the marker in a merged
document. Joon chose on 2026-12-01 to change the check and not his cell. Rule 7 now
reads a row of *Review notes* in its *Change* cell only. A marker in a *Change* cell or
in the prose of a merged document still fails; both were tried on the tree of unit 0.
Rejected: writing the marker in code font inside Joon's cell, which edits his words.

**Two bibliography entries.** The agreed roadmap text cites Schreiber 1993 and Diks
1996, and `check_references.py` requires an entry for each. The entries are from the
Project document `claude/neighbor-selection-reading-list-2026-12-01.md`, section 3.

**The implementer of each unit.** The agent type `implementer` was not registered in
the orchestrating session, which attached the repository after it started. Each unit
was briefed to a `general-purpose` subagent on `opus` with
`.claude/agents/implementer.md` as its first read. The push hook of that file did not
apply; the briefs forbade pushing, and the orchestrator pushed after its review.

**Unit 1, method core (R1).** The renames of items 1.1 to 1.5 forced these lines, and
nothing else in the two files changed:

- `neighborhood/neighborhood.py`: the import (`:16`); `NeuralNeighborhoodFlow.rhs`
  renamed to `vector_field(u)` (`:239`), with its inner call `self.ode.vector_field`
  (`:246`); the step size controller built from a `SolverConfig` (`:278-280`); the
  diffrax term from `ode_term` (`:282`). The plan allowed the two `rhs` sites only; the
  import and the controller call follow from item 1.4, which makes
  `_infer_stepsize_controller` a method. The inner helper `rhs_y` (`:245`) keeps its
  name, so the evidence grep of item 1.2 prints that one line. Unit 7 deletes the file.
- `loss_functions.py`: the import (`:10`), the annotation of `ode_true` (`:62`), and
  the two `jacobian` calls without `t` (`:66`, `:86`).

**Unit 1, decisions taken in the unit. [unconfirmed]**

- `TangentODE` and `NeuralNeighborhoodFlow` are plain `eqx.Module`s with a
  `vector_field(u)` on a tuple state, and not subclasses of `AbstractVectorField`,
  whose state is one `[dim]` array. `TangentODE` is handed to diffrax directly
  (`analysis/lyapunov.py`) and never to `solve_ode` or `jacobian`.
- `ode_term(field)` in `continuous/vector_field.py` is the one wrapper from
  `vector_field(u)` to diffrax's `f(t, u, args)`. It is a small module and not a
  lambda, so that the field's parameters stay leaves of the term.
- `SolverConfig.stepsize_controller(ts)` is the name of the former
  `_infer_stepsize_controller`. The defaults of `SolverConfig` are the old ones of
  `solve_ode` (`Tsit5`, `rtol = atol = 1e-4`) and of diffrax (`max_steps = 4096`,
  `throw = True`).
- `dim` of the five fixed-dimension systems is a static field with a default, and not
  a `ClassVar`, because ty rejects a `ClassVar` that overrides an `AbstractVar`. It is
  therefore a constructor argument. ty also reads an equinox constructor as returning
  `Module`, which a `typing.cast` answers at five sites.
- `jacobian` lost its `eqx.filter_jit`; the systems keep theirs on `vector_field`. For
  a `NeuralODE` the route changed from `jax.jacrev` to `jax.jacfwd`, and the result
  moved by 2.8e-17 on the one model compared.
- Lorenz96 had no hand-written Jacobian; `tests/oracles.py` gains one, written by
  index.

**Unit 2, method core (R1).** The call sites of `model.solve` became
`model.predict(ts[:1], u[:1], ts)`: three in `loss_functions.py` and four in
`neighborhood/neighborhood.py`, two of which the plan's item 2.5 did not list (the
`filter_vmap` over `model.solve` in `NeighborhoodMSELoss.__call__` and in
`EfficientNeighborhoodMSELoss.__call__`). `NeuralNeighborhoodFlow` lost its four solver
properties and reads `self.ode.solver`. Every call dropped the `args` and `**kwargs`
that it forwarded, since `predict` takes neither.

**Unit 2, one behavior that changed.** A prediction uses the model's own
`SolverConfig`, so two explicit step bounds are gone: the exact neighbor solve of
`NeighborhoodMSELoss.propagate_neighborhood` passed `max_steps=32768`, and
`misc.solve_batch` passed `max_steps=None`. Joon set the model's bound to 8192 in
`neuralode.yaml` on 2026-12-01, the value that `NeuralNeighborhoodFlow.solve` already
used. A converged solve gives the same values; a solve that needs more steps raises
where it used to finish. Rejected: a second `SolverConfig` for the exact neighbor
solve.

**Unit 2, decisions taken in the unit. [unconfirmed]**

- `predict` solves at the last context time followed by the target times and drops the
  first row.
- `context_length` of `NeuralODE` is a static keyword-only field with the default 1,
  which is the form ty accepts; `NeuralODE` also carries a static `dim`.
- The evidence grep of item 2.1 prints `SolverConfig.stepsize_controller`, which its
  pattern `def step` matches; the `step` method is gone.

**Unit 3, decisions taken in the unit. [unconfirmed]**

- `load_view(train_path, *, num_trajectories, noise_level, noise_seed)` takes keyword
  arguments and no settings type. `num_trajectories=None` means every trajectory of
  the file, and the view records the resolved count; `train_baselines.py` passes
  `None`, since the data configuration has no count.
- `add_noise(noise_std, *, seed)` takes an absolute standard deviation, scalar or per
  coordinate, and not a ratio to the dataset's own. `apply_view` needs it to add noise
  at `noise_level` times one to a split whose standard deviation is not 1. On the
  training set the two agree to rounding.
- `standardize(coordinates)` with `Coordinates.of(dataset)` replaces `standardize()`,
  `apply_transform` and `destandardize`, which nothing else called.
- `content_hash` is the hash of the arrays that an instance holds, computed in
  `__post_init__`. The view keeps the hash of the clean file, and `Coordinates.source`
  the hash of the clean set that the statistics came from.
- `from_hdf5` checks the hash on the whole file and then applies `time_slice`.
- The four containers have `eq=False`, since NumPy fields make a generated `__eq__`
  ambiguous; two views are compared by `digest()`.
- `generate_ode_dataset` checks that exactly one of `n_data` and `u0` is given; the
  former `match` let both be `None`.
- The analysis scripts keep their order (noise, then statistics of the noisy training
  set) and write out the old default `seed=0`.
- `tests/conftest.py`: the jaxtyping hook strips `.py` from a file entry of the clean
  list. Without it a file entry was never instrumented.

**The noise of a split (after the review of unit 3).** Unit 3 drew the noise of every
split with the view's noise seed alone, so a validation file of the shape of the
training file got the same noise array. Joon decided on 2026-12-01 that validation
noise differs from training noise. `split_noise_seed` joins the noise seed with the
first 64 bits of the content hash of the split's clean file, and both `load_view` and
`apply_view` draw with it. The hash is the whole file's, so the noise of the first `n`
trajectories is still the same for every trajectory count.

**The key of a builder (after the review of unit 3).** Unit 2 gave `build_neural_ode`
an integer seed, because the run name reads the integer of the model configuration.
Joon decided on 2026-12-01 that every library function takes a PRNG key and that the
integer lives in the configuration only. `model/base.yaml` builds `key` with
`jax.random.key` from `seed: 0`, and the run name of `training/vanilla.yaml` reads
`model.key.seed`, so a run directory keeps its name. Rejected: integer seeds in both
builders, after which each function would build its own key and the one run seed of
`runner` could not be split.

**The clean scope during the branch (A3). [unconfirmed]** `continuous` joined in unit
1. A directory that still holds a file of the old code joins file by file, and as a
directory in the unit that deletes the old file.

## Bugs fixed

None so far.

## Tests

The baseline at `eda16b7`, run in this session on 2026-12-01:
`uv run pytest tests -n 2 -m "not slow" --hypothesis-profile=dev` gives `2 passed`, and
`uv run just check` is clean. The counts of each unit are added as it lands.

**Unit 1** (`e4d20ca`). `uv run just test dev tests/test_vector_field.py` gives
`13 passed`; the fast tier gives `15 passed` at the `dev` and at the `default` profile.
The implementer compared old and new code in a worktree at `97c5d72`: `solve_ode` on
Lorenz63, `lyapunov_gr`, `NeuralODE.solve` and the Jacobian of Rossler79 are
bit-identical.

**Unit 2** (`92cd25a`). `uv run just test dev tests/test_models.py` gives `4 passed`;
the fast tier gives `19 passed` at the `dev` and at the `default` profile;
`uv run pytest tests/test_training_bridge.py -m slow --hypothesis-profile=dev` gives
`4 passed` in 57 s. The bridge test builds each method from its YAML and overrides the
batch size (64), the loader cache path of `efficient_neighborhood`, the launcher, and
the run settings of the test.

**Unit 3** (`aaafe4b`). `uv run just test dev tests/test_dataset_identity.py` gives
`12 passed`; the fast tier gives `31 passed` at the `dev` and at the `default` profile;
the bridge test gives `4 passed`. The identity test uses 8 Lorenz63 trajectories of
2000 points, the size at which its 5-sigma bound detects noise 1.5 times too large.

**After the review of unit 3.** `tests/test_dataset_identity.py` gives `13 passed`.
The new test failed when `split_noise_seed` ignored the hash, and passes with it.

## Open issues

- `analysis/lyapunov.py:199` has a default `key=jax.random.PRNGKey(0)` and
  `data/utils.py:20` a default `seed: int = 0`, both against R12. Unit 1 did not cover
  them; `data/utils.py` is in the scope of unit 3, and `analysis/lyapunov.py` is out of
  the scope of this branch.

- **Sampling intervals.** `docs/datasets/lorenz63.md` § 5 notes that each split
  estimates its own period, so the three files may differ in sampling interval, and
  that the analysis configurations read `./data/lorenz63_large*.hdf5`, whose origin
  the repository does not record. Neither is a finding yet.
- **Resume note, 2026-12-01.** Units 0 to 3 are on the branch (`97c5d72`, `e4d20ca`,
  `92cd25a`, `aaafe4b`, each followed by a commit of this document). The orchestrator
  stopped for Joon's review after unit 3, as section 9 of the plan says. Next is unit
  4. Its brief should carry: the forced-edit rule for method-core files, the two ty
  limits of unit 1, file entries for the clean scope while `neighborhood.py` lives,
  and the dataset as a frozen dataclass of NumPy arrays.

## Review notes

### Round 1: from `eda16b7`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-01-contracts.md` — this document, opened in unit 0. Unit 3: its rows. | | |
| `docs/plans/2026-12-01-contracts.md` — the handoff, saved from the Project verbatim; its frontmatter status is `planned`. | | |
| `docs/roadmap.md` — the sections from *Branch 2* down to *Done* replaced by the agreed text: `prune-and-fold` merged, `contracts` current, the branches `runner` and `baselines`, the experiment stages and gates, and the open topics. | | |
| `docs/glossary.md` — the neighborhood discrepancy widened to the general quantity, and fourteen rows added, as agreed in the Project document `claude/roadmap-and-glossary-contracts-2026-11-30.md`. | | |
| `docs/changes/2026-11-30-prune-and-fold.md` — status `merged`. | | |
| `docs/index.md` — the plan and the change document of `contracts` listed; the change document of `prune-and-fold` shown as `merged`. Unit 3: `datasets/lorenz63.md` listed under *Dataset records*. | | |
| `docs/architecture.md` — `FitzhughNagumo`, `preprocessing.py` and `notebooks/isochrons/` removed from the module map. Unit 6: `losses/` named in the module map, which the docs check requires of a new package directory; the full map follows in unit 8. | | |
| `notebooks/isochrons/` — deleted (unit 0, Joon's decision of 2026-11-30). | | |
| `src/neighborwatch/continuous/fitzhugh.py` — deleted (unit 0); nothing imported it. | | |
| `src/neighborwatch/preprocessing.py` — deleted (unit 0); nothing imported it. | | |
| `docs/references.bib` — entries for Schreiber 1993 and Diks 1996, which the roadmap cites. | | |
| `docs/references.md` — regenerated by `just references`. | | |
| `scripts/checks/check_docs.py` — rule 7 reads a row of *Review notes* in its *Change* cell only, so that a marker named in Joon's *Thoughts* or *Modifications* cell does not fail a merged change document (Joon's decision of 2026-12-01). | | |
| `docs/document-conventions.md` — § Unconfirmed decisions states the same exception. | | |
| `src/neighborwatch/continuous/ode_base.py` — renamed to `continuous/vector_field.py` (`git mv`). | | |
| `src/neighborwatch/continuous/vector_field.py` — `AbstractODE` becomes `AbstractVectorField` with `dim` and an abstract autonomous `vector_field(u)`; `SolverConfig`, a frozen dataclass of `solver`, `dt0`, `rtol`, `atol`, `max_steps` and `throw`, raises on the combinations that `_infer_stepsize_controller` rejected and carries it as the method `stepsize_controller(ts)`; `ode_term` hands a field to diffrax as `f(t, u, args)`; `solve_ode` takes a field, times, an initial state and a `SolverConfig`. | | |
| `src/neighborwatch/continuous/__init__.py` — exports `AbstractVectorField`, `SolverConfig` and `ode_term` from `vector_field.py`; module docstring. | | |
| `src/neighborwatch/continuous/lorenz.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Lorenz63` and `Lorenz96`; the hand-written `jacobian` of `Lorenz63` moves to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | | |
| `src/neighborwatch/continuous/chen.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Chen99` and `HyperChen05`; their hand-written `jacobian` methods move to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | | |
| `src/neighborwatch/continuous/rossler.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Rossler76` and `Rossler79`; their hand-written `jacobian` methods move to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | | |
| `src/neighborwatch/continuous/tangent.py` — `TangentODE` becomes a plain `eqx.Module` wrapping a field, with `vector_field(u)` on its tuple state `(x, Tx)`; only `analysis/lyapunov.py` uses it, through diffrax. | | |
| `src/neighborwatch/transforms/transformed.py` — `TransformedODE` subclasses `AbstractVectorField`; `rhs` becomes `vector_field(u)`. | | |
| `src/neighborwatch/analysis/jacobian.py` — `jacobian(field, u)` is `jax.jacfwd` of `vector_field`, without the `hasattr` branch and without `eqx.filter_jit`; `one_step_jacobian` hands the field to diffrax through `ode_term`. | | |
| `src/neighborwatch/analysis/lyapunov.py` — `AbstractODE` renamed; the three diffrax calls take the field through `ode_term`. | | |
| `src/neighborwatch/models/neuralode.py` — `rhs` becomes `vector_field(u)`; the step-size controller comes from a `SolverConfig` built from the model's own fields; diffrax takes the field through `ode_term`. Unit 2: `NeuralODE` is an `AbstractVectorFieldModel` with the fields `network`, `solver` (a `SolverConfig`), `dim` and `context_length = 1`; it no longer builds its MLP, and `_diffeqsolve`, `step` and `solve` are gone; docstrings. | | |
| `src/neighborwatch/neighborhood/neighborhood.py` — method core. `NeuralNeighborhoodFlow.rhs` becomes `vector_field(u)` and calls `self.ode.vector_field`; the import of `_infer_stepsize_controller` and its call become a `SolverConfig` built from the values the flow already reads; diffrax takes the field through `ode_term`. Unit 2, method core: the three `model.solve` call sites (`propagate_neighborhood` without Taylor expansion, and the two longer-trajectory solves of the two losses) become `model.predict(t[:1], u0[None], t)`, which drops the `max_steps=32768` of the first in favor of the model's own `SolverConfig`; `NeuralNeighborhoodFlow` reads `solver` and `dt0` from `self.ode.solver` in place of its four solver properties, and keeps its own `solve`. Unit 5, method core: `NeighborhoodSegmentLoader`, `sample_neighbor_inds` (with its default key built at import, its draws with replacement and its fallback for too few neighbors), `AdjacencyMatrix`, `_build_adjacency_matrix` and `save_loader_cache` are deleted, with the efficient method's batch-splitting rule; the two losses read `batch.ts`, `batch.centers`, `batch.neighbors` and `batch.valid` in place of unpacking a tuple, and compute the same for a given batch. Unit 7: deleted. | | |
| `src/neighborwatch/loss_functions.py` — method core. `AbstractODE` renamed in the import and the annotation of `JacobianMatchingMSE`; the two `jacobian` calls drop the time argument. Unit 2, method core: the three `model.solve` call sites become `model.predict(ts[:1], u[:1], ts)`, without the `args` and `**kwargs` that `predict` does not take. Unit 5, method core: `MSELoss`, `JacobianMatchingMSE` and `DySLIMLoss` read `batch.ts` and `batch.centers` in place of unpacking a tuple. Unit 7: deleted. | | |
| `src/neighborwatch/data/utils.py` — `generate_ode_dataset` takes a `SolverConfig` in place of `**solve_ode_kwargs`. Unit 3: `seed` of `generate_ode_dataset` has no default (R12); it returns NumPy arrays with the times repeated per trajectory; the `match` on `n_data` and `u0` becomes a check that exactly one is given, which also rejects both `None` (the `match` let it through, and ty flagged the shape); module and function docstrings, for the clean scope. | | |
| `src/neighborwatch/misc.py` — `solve_batch` passes a `SolverConfig` to `solve_ode`. Unit 2: `solve_batch` calls `model.predict` with the model's own `SolverConfig`, in place of `solve_ode` with `max_steps=None`. | | |
| `scripts/data_generation/generate_ode_data.py` — passes a `SolverConfig` to `solve_ode`. Unit 3: `to_xarray` writes the content hash of the times, repeated per trajectory, and the states into the attribute `content_hash`. | | |
| `pyproject.toml` — `src/neighborwatch/continuous` joins the clean scope, in `clean` and in ruff's per-file-ignores pattern (assumption A3 of the handoff). Unit 2: `src/neighborwatch/models` joins the clean scope in the same two places. Unit 3: the files `data/dataset.py`, `data/identity.py` and `data/utils.py` of `src/neighborwatch` join the clean scope in the same two places; `data/loaders.py` stays outside until unit 5. Unit 4: the files `neighborhood/noise.py`, `neighborhood/selection.py` and `neighborhood/table.py` of `src/neighborwatch` join the clean scope in the same two places. Unit 5: the three file entries of `data/` become the directory entry `src/neighborwatch/data`, so `data/loaders.py` joins the clean scope, and `neighborhood/cache.py` joins as a file entry, in the same two places. Unit 6: `src/neighborwatch/losses` joins the clean scope as a directory entry, in the same two places. Unit 7: the four file entries of `neighborhood/` become the directory entry `src/neighborwatch/neighborhood`, in the same two places. | | |
| `tests/oracles.py` — new: the hand-written Jacobians of the six true systems as free functions, five moved from the classes and one written for Lorenz96. | | |
| `tests/helpers.py` — the tolerances `jacobian`, `transformed_field` and `linear_solve`, and the solver setting `SOLVER["tight"]`. Unit 2: the solver settings `data`, `bounded` and `bounded_no_throw`. Unit 3: the tolerances `standardized_variance` and `sampling_sigmas`. Unit 6: the tolerances `weighted_sum`, `trajectory_term` and `propagation`, and `linear_ode`, moved from `tests/test_models.py`. | | |
| `tests/test_vector_field.py` — new: `jacobian` against the oracles of the six systems, the standardized Lorenz63 field, `solve_ode` on a linear field against SciPy's `expm`, and the combinations that `SolverConfig` rejects. | | |
| `src/neighborwatch/models/abstract.py` — unit 2: the three rungs of the model contract. `AbstractDynamicsModel` has abstract `dim`, `context_length` and `predict(ts_context, context, ts_target)`; `AbstractJacobianModel` adds an abstract `jacobian(u)`; `AbstractVectorFieldModel` has a `solver: SolverConfig`, implements `jacobian` by `analysis.jacobian.jacobian` and `predict` by one `solve_ode` from the last context row at `ts_context[-1]`. `step`, the scan `solve` and the pytree state aliases are deleted. | | |
| `src/neighborwatch/models/build.py` — new, unit 2: `build_mlp(dim, width, depth, activation, *, key)`, the MLP that `NeuralODE` used to build, and `build_neural_ode(..., solver, *, key)`, whose `key` is the integer seed that the Hydra configurations and run names carry; neither has a default key (R12). After the review of unit 3: `build_neural_ode` takes a PRNG key, as `build_mlp` does. | | |
| `src/neighborwatch/models/__init__.py` — unit 2: exports the three rungs and the two builders; module docstring. | | |
| `src/neighborwatch/training/base.py` — unit 2: the checkpoint metadata is `None` when `train` gets no `config`, in place of failing on `config["model"]`. Unit 5: `train` takes a keyword-only `key` with no default, split into the keys of `init` of the training and the validation loader. Unit 7: `train` and `make_step_fn` take a `Loss` in place of the deleted `AbstractDynamicsLoss`. | | |
| `scripts/training/configs/model/neuralode.yaml` — unit 2: targets `build_neural_ode`, with the solver settings as a nested `SolverConfig` (`max_steps: 4096` and `throw: true`, diffrax's defaults that the old model used). After the review of unit 3: `max_steps: 8192` (Joon's decision of 2026-12-01). | | |
| `tests/test_models.py` — new, unit 2: a linear `NeuralODE` against SciPy's `expm` and its Jacobian against its weight, the shape of a prediction and its independence of every context row but the last, and `throw=False` against `throw=True` through a finite-time blow-up. After the review of unit 3: passes a key to `build_neural_ode`. Unit 6: `linear_ode` moves to `tests/helpers.py`, which `tests/test_losses.py` also imports it from. | | |
| `tests/test_training_bridge.py` — new, unit 2, marked `slow`: two steps of `VanillaTrainer` for each of the four method files, composed by Hydra, on 4 Lorenz63 trajectories of 200 points; the overrides that the small dataset forces are listed in the file. Unit 3: the dataset is standardized by `Coordinates.of` of itself, in place of the removed `standardize()` without arguments. Unit 5: the two neighborhood methods get a table from `build_neighbor_table` with their `selection` block as written; `train` takes a loader key split from the model's seed; the efficient method's override is 2 centers in place of `loader_cache_path`; a new fast test checks that the efficient method's centers times one more than its neighbors equal vanilla's batch size, as the method files are written. Unit 7: each method's loss is a `Loss`, and its `check` passes on the method's model and loader. | | |
| `src/neighborwatch/data/dataset.py` — unit 3: `TimeSeriesDataset` is a frozen dataclass of NumPy arrays with the fields `t`, `u`, `period`, `lyapunovs`, `coordinates` and `content_hash`, which `hash_trajectories(t, u)` computes at construction (SHA-256 over dtype, shape and C-order bytes of each array). `Coordinates` records the mean, the scale and the content hash of the set they come from; `standardize(coordinates)` replaces `standardize()`, `destandardize` and `apply_transform`. `add_noise(noise_std, *, seed)` takes an absolute standard deviation and a seed without default. `from_hdf5` raises when the stored `content_hash` disagrees with the arrays and computes it when the attribute is missing (A6). `split_along_time` and the `to_hdf5` TODO are deleted. After the review of unit 3: `add_noise` takes one integer or several as `seed`. | | |
| `src/neighborwatch/data/identity.py` — new, unit 3: `DatasetView` (`content_hash`, `num_trajectories`, `noise_level`, `noise_seed`, `coordinates`) with a 16-character `digest()`; `load_view(train_path, *, num_trajectories, noise_level, noise_seed)` standardizes the first `num_trajectories` clean trajectories by their own statistics and then adds noise of standard deviation `noise_level`; `apply_view(path, view)` returns a `ViewedSplit` of another split, `clean` and `noisy`, in the view's coordinates and with its noise. After the review of unit 3: `split_noise_seed` joins the noise seed with the content hash of the split's clean file, and `load_view` and `apply_view` draw with it, so two splits of one view get different noise (Joon's decision of 2026-12-01). | | |
| `src/neighborwatch/data/__init__.py` — unit 3: exports `Coordinates`, `DatasetView`, `ViewedSplit`, `load_view` and `apply_view`. | | |
| `scripts/training/train_baselines.py` — unit 3: the training set comes from `load_view` with `noise_seed` from the configuration, and the validation set is the noisy form of `apply_view` under the same view; the commented-out `time_slice` lines are removed. Unit 5: the loader key and the keys of the training and validation tables are split from `jax.random.key(cfg.model.key.seed)`; a method file with a `selection` block gets its training table from `load_or_build_table`, cached under `neighbor_tables/` beside the training file, and its validation table from `validation_table`. Unit 7: the loss is a `Loss`, and `check` runs on the model with the training and the validation loader before training (decision 10.12). | | |
| `scripts/training/configs/data/base.yaml` — unit 3: `noise_seed: 0`. | | |
| `scripts/analysis_lyapunov.py` — unit 3, load lines only: the noise relative to each split's own standard deviation is written out with `seed=0`, the old default, and the noisy training statistics become `Coordinates`; the order (noise, then standardization) is unchanged. | | |
| `scripts/analysis_sinkhorn.py` — unit 3, load lines only: as `analysis_lyapunov.py`. | | |
| `tests/conftest.py` — unit 3: the jaxtyping import hook strips `.py` from a clean-scope entry, so that a file entry names its module. | | |
| `tests/test_dataset_identity.py` — new, unit 3: the variance `1 + p**2` of each coordinate of a noisy training set within a bound derived from the number of points; the noise fixed by its seed and the clean split untouched; the content hash across a write and a load and under a change in the last bit; a different digest for each field of a view; a file whose stored hash disagrees raises. After the review of unit 3: a second file of the same shape gets other noise than the training set under one view. | | |
| `docs/datasets/lorenz63.md` — new, unit 3: the dataset record of the Lorenz63 files of the training configuration. After the review of unit 3: the noise seed of a split. | | |
| `scripts/training/configs/model/base.yaml` — after the review of unit 3: `key` is built by `jax.random.key` from `seed: 0`, in place of the integer `key: 0`. | | |
| `scripts/training/configs/training/vanilla.yaml` — after the review of unit 3: the run name reads `model.key.seed`. | | |
| `src/neighborwatch/neighborhood/noise.py` — method core. New, unit 4: `estimate_noise_level(u)` returns a `NoiseLevel` of two estimates, the median absolute deviation times 1.4826 of the second differences `(u[i-1] - 2 u[i] + u[i+1]) / sqrt(6)` and of the third differences `(-u[i-1] + 3 u[i] - 3 u[i+1] + u[i+2]) / sqrt(20)` along time, per trajectory and coordinate, averaged over both (decision 10.4). It replaces `estimate_noise_stdev` for the new route; `radius_selection.py` stays until unit 5 deletes it with the loader that imports it. | | |
| `src/neighborwatch/neighborhood/table.py` — method core. New, unit 4: `NeighborTable`, an `eqx.Module` of int32 `indices [centers, max_neighbors]` into the flattened training set and int32 `counts [centers]`, with the inner and outer radius and the two noise estimates as float64 scalars; unused slots hold the center's own index. | | |
| `src/neighborwatch/neighborhood/selection.py` — method core. New, unit 4: `SelectionSettings` (strategy `"annulus"` or `"nearest"`, `inner_multiplier` 8, `outer_fraction` 0.05, `max_neighbors` 256, `theiler_window` 50, `metric` `"full_state"`), which raises on an unknown strategy or metric; `find_outer_radius`, the radius at which the annulus holds `outer_fraction` of the points on average as `find_r_max` defines it, found by two histogram passes over chunked distances in JAX in place of the KD-tree sweep; `search_neighbors`, which fills a table at given radii, for every point as a center and a candidate, outside a Theiler window, with no truncation by a segment length (decisions 10.5 to 10.8); `build_neighbor_table(u, settings, *, key)`, which composes the three; and `SELECTOR_VERSION = 1`. After unit 5: the docstring of `find_outer_radius` no longer names the deleted `radius_selection.py`. | | |
| `tests/test_neighbor_selection.py` — new, unit 4: the noise estimate exactly zero on integer lines and within a derived sampling bound of the noise on lines plus Gaussian noise; the two orders more than 10% apart on a noisy sine at 8 points per period and within 5% at 100; unknown settings raise; on 4,000 Lorenz63 points, the radii against their definitions, both strategies against SciPy's KD-tree with the same filtering, the allowed range and the Theiler window of every stored neighbor, the nearest strategy leaving out only farther points, and `counts` against the valid slots. | | |
| `src/neighborwatch/neighborhood/cache.py` — method core. New, unit 5: `cache_key(view, settings)`, a digest of the view's digest, every field of `SelectionSettings` and `SELECTOR_VERSION`; `load_or_build_table(u, view, settings, cache_dir, *, key, build=build_neighbor_table)`, which reads `cache_dir/<key>/table.npz`, raises when its stored hash of `u` differs from the array passed in (R11), and otherwise builds and writes the table with that hash; `validation_table(u_validation, training_table, settings, *, key)`, which calls `search_neighbors` with the training table's radii and noise estimates. Only the training table is cached (decision 10.9). | | |
| `src/neighborwatch/neighborhood/radius_selection.py` — method core. Deleted, unit 5: `find_r_min` and `find_r_max` had no caller left once the old loader was deleted. | | |
| `src/neighborwatch/data/loaders.py` — unit 5, rewritten for the clean scope: `Batch`, an `eqx.Module` of `ts`, `centers`, `neighbors` (or `None`) and `valid`, is the one batch record. `SegmentLoader` takes an optional `NeighborTable` with `num_neighbors` and `neighbor_rollout_length`, computes at construction which stored neighbors have a full neighbor rollout after them, and draws `num_neighbors` of the eligible ones per center without replacement by the top scores of uniform random numbers; a center with fewer is not valid and gets its own segment as every neighbor. `init(key)` takes the key of the draws, and `aux_data` and `get_auxdata` are deleted. The batching strategies lose the default `random_seed`, and `batch_size` is an abstract property in place of an `AbstractVar`, which ty rejected against the narrower field types. | | |
| `scripts/training/configs/method/neighborhood.yaml` — unit 5: the loader is `SegmentLoader` with `neighbor_rollout_length` equal to the segment length, as the old truncation was; `r_min_kwargs` and `r_max_kwargs` become a `selection` block of `SelectionSettings` with the strategy `annulus` and every other field written out at its default. Unit 7: `loss_fn` targets `Loss` with the terms `trajectory` and `neighborhood` (the MMD discrepancy at the bandwidths `(0.2, 0.5, 0.9, 1.3)`), weights 1.0 and 100, and the propagation `second_order`; `subsavedir` reads the weight from `default_weights` and resolves to the same string. | | |
| `scripts/training/configs/method/efficient_neighborhood.yaml` — unit 5: as `neighborhood.yaml`, and the batch-splitting rule of the old loader written out as 64 centers with 31 neighbors (decision 10.23); `efficient_neighborhood` and `loader_cache_path` are deleted. Unit 7: as `neighborhood.yaml`, with `include_neighbors: true` on the trajectory term (decision 10.17). | | |
| `tests/test_neighbor_cache.py` — new, unit 5: a change of any field of the view or the settings, or of the selector version, changes the cache key; a second call reads the cache without a build; a cache of other data raises; the validation table carries the training radii; a key fixes the draws; a center is valid exactly when it has enough eligible neighbors, and its drawn neighbors are distinct stored ones with a full neighbor rollout after them; over 20,000 draws for one center every eligible neighbor is drawn with a count within five binomial standard deviations of uniform. | | |
| `src/neighborwatch/losses/propagation.py` — method core. New, unit 6: the content of `NeuralNeighborhoodFlow` and of the branches of `NeighborhoodMSELoss.propagate_neighborhood` as three functions of one signature, `(model, ts, center0, neighbors0) -> (centers, neighbors)`: `second_order` and `first_order` solve the variational equations of the private `_VariationalEquations` with the arithmetic of `NeuralNeighborhoodFlow.vector_field`, taking every solver setting from `model.solver` (`max_steps` and `throw` included, in place of the literal `max_steps=8192`); `exact` predicts the center and its neighbors together with `exact_neighbor_solve`. `Propagation` pairs each function with the model class it needs, `PROPAGATIONS` maps the three names to them, and `get_propagation` raises on an unknown name. Unit 7, method core: the docstring of `_VariationalEquations` names the submitted method at `3b12b0d` in place of the deleted `NeuralNeighborhoodFlow`. | | |
| `src/neighborwatch/losses/discrepancies.py` — method core. New, unit 6: `AbstractNeighborhoodDiscrepancy`, called on the predicted and observed neighbors and centers at one time; `MMDDiscrepancy(bandwidth)`, `maximum_mean_discrepancy` on the neighbor positions with the centers ignored, as the inner `neighborhood_loss` of the old classes; `PairedDisplacementDiscrepancy`, the mean squared difference of paired displacements (assumption A2), which Joon has not prototyped. | | |
| `src/neighborwatch/losses/prediction.py` — method core. New, unit 6: `Prediction`, an `eqx.Module` of `centers`, `neighbors` and `neighbors_exact`, and `rollout(model, batch, propagation, neighbor_rollout_length, *, exact_neighbors)`, which builds it once per batch by the route of `NeighborhoodMSELoss.__call__`: the propagation over the neighbor rollout, then the centers continued by `model.predict` from their last propagated state; without a propagation, the centers predicted from their first state. With the propagation `exact`, `neighbors_exact` is the array of `neighbors` (decision 10.23); otherwise each neighbor is predicted on its own over its center's times. Unit 7, method core: `Prediction` gains `jacobians [batch, dim, dim]` or `None`, and `rollout` a keyword `jacobians` that fills it with the model's Jacobian at the first observed state of each segment and raises for a model that is not an `AbstractJacobianModel` (decision 10.12); the docstring no longer names the deleted `NeighborhoodMSELoss`. | | |
| `src/neighborwatch/losses/terms.py` — method core. New, unit 6: `AbstractTerm` with the abstract properties `needs_neighbors`, `needs_exact_neighbors` and `model_requirement`; `TrajectoryTerm(include_neighbors=False)`, the trajectory loss of `NeighborhoodMSELoss`, and with `include_neighbors` the mean over centers and neighbors of each one's mean squared error, as `EfficientNeighborhoodMSELoss` computes (decision 10.17); `NeighborhoodTerm(discrepancy)`, the neighborhood loss: the mean over times and the masked mean over centers of the discrepancy. Unit 7, method core: `AbstractTerm` gains the abstract property `needs_jacobians`, false for the two terms above; `UnconditionalRegularization(bandwidth)` and `ConditionalRegularization(bandwidth)`, the `mmd1` and `mmd2` of `DySLIMLoss`: at each time the MMD of `maximum_mean_discrepancy` between the predicted centers and the observed initial states, or the observed centers at that time, averaged over the times (decision 10.18); `JacobianMatchingTerm(targets)`, the Jacobian loss of `JacobianMatchingMSE`, which reads `Prediction.jacobians` and requires an `AbstractJacobianModel`, with `true_system_targets(system)` as its one target provider (decision 10.19); the docstring of `TrajectoryTerm` no longer names the deleted class. | | |
| `src/neighborwatch/losses/loss.py` — method core. New, unit 6: `Loss(terms, default_weights, propagation, neighbor_rollout_length)`, which raises on different names of terms and weights, on an unknown propagation, and unless the propagation and the neighbor rollout length are given exactly when a term needs neighbors; `compute_terms(model, batch)` returns the values by term name and an empty dictionary of further scalars; `__call__(model, batch, weights=None)` returns the sum of weight times value and the two dictionaries merged; `check(model, loader)` raises, naming every term whose needs the model or the loader does not meet. Unit 7, method core: `needs_jacobians`, which `compute_terms` passes to `rollout`. | | |
| `src/neighborwatch/losses/__init__.py` — new, unit 6: exports the public names of the four modules; module docstring. Unit 7: exports the three new terms, `JacobianTargets` and `true_system_targets`. | | |
| `tests/test_losses.py` — new, unit 6: each discrepancy zero on equal arguments; the total equal to the weighted sum of the terms for weights drawn by Hypothesis; the trajectory term of a rotation on data offset by a constant `c` equal to `mean(c**2) * (T - 1) / T`, at times where the rotation turns by 60 degrees; `second_order` against `exact` for the quadratic Lorenz63 field; the error ratios near 4 and 8 for `first_order` and `second_order` when the displacements halve; the shared exact neighbor solve; `Loss.check` and the constructor raising. Unit 7: `rollout` called with `jacobians=False`; both DySLIM regularizations zero on a batch that is the same at every time with a model that holds its state; the Jacobian matching term zero for the Lorenz63 field wrapped as a model against its own targets, and equal to `mean((A - B)**2)` for two linear fields drawn by Hypothesis; the loader of the check test moves to `_segment_loader`. | | |
| `src/neighborwatch/training/vanilla.py` — unit 7: `make_step_fn` takes a `Loss`, and its three loss calls are `loss(model, batch)` without `args_`, which `metric_fn` still receives. | | |
| `scripts/training/configs/method/vanilla.yaml` — unit 7: `loss_fn` targets `Loss` with the one term `trajectory` at weight 1.0. | | |
| `scripts/training/configs/method/dyslim.yaml` — unit 7: `loss_fn` targets `Loss` with the terms `trajectory`, `unconditional` and `conditional` at weights 1.0, 1 and 100, the two regularizations at the bandwidths `(0.2, 0.5, 0.9, 1.3)`, the default of `maximum_mean_discrepancy` that `DySLIMLoss` used; `subsavedir` reads the weights from `default_weights` and resolves to the same string. | | |
