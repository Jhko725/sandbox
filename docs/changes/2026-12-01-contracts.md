---
type: change
status: merged
updated: 2026-12-02
sources:
  - "../plans/2026-12-01-contracts.md"
  - "../plans/2026-12-01-contracts-round-2.md"
---

# Change: `contracts`

## Summary

The branch gives every method of `neighborwatch` one model interface, one dataset
identity, one neighbor table and one way to compose a loss. It implements units 0 to 8
of the plan [`2026-12-01-contracts.md`](../plans/2026-12-01-contracts.md).

- **The model** is one of three rungs over the base class `AbstractVectorField`, and
  every prediction starts from a context and uses the model's own `SolverConfig`
  ([ADR-0002](../decisions/0002-model-contract.md)).
- **The dataset** is a clean file with a content hash and a view that names the
  trajectory count, the noise level, the noise seed and the coordinates
  ([ADR-0003](../decisions/0003-dataset-identity.md)).
- **The neighbors** of every center are a fixed-shape table, built by one function,
  cached under a key of its inputs, and drawn from by one loader that yields one batch
  record ([ADR-0004](../decisions/0004-neighbor-table.md)).
- **The loss** is a set of named weighted terms over one shared prediction, and every
  method is a configuration of it ([ADR-0005](../decisions/0005-loss-of-terms.md)).

The submitted losses compute what they computed: on one fixed batch, each old loss
class and its new configuration agree to 2.2e-16 relative or better (*Tests*). What a
training run sees did change, on Joon's decisions: the noise estimate, the Theiler
window, the stored subset of the annulus, the draws without replacement, the noisy
validation data, and the step bound of the solver. The training script ran after every
unit, which a bridge test checks with two steps of each method.

**Round 2** applies Joon's review of round 1 (`7d79038`), as planned in
[`2026-12-01-contracts-round-2.md`](../plans/2026-12-01-contracts-round-2.md). The four
bullets above describe round 1; round 2 changed them as follows, and the four ADRs are
amended to the present design.

- **One solve route.** `SolverConfig`, `solve_ode` and `solve_ode_batch` are in
  `continuous/solve.py`, which is the only module that calls diffrax. The variational
  equations are one vector field, `VariationalEquations`, whose state is the pair of
  the center and the displacements, and the losses and the Lyapunov functions solve it
  with `solve_ode`.
- **The dataset is the file as loaded.** `DatasetView` owns the trajectory count, the
  standardization and the noise, and hands out arrays. The loader takes arrays. The
  generation script builds `TimeSeriesDataset` objects and saves them with `to_hdf5`.
- **Neighbor selection** has no module constant and no padding of its own, a table
  saves and loads itself, and the cache key reads the PRNG key under the strategy
  `annulus`.
- **The loss interface is smaller.** `evolve_neighborhood` dispatches on a method name,
  `AbstractTerm` carries the defaults of a term, and `JacobianMatchingTerm` takes the
  true system.

Round 2 changed no value that a loss computes and no neighbor table at the default
settings (*Tests*). It did change every cache key of a neighbor table, and a stored
file without a content hash no longer loads, so the stored data must be regenerated
before `train_baselines.py` runs on them (*Open issues*).

**Round 3** applies Joon's review of round 2 (`79f5d0e`). Joon settled its design in the
session of 2026-12-02, and the round has no plan document. It changed the following,
and ADR-0003 to ADR-0005 are amended to the present design.

- **A dataset has one time axis and read-only arrays.** The trajectories share `t`,
  and a write through the dataset raises. `generate_ode_dataset` solves from states
  on the attractor, and the generation script and the tests both call it.
- **No function holds solver settings of its own.** `calculate_lyapunov` and
  `one_step_jacobian` take a required `SolverConfig`.
- **The noise estimate is one number,** at an order that the caller names, and the
  neighbor table stores its radii and no noise.
- **The model class of an evolution method is stated once,** by
  `required_model_class`.
- **The tests lost three tests of little content,** the neighbor tests are two files,
  and `misc.py` is removed.

Round 3 changed no neighbor table and no state of a test dataset (*Tests*). It did
change every content hash, and with it the noise of every view, and every cache key
of a neighbor table. No stored file carried a hash yet, so the regeneration that round
2 already asked for covers the change.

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

**Unit 1, decisions taken in the unit.** Confirmed by Joon on 2026-12-02.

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

**Unit 2, decisions taken in the unit.** Confirmed by Joon on 2026-12-02.

- `predict` solves at the last context time followed by the target times and drops the
  first row.
- `context_length` of `NeuralODE` is a static keyword-only field with the default 1,
  which is the form ty accepts; `NeuralODE` also carries a static `dim`.
- The evidence grep of item 2.1 prints `SolverConfig.stepsize_controller`, which its
  pattern `def step` matches; the `step` method is gone.

**Unit 3, decisions taken in the unit.** Confirmed by Joon on 2026-12-02.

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

**Unit 4, method core (R1): neighbor selection.** `neighborhood/noise.py`,
`selection.py` and `table.py` are new and replace `radius_selection.py` and the
selection half of `neighborhood.py`. Three decisions of Joon's change what a run sees:
the noise estimate by second differences with a MAD scale in place of the spline fit
(10.4), the nearest-neighbor strategy beside the annulus (10.5), and the Theiler window
of 50 steps (10.6). The annulus strategy also stores at most 256 neighbors per center,
a uniform random subset (10.7).

**Unit 4, decisions taken in the unit.** Confirmed by Joon on 2026-12-02.

- `find_outer_radius` keeps the definition of the old `find_r_max`: the mean over all
  centers of the number of points at a distance between the inner radius and `r`, the
  center excluded and no Theiler window applied, equals `outer_fraction` times the
  number of points. It finds `r` by two histogram passes of 1,024 bins over all pairs
  and a linear interpolation in the final bin. The old route swept 15 radii from
  `r_max_init`.
- `search_neighbors` is the search with given radii, which `validation_table` calls.
- The annulus draw folds the key with the index of each center, so the table does not
  depend on the chunk size.
- `SelectionSettings` also rejects an `outer_fraction` outside (0, 1), a
  `max_neighbors` below 1 and a negative `theiler_window`; both drivers raise when
  `jax_enable_x64` is off (rule R4).
- `radius_selection.py` stayed until unit 5. The plan deleted it at the end of unit 4,
  while the old loader, which unit 5 deletes, still imported it.
- The tests use a sine with Gaussian noise of 0.01 for the comparison of the two noise
  estimates, a Theiler window of 5 steps, and `scipy.spatial.KDTree` as the oracle.
  A pure sine at 100 points per period cannot pass "agree within 5%"; on the
  1,000-point fixture no pair 20 or more steps apart lies in the annulus; ty does not
  resolve `cKDTree`, and `KDTree` is the same implementation since SciPy 1.6.

**Unit 5, method core (R1): the loader.** `NeighborhoodSegmentLoader`,
`sample_neighbor_inds`, `AdjacencyMatrix`, `_build_adjacency_matrix` and
`save_loader_cache` are deleted from `neighborhood/neighborhood.py`, and
`radius_selection.py` with them. The old loss classes read the fields of `Batch` in
place of tuples, at three places in `loss_functions.py` and two in `neighborhood.py`.
`neighborhood/cache.py` is new.

**Unit 5, decisions taken in the unit.** Confirmed by Joon on 2026-12-02.

- `BaseTrainer.train` takes a keyword-only `key` and splits it for the two loaders.
  The calls of `loader.init` are in `training/base.py`, so the edit went there and not
  into `training/vanilla.py`, which the plan named.
- `train_baselines.py` splits the keys of the table, the validation table and the
  loaders from `jax.random.key(cfg.model.key.seed)`, the root that also initializes
  the model, until `runner` brings one run seed.
- The cache directory is `neighbor_tables/` beside the training file (A7). Only the
  training table is cached.
- A center is valid with at least `num_neighbors` eligible neighbors, as the plan says;
  the old test was a count above `num_neighbors`. The neighbors of an invalid center
  are replaced by the center itself, as in the old fallback, and the masked mean leaves
  them out.
- `neighbor_rollout_length` is `${.segment_length}` in both method files, 5 and 11,
  the length that the old truncation used.
- `AbstractBatching.batch_size` is an abstract property and the two strategies store
  `_batch_size`, which is the form that ty and equinox both accept. The batching
  strategies lost the default `random_seed` (R12).
- `inner_multiplier` is written `8.0` in the method files, since the field is a float.

**Units 6 and 7, method core (R1): the loss.** `losses/` is new and carries the content
of `NeighborhoodMSELoss`, `EfficientNeighborhoodMSELoss` and `NeuralNeighborhoodFlow`
(unit 6) and of `MSELoss`, `DySLIMLoss` and `JacobianMatchingMSE` (unit 7). Unit 7
deleted `loss_functions.py` and `neighborhood/neighborhood.py` after the transition
check. `PairedDisplacementDiscrepancy` is method-core code that Joon has not prototyped
(A2): the mean squared difference between the predicted and the observed displacement
of each neighbor.

**Decisions of section 10 that are not ADRs.**

- **10.14, preserved behaviors.** The means over time include the initial step, the
  MMD is a V-statistic, and its bandwidths are fixed. Changing any of them shifts every
  number and is a method decision (finding F15).
- **10.15.** A discrepancy receives the positions of the neighbors and of the centers.
  `MMDDiscrepancy` uses the neighbor positions only, as the submitted method does.
- **10.16.** A loss has the rollout length of its batch and a neighbor rollout length.
  With neighbors, the centers come out of the joint solve of the propagation for the
  neighbor rollout and are continued from its last state, as in the old classes. The
  plan's wording, centers by `model.predict`, would differ from that at the solver's
  tolerance and fail the transition check.
- **10.17.** `EfficientNeighborhoodMSELoss` is `TrajectoryTerm(include_neighbors=True)`.
  When the segment is longer than the neighbor rollout, the term averages each center
  over the segment and each neighbor over the neighbor rollout; the old class required
  equal lengths.
- **10.18.** DySLIM is `UnconditionalRegularization` and `ConditionalRegularization`,
  with the estimator of the authors' code (finding F13).
- **10.19.** `JacobianMatchingTerm(targets)` with the provider
  `true_system_targets(system)`. Estimated targets are deferred to the roadmap's open
  topics.
- **10.21.** No goldens are kept. The transition check ran once on one fixed batch,
  and its table is in *Tests*.
- **10.23.** The efficient method is `batch_size: 64` and `num_neighbors: 31` in its
  method file, with a test of 64 × (31 + 1) against the batch size of Vanilla, and one
  shared exact neighbor solve under the propagation `exact`.

**Units 6 and 7, decisions taken in the units.** Confirmed by Joon on 2026-12-02.

- `Prediction` and `rollout` are in `losses/prediction.py` and not in `loss.py`, which
  would import `terms.py` in a circle.
- The method that the plan calls `Loss.terms` is `Loss.compute_terms`, because the
  field is named `terms`.
- With `include_neighbors`, the exact neighbor solve uses the times of each center;
  the old class used the times of the first center for every neighbor. The trajectory
  term moved by 2.2e-16 relative on the batch of unit 6.
- Every setting of a propagation's solve comes from `model.solver`, in place of the
  literal `max_steps=8192` of the old flow, which is the value of `neuralode.yaml`.
- The model's Jacobians reach `JacobianMatchingTerm` through an optional field
  `jacobians` of `Prediction`, which `rollout` fills at the first observed state of
  each segment when a term declares `needs_jacobians`. A term then stays a pure
  function of the prediction and the batch (10.12). The orchestrator chose this form.
- `exact_neighbor_solve`, `Propagation`, `PROPAGATIONS` and `get_propagation` are
  public. The exact propagation needs an `AbstractDynamicsModel` only.
- `Loss.check` also raises when the loader's neighbor rollout is shorter than the
  loss's, and it reports every unmet need in one error. The constructor raises unless
  a propagation and a neighbor rollout length are given exactly when a term needs
  neighbors.
- The bandwidths are tuples built in the YAML (`builtins.tuple`), since the field is
  static, and each `Loss` carries `_convert_: all`.
- The logged names are the term names. Nothing in `src` or `scripts` read an old log
  key by name; the checkpoint metric reads `loss_train` and `loss_validation`.
- `training/vanilla.py` dropped `args_` from the two loss calls only.
- The trajectory-term test uses a rotation in two dimensions at times where each turn
  is 60 degrees. For a general linear field the plan's value does not hold, because
  the model starts from the shifted point.

**The plan's assumptions.**

- A1 to A3 and A8 are Joon's decisions. The bridge test is A1; A2 is the paired
  displacement discrepancy above.
- **A3, the clean scope.** `continuous`, `models`, `data`, `neighborhood` and `losses`
  are in the `clean` list as directories. While a directory still held a file of the
  old code, its new files joined one by one (`data` in unit 3, `neighborhood` in unit
  4), which needed one fix in `tests/conftest.py`. Confirmed by Joon on 2026-12-02.
- **A4, names.** `AbstractVectorField`, `SolverConfig`, `DatasetView`, `NeighborTable`,
  `SelectionSettings`, `Batch`, `Prediction`, `Loss` and the file names are the
  plan's. Confirmed by Joon on 2026-12-02.
- **A5.** `solve_ode(field, ts, u0, config)` is the one solve route, and `predict`
  calls it with the model's `SolverConfig`. Confirmed by Joon on 2026-12-02.
- **A6.** A file without a stored hash gets its hash on load. Confirmed by Joon on 2026-12-02.
- **A7.** The table is an `.npz` of NumPy arrays under a directory named by the cache
  key, with int32 indices and counts. Confirmed by Joon on 2026-12-02.

**Whether the change can be undone.** Each unit is one commit and reverts alone in the
reverse order of the units. A checkpoint written before the branch does not load after
it, and a cache written by the old loader is not read.

**Round 2.** The paragraphs from here to *Bugs fixed* are about round 2. It is planned in
[`2026-12-01-contracts-round-2.md`](../plans/2026-12-01-contracts-round-2.md), whose
section 10 lists Joon's decisions of 2026-12-01. Decisions 10.1, 10.3 to 10.7, 10.9,
10.11, 10.12, 10.15 to 10.18 and 10.21 amend ADR-0002 to ADR-0005. The paragraphs below
record the rest, the edits of the method core, and what the units decided on their own.

**Claude's commits in a local clone.** The session ran in Joon's local clone, where the
git identity is his. Its first commit, `9bfc452`, was therefore authored under his name,
and `check-changes` read the rows that it added to Round 2 as a review by Joon. Joon
chose on 2026-12-01 to repair the check and not the history: `review_commits` now also
takes a `Co-Authored-By` trailer with Claude's email as the mark of a commit that Claude
wrote (`104f27b`), and every later commit of the round is authored as
`Claude <noreply@anthropic.com>` with `--author`. Rejected: retitling the round as
starting from `9bfc452`, which would record that commit as his review.

**The method core (R1).** Four units and one follow-up commit by Claude touch it.

- **Unit 2** (`cb3ecb8`) adds `continuous/variational.py`, which R1 now names, and
  removes the class and the solve of `losses/propagation.py`. The arithmetic of
  `VariationalEquations.vector_field` is that of the removed `_VariationalEquations`,
  line for line.
- **The state of the variational equations** (`a9e18cd`). Unit 2 built the flat state
  of decision 10.4, with `pack` and `unpack`. Joon decided in the session that the
  state is the pair `(center, displacements)` and that `dim` is the `dim` of the inner
  field, because every caller packed before a solve and unpacked after it.
  `AbstractVectorField.vector_field` and `solve_ode` are annotated for an array or a
  pytree of arrays. Rejected: the flat state; a stacked state of shape
  `[1 + K, dim]`, which is not `[dim]` either and still needs slicing; `einops.pack`,
  which would carry a shapes object to replace two slices.
- **Unit 3** (`a799c80`) renames `losses/propagation.py` to `losses/evolution.py` and
  rewrites the declarations of `losses/terms.py`. No term changes what it computes.
- **Unit 4** (`446c1ef`) replaces the hash helper of `neighborhood/cache.py` by
  `hash_arrays`, which is the same algorithm on one array. Unit 5 did not need to edit
  the file.
- **Unit 7** (`58b119a`) rewrites the histogram and the search of
  `neighborhood/selection.py`. At the default settings the tables are equal to those
  before (*Tests*).
- **Unit 8** (`b5ddf7e`) moves the functions of `neighborhood/cache.py` into
  `NeighborTable`, `SelectionSettings` and `neighborhood/selection.py`, and deletes the
  file. The search is unchanged.

**Decisions of section 10 that are not ADR amendments.**

- **`misc.py`** (10.2). `calculate_lyapunov` is in `analysis/lyapunov.py`, and the
  batched prediction is `predict_batch(model, t, u0_batch, *, batch_size)`.
  `load_experiment` waits for `runner`.
- **Defaults on `AbstractTerm`** (10.8). A term on the predicted centers is the
  default, and `_CenterTerm` is gone. Rejected: a base class for center terms.
- **Two tests** (10.10). The weighted-sum test is deleted, because it compared a
  formula with a copy of itself. The rotation test is replaced by a model with a zero
  vector field, for which the trajectory term is `mean(c**2) * (T - 1) / T`.
- **A view hands out arrays** (10.14). `SegmentLoader` takes `t` and `u`, and knows
  nothing of views. Rejected for now: dicts or small modules as the loader's input.
- **Regeneration** (10.20). Joon regenerates the stored data after the merge. The round
  makes the script ready and tests it in memory.
- **Methods in place of `cache.py`** (10.22). `NeighborTable.save` and `load`, and
  `SelectionSettings.cache_key`.
- **`ode_term` and `one_step_jacobian`** (10.26) are Joon's edits of `7d79038`.
- **The loader's redesign** (10.24) is deferred to the handoff of `runner`.

**The plan's assumptions.** Each is the planning session's, and none was changed in the
round. Confirmed by Joon on 2026-12-02.

- **B1** names the plan `docs/plans/2026-12-01-contracts-round-2.md`.
- **B2.** This change document continues, and the work is Round 2 from `7d79038`.
- **B3.** `utils/hashing.py` holds `hash_arrays`, and a test pins it to the digest of
  the former `hash_trajectories`.
- **B4.** `TimeSeriesDataset.downsample` stays, for the two analysis scripts.
- **B5.** The analysis scripts keep the literal noise seed 0.
- **B6.** `solve_ode` passes `ts` to `SolverConfig.stepsize_controller`, so a
  configuration with `dt0`, `rtol` and `atol` all `None` steps to the times `ts`.
- **B7.** `load_or_build_table` and `validation_table` are functions of
  `neighborhood/selection.py`.
- **B8.** `ode_term` stays public.
- **B9.** The model class that an evolution method needs is the private function
  `_model_requirement` of `losses/evolution.py`, which `Loss` reads.
- **B10.** `transforms/` is in the clean scope.
- **B11.** The orchestrator stops for Joon once, after this documents unit.
- **B12.** The roadmap lists the units of the round as a second table of *Branch 3*.
- **B13.** The bibliography keys are the plan's. Rössler's name is written in Unicode,
  where the plan wrote LaTeX, because the generator of `references.md` decodes none.

**Decisions taken in the units.** Confirmed by Joon on 2026-12-02.

- **Unit 0.** F11 and F12 are placed in number order in the findings table, between
  F10 and F13, where their date keeps the table chronological.
- **Unit 1.** `solve_ode_batch` is not jitted itself; it maps the jitted `solve_ode`.
  The evidence grep of item 1.4 matched the unrelated `diffeqsolve_batch` in
  `lyapunov_nonlinear`, which unit 2 removed.
- **Unit 2.** `lyapunov_naive` and `lyapunov_gr` take a required `SolverConfig`, where
  they had defaults of `rtol = atol = 1e-6`. `lyapunov_nonlinear` takes
  `(ode, u0, t, config, key, ...)` and solves as one `vmap`. The Lyapunov test starts
  at the origin of a linear field, because a growing state made the adaptive solve
  without a step bound run without end. The plan asked that `lyapunov_gr` on Lorenz63
  agree with the code before the unit to a relative 1e-12. It does over a span of 5 and
  not over a span of 20 (*Tests*). The orchestrator read the difference as rounding
  that the chaotic dynamics amplify, and committed on that reading.
- **Unit 3.** `evolve_neighborhood` raises `ValueError` when a method of the
  variational equations gets a model that is not an `AbstractVectorFieldModel`; before,
  only `Loss.check` caught it. `Loss.__init__` rejects an unknown method by calling
  `_model_requirement`. `TOL["weighted_sum"]` is removed with its only test.
- **Unit 4.** `to_hdf5` raises when `period` or `lyapunovs` is `None`, since the layout
  stores both and `from_hdf5` reads both. `TransformedODE.dim` is a static field set by
  the constructor, because ty rejects the property. `AbstractBijection.__call__` and
  `inverse` are annotated for float arrays. The script's two lines that named
  `hash_trajectories` follow the rename, under the plan's rule for a forced edit.
  `_segment_loader` of `tests/test_losses.py` builds zeros and not Lorenz63 data, so
  item 4.4 does not apply to it.
- **Unit 5.** `SegmentLoader` raises when `t` and `u` disagree in shape.
  `DatasetView.clean` standardizes through the JAX bijection and raises when
  `jax_enable_x64` is off (R4). `DatasetView` raises on a negative noise level. The
  arrays of a view are read-only copies. The digest of a view changed value, because
  the `source` of a `Standardization` hashes the states alone, where `Coordinates`
  hashed the times and the states.
- **Unit 6.** The work is `generate_datasets`, which takes plain arguments. It raises
  when no split is named `train`. The Lyapunov spectra come from `calculate_lyapunov`,
  which solves at `rtol = atol = 1e-7` without a step bound, where the script used the
  tolerances of the system file (`1e-8` and `1e-10` in all five) and 4096 steps. The
  test loads the script by its path. The script's progress prints are gone.
- **Unit 7.** `find_outer_radius` takes `radius_bins` as a required keyword, so that the
  default lives in `SelectionSettings` alone. The tests convert each table to NumPy
  leaves once, because the helper `stored` indexed JAX arrays once per center.
- **Unit 8.** `NeighborTable.save` passes `allow_pickle=False` to `np.savez` by name,
  which keeps ty from matching the field arrays to that parameter.

**Whether round 2 can be undone.** Each unit is one commit and reverts alone in the
reverse order of the units. Three changes outlast a revert of the code. A neighbor
table cached before the round is not read, since `SELECTOR_VERSION` is 2 and the digest
of a view changed. A stored file without a content hash does not load. A file that the
new script writes carries one period for its three splits.

**Round 3.** The paragraphs from here to *Bugs fixed* are about round 3. Joon made every
decision below in the session of 2026-12-02, in answer to numbered questions, so none
carries the unconfirmed marker.

**The method core (R1).** Three commits by Claude touch it, on Joon's word in that
session that Claude makes these edits.

- **`b583315`** removes one trailing space from the docstring that Joon added to
  `continuous/variational.py`.
- **`00124d3`** renames `_model_requirement` to `required_model_class` in
  `losses/evolution.py` and has `evolve_neighborhood` check its model against it.
  `losses/loss.py` and `losses/__init__.py` follow the name.
- **`be9d8b8`** rewrites `estimate_noise_level` in `neighborhood/noise.py`, removes
  the noise fields of `NeighborTable`, and removes the arguments `noise` and `build`
  in `neighborhood/selection.py`.

No commit changes what a loss or the neighbor selection computes. The tables of the
fixture are equal before and after (*Tests*).

**The dataset.**

- **One time axis.** `TimeSeriesDataset.t` has the shape `[time]`. The rejected design
  kept a copy of the times per trajectory, which the file never stored and `to_hdf5`
  refused to write when the copies differed. The cost is that a dataset whose
  trajectories have different times cannot be represented.
- **Read-only views.** The dataset stores views of `t` and `u` with the write flag
  off, without a copy, and the caller's arrays keep their flag. The rejected design
  left the dataset writable and had `DatasetView` copy its arrays through `_read_only`,
  so a write to `dataset.u` left the content hash stale. `view.clean` is read-only
  because NumPy's view of a JAX array is, which a test checks.
- **A map-style dataset.** `__len__`, `__getitem__` and `trajectory_length` stay, on
  Joon's word. The class has no `Sequence` base class, which would add `index`, `count`
  and `__contains__` over tuples of arrays.
- **`generate_ode_dataset` without a burn-in.** The generation script needs the
  burned-in states before it knows the times, because the period is estimated from
  them. A function that ran the burn-in itself could therefore not serve the script,
  and each of the two callers now runs its burn-in as one call of `solve_ode_batch`.
- **`Standardization` keeps writable leaves** (*Open issues*).

**Solver settings.** `calculate_lyapunov` and `one_step_jacobian` take a required
`SolverConfig`. The rejected design was a default config in the signature, under which
the generation script ignored the tolerances of its system file. `analysis_lyapunov.py`
names the tolerances of the system files, so that the spectrum of a model and the stored
spectrum of the system are computed alike; the rejected choice was the model's own
`solver`.

**The model class of an evolution method.** `required_model_class` is public because
`losses/loss.py` reads it. Joon considered one strategy class per method, which would
hold the computation and the requirement together, and left it until a fourth method
asks for it: round 2 had just removed `Propagation` and its registry.

**The noise estimate.**

- **One number at an order.** `estimate_noise_level(u, *, order)` replaces the record
  `NoiseLevel`. The order is a required keyword, and `build_neighbor_table` passes 2.
  The rejected alternatives were a default of 2 and a field of `SelectionSettings`,
  which nothing varies yet.
- **`np.diff`.** The rejected alternative was a loop over the binomial coefficients
  that reproduces the arithmetic of the code before bit for bit. On the fixture the
  estimate at order 2 is bit-equal anyway, and the one at order 3 moves by a relative
  1.8e-15 (*Tests*).
- **No noise in the table.** The estimate of a training table is its inner radius
  divided by the inner multiplier. An optional field was rejected: a `None` leaf does
  not survive `np.savez` with `allow_pickle=False`.
- **The comparison of two orders lives in the tests.** Joon may revive it in the
  package for sparser datasets.

**The tests.** `test_standardization_of_its_own_source` asserted the zero mean of
standardized data, which no test asserts now; its other assertions are covered by the
law of the noisy variance, the test of the statistics source and the new round-trip
law. `load_or_build_table` lost the parameter `build`, which existed for one test.

**Whether round 3 can be undone.** Each commit reverts alone in the reverse order of
the commits. Two changes outlast a revert once the data are regenerated: the content
hash of a file is the hash of one time axis and the states, and a neighbor table is
cached under `SELECTOR_VERSION` 3.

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

**Unit 4** (`c82a258`). `uv run just test dev tests/test_neighbor_selection.py` gives
`14 passed`. The table equals the result of a KD-tree query followed by the same
filtering on a small Lorenz63 set. Three planted errors each failed tests: an exclusive
Theiler window, a loosened inner radius, and `sqrt(5)` for `sqrt(6)`.

**Unit 5** (`98e4751`). `uv run just test dev tests/test_neighbor_cache.py` gives
`8 passed`; the bridge test gives `4 passed`, with the `selection` blocks as the method
files write them, under which about 37% of the centers of its 4 × 200 dataset are
valid. `train_baselines.py` itself was not run, since no data file is in the clone; the
bridge test copies its wiring except for the cache path.

**Unit 6** (`6585754`). `uv run just test dev tests/test_losses.py` gives `8 passed`.
On one batch of 8 centers, 8 neighbors and 11 steps, `NeighborhoodMSELoss` at
`taylor_order` 2, 1 and `None`, each at a neighbor rollout of 11 and of 5, equals its
`Loss` configuration digit for digit; the efficient class agrees to 2.2e-16.

**Unit 7** (`5a770a9`). `tests/test_losses.py` gives `11 passed`. The `subsavedir` of
each method file resolves to the same string as before.

**The transition check** (plan, item 7.3), run by the implementer of unit 7 before the
deletions, with a script that is not committed. The batch has 8 centers, 8 neighbors
and 11 steps of standardized Lorenz63 (4 trajectories, a step of 0.01), from a
`SegmentLoader` with an annulus table; all 8 centers are valid. The model is
`build_neural_ode(3, 64, 3, gelu)` with the solver of `neuralode.yaml`, the true system
is the standardized Lorenz63, and each neighborhood weight is 100. The largest relative
difference is 2.17e-16, against the bound of 1e-10.

| Old class and new configuration | Quantity | Old | New | Relative difference |
|---|---|---|---|---|
| `MSELoss`, vanilla | total | 0.25637427517752009 | 0.25637427517752015 | 2.17e-16 |
| `MSELoss`, vanilla | trajectory | 0.25637427517752009 | 0.25637427517752015 | 2.17e-16 |
| `DySLIMLoss(1, 100)`, dyslim | total | 47.514706687229236 | 47.514706687229236 | 0 |
| `DySLIMLoss(1, 100)`, dyslim | trajectory | 0.25637427517752015 | 0.25637427517752015 | 0 |
| `DySLIMLoss(1, 100)`, dyslim | unconditional | 0.00032154745771856904 | 0.00032154745771856904 | 0 |
| `DySLIMLoss(1, 100)`, dyslim | conditional | 0.47258010864593997 | 0.47258010864593997 | 0 |
| `JacobianMatchingMSE(1.0)`, Jacobian matching | total | 67.711939761129813 | 67.711939761129813 | 0 |
| `JacobianMatchingMSE(1.0)`, Jacobian matching | trajectory | 0.25637427517752009 | 0.25637427517752015 | 2.17e-16 |
| `JacobianMatchingMSE(1.0)`, Jacobian matching | jacobian_matching | 67.455565485952292 | 67.455565485952292 | 0 |
| `NeighborhoodMSELoss(taylor_order=2)`, `second_order` | total | 169.12570976405198 | 169.12570976405198 | 0 |
| `NeighborhoodMSELoss(taylor_order=2)`, `second_order` | trajectory | 0.25637427517752015 | 0.25637427517752015 | 0 |
| `NeighborhoodMSELoss(taylor_order=2)`, `second_order` | neighborhood | 1.6886933548887448 | 1.6886933548887448 | 0 |
| `NeighborhoodMSELoss(taylor_order=1)`, `first_order` | total | 169.12699716578607 | 169.12699716578607 | 0 |
| `NeighborhoodMSELoss(taylor_order=1)`, `first_order` | trajectory | 0.25637427517752015 | 0.25637427517752015 | 0 |
| `NeighborhoodMSELoss(taylor_order=1)`, `first_order` | neighborhood | 1.6887062289060855 | 1.6887062289060855 | 0 |
| `NeighborhoodMSELoss(taylor_order=None)`, `exact` | total | 169.12563790778148 | 169.12563790778148 | 0 |
| `NeighborhoodMSELoss(taylor_order=None)`, `exact` | trajectory | 0.25637427517752015 | 0.25637427517752015 | 0 |
| `NeighborhoodMSELoss(taylor_order=None)`, `exact` | neighborhood | 1.6886926363260397 | 1.6886926363260397 | 0 |
| `EfficientNeighborhoodMSELoss`, efficient_neighborhood | total | 169.11121926434325 | 169.11121926434325 | 0 |
| `EfficientNeighborhoodMSELoss`, efficient_neighborhood | trajectory | 0.24188377546877843 | 0.24188377546877843 | 0 |
| `EfficientNeighborhoodMSELoss`, efficient_neighborhood | neighborhood | 1.6886933548887448 | 1.6886933548887448 | 0 |

**The full tier,** run once at `5a770a9` on 2026-12-01: `uv run just test` gives
`66 passed`, `uv run just test-slow` gives `4 passed`, and `uv run just check` exits 0.
The loss histories that `prune-and-fold` recorded in
[`verification.md`](../verification.md) are not compared, because the batch stream
changed (plan, section 7).

**Round 2.** The baseline at `7d79038` is the full tier above. Each count below is the
orchestrator's own run on the named commit, at the `dev` profile, unless it names the
implementer.

| Commit | What | Fast tier | Bridge test |
|---|---|---|---|
| `104f27b` | the check repair; `tests/test_check_changes.py` gives `1 passed` | not run | not run |
| `91b9f93` | unit 1 | `71 passed` | `4 passed, 1 deselected` |
| `cb3ecb8` | unit 2 | `75 passed` | `4 passed, 1 deselected` |
| `a9e18cd` | the pair state | `75 passed` | `4 passed, 1 deselected` |
| `a799c80` | unit 3 | `75 passed` | `4 passed, 1 deselected` |
| `446c1ef` | unit 4 | `80 passed` | `4 passed, 1 deselected` |
| `c1966cb` | unit 5 | `86 passed` | `4 passed, 1 deselected` |
| `12d4207` | unit 6; `tests/test_data_generation.py` gives `5 passed` | `86 passed` | `4 passed, 1 deselected` (the implementer's run) |
| `58b119a` | unit 7 | `91 passed` | `4 passed, 1 deselected` |
| `b5ddf7e` | unit 8 | `94 passed` | see the full tier |

**The full tier of round 2,** run once at `b5ddf7e` on 2026-12-01: `uv run just test`
gives `94 passed`, `uv run just test-slow` gives `9 passed`, and `uv run just check`
exits 0. The documents commit after it changes no code.

**The scratch comparison of unit 2,** reported and not committed. On one fixed batch of
8 neighbors at tolerances of 1e-10, the outputs of `second_order` and `first_order`
after unit 2 differ from those before by at most a relative 2.8e-14. `lyapunov_gr` on
Lorenz63 from `[1, 1, 20]`, against the code before the unit:

| Span | Exponents, relative | States, relative |
|---|---|---|
| 5 | 1.3e-14 | 1.5e-13 |
| 10 | 2.0e-13 | 6.3e-12 |
| 20 | 2.0e-09 | 1.5e-07 |

The orchestrator reran the implementer's script and got the same numbers. With the pair
state of `a9e18cd` the same comparison gives 7.5e-14 over a span of 5 and 1.3e-08 over a
span of 20, so the layout of the state did not cause the difference. The new
`tests/test_lyapunov.py` passed on the code before the rewrite and passes after it.

**The noise of a view** (unit 5). Before the old code was removed, the implementer
compared `load_view` and `apply_view` at `446c1ef` with `DatasetView` on Lorenz63 with 3
trajectories of 100 points, a view of 2 trajectories, a level of 0.1 and the seed 7.
The noisy training states, the clean split and the noisy split are bit-equal. The
orchestrator did not rerun it.

**The tables of unit 7.** The implementer saved the tables of `build_neighbor_table`
under both strategies on the 4 × 1000 × 3 Lorenz63 fixture before the rewrite. The
orchestrator reran the comparison at `58b119a`: the 13 arrays are equal, which are the
indices, the counts, the two radii and the two noise estimates of each strategy, and
the outer radius computed on its own. Under `annulus`, 1072 of the 4000 rows are full,
so the random subset is compared.

**The timing of unit 7,** reported and not committed, from the implementer's runs on a
14-core CPU under WSL2. `build_neighbor_table` on 10,000 standard normal points in 54
dimensions under `annulus` took 8.6 s and then 8.2 s before the rewrite, and 8.2 s and
then 7.4 s after it; the first call of each pair compiles.

**The time of the fast tier.** `tests/test_neighbor_selection.py` took 28 s before unit
7 and 19 s after it with five more tests, because its helper no longer indexes JAX
arrays once per center. At `58b119a` the tier of 91 tests takes 31 s under `-n auto`
and 30 s under `-n 4 --dist loadfile`, at 307 s and 107 s of CPU time.

**Round 3.** The baseline at `79f5d0e`, run in the session on 2026-12-02: the fast tier
gives `94 passed` and `tests/test_data_generation.py` gives `5 passed`. `just check`
failed there on a trailing space and on the order of two imports, which commit
`b583315` fixes.

**The full tier of round 3,** run once at `16e4d70` on 2026-12-02: `uv run just test
default` gives `95 passed`, `uv run just test-slow` gives `9 passed`, and
`uv run just check` exits 0. The documents commit after it changes no code. The count
moves from 94 to 95 by one test of the dataset's read-only arrays, three cases of the
noise estimate that raise, and the round-trip law of `Standardization`, less the two
standardization tests, the context-length test and the merged test of the draws.

**The comparisons of round 3,** by scratch scripts that are not committed. Each dumps
arrays at `79f5d0e` and again after a commit, and compares them.

| What | Arrays | Result |
|---|---|---|
| The states of `lorenz63_dataset` at the four sizes that the tests use, across `47aa5c7` | 4 | bit-equal |
| `view.clean` of 6 of 8 trajectories at a noise level of 0.1 and the seed 7, across `47aa5c7` and `9401277` | 1 | bit-equal |
| `view.noisy` of the same view, across `47aa5c7` | 1 | differs, because the content hash changed; it equals `clean` plus the noise drawn with the content hash of the tiled times |
| `view.noisy`, across `9401277` | 1 | bit-equal |
| The tables of `build_neighbor_table` under `annulus` and `nearest` on the 4 × 1000 × 3 fixture: indices, counts and both radii, across `be9d8b8` | 8 | equal |
| The noise estimates on that fixture, across `be9d8b8` | 2 | order 2: 0.010491080075377612, bit-equal; order 3: 0.009874614318211676 before and 0.009874614318211659 after, a relative 1.8e-15 |

**The new test of the read-only arrays** failed when the line that clears the write
flag was replaced by `pass`, and passes with it.

**Not run.** `analysis_lyapunov.py` and `analysis_sinkhorn.py` import after their
edits, and neither ran, since the clone has no stored data and no checkpoint.

## Open issues

Round 3 closed one issue of round 2: the Lyapunov spectra of the stored data are now
solved at the tolerances of the system file.

Round 2 closed three issues of round 1: the cache key now reads the PRNG key under
`annulus`, the `key` of `lyapunov_nonlinear` has no default, and the generation script
estimates one period for all splits. Finding F17 records the bias of the second-order
noise estimate. The two bibliography entries of round 1 were resolved at Crossref by
the planning session of round 2.

Open for Joon's decision:

- **The stored data must be regenerated before training runs on them.** `from_hdf5`
  raises on a file without a content hash (decision 10.15). Joon regenerates the files
  after the merge (decision 10.20) and then runs 100 steps of each method once
  (decision 10.23; the row of [`verification.md`](../verification.md)).
- **`lyapunov_gr` over a long span.** The comparison of unit 2 misses the plan's 1e-12
  over a span of 20 on Lorenz63 (*Tests*). The reading that this is amplified rounding
  is the orchestrator's. Confirmed by Joon on 2026-12-02.
- **The test recipes.** `-n 4 --dist loadfile` gives the wall time of `-n auto` at a
  third of the CPU time on a 14-core machine, and would oversubscribe a cloud session
  of 2 cores. The recipes are unchanged.
- **`radius_bins` as a float.** `SelectionSettings` rejects a value below 2 and accepts
  `1024.0`, which gives a cache key of its own for the same table.

- **Two names for one idea.** A term's property is `AbstractTermrequired_model_type`,
  and the function of an evolution method is `required_model_class`. Joon found the
  first name too generic on the function; whether the property follows is his.
- **`Standardization` has writable leaves.** `mean` and `scale` enter the digest of a
  view, and a write to either would leave the digest stale. Joon left them, since
  only the standardization and the digest read them.
- **`tests/test_check_changes.py` under an exported author.** Its one test fails when
  `GIT_AUTHOR_NAME` is exported as Claude's, because the variable overrides the
  `user.name` that the test sets for each commit. `just check` is run that way in a
  local clone, and the tests are not, so the tier is unaffected.
- **The evidence cell of finding F14** cites `load_view` in `data/identity.py`, which
  round 2 removed. It is left as the record of what was found.

Open because the work belongs elsewhere:

- **The exact neighbor solve under the second-order variational equations.** The
  efficient method still solves each neighbor twice (finding F9). Only the method
  `exact` shares the solve.
- **The time to build a table on a GPU** is not measured. The first run on stored data
  records it (decision 10.23).
- **`neighborhood/selection.py` has 580 lines** after round 3, and the limit of
  `check-docstrings` is 600. A larger addition to it needs a split, which is Joon's to
  design.
- **The annulus against the nearest strategy** is decided by the exit check of the
  branch `runner`; both are in the code until then.
- **`period_from_average_power_spectrum`** fails with a `TypeError` from an empty list
  when the spectrum has no peak, as it did for 3 Lorenz63 trajectories over a span of
  20 in unit 6. It is outside the scope of the round.
- **`generate_ode_data.py`** strips the characters of `".yaml"` from the system name
  with `rstrip`, and not the suffix. The five current names are unaffected.
- **The analysis configurations** read `./data/lorenz63_large*.hdf5`, whose origin the
  repository does not record.
- **The notebooks** import names that this branch deleted, as they already imported
  the old package names; they run at the tag `iclr2027-submission`.

## Review notes

### Round 1: from `eda16b7`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-01-contracts.md` — this document, opened in unit 0. Unit 3: its rows. Unit 8: completed, status `landed`. | Confirmed | None |
| `docs/plans/2026-12-01-contracts.md` — the handoff, saved from the Project verbatim; its frontmatter status is `planned`. Unit 8: status `executed`. | Confirmed | None |
| `docs/roadmap.md` — the sections from *Branch 2* down to *Done* replaced by the agreed text: `prune-and-fold` merged, `contracts` current, the branches `runner` and `baselines`, the experiment stages and gates, and the open topics. Unit 8: units 0 to 7 appended to the Done ledger. | Confirmed | None |
| `docs/glossary.md` — the neighborhood discrepancy widened to the general quantity, and fourteen rows added, as agreed in the Project document `claude/roadmap-and-glossary-contracts-2026-11-30.md`. Unit 8: every code name points at the code of this branch; the introduction says who confirmed the terms; the definition of the neighbor names the neighbor table in place of the adjacency matrix. | Confirmed | None |
| `docs/changes/2026-11-30-prune-and-fold.md` — status `merged`. | Confirmed | None |
| `docs/index.md` — the plan and the change document of `contracts` listed; the change document of `prune-and-fold` shown as `merged`. Unit 3: `datasets/lorenz63.md` listed under *Dataset records*. Unit 8: ADR-0002 to ADR-0005 listed, this document `landed`, the plan `executed`, rules R1 to R12. | Confirmed | None |
| `docs/architecture.md` — `FitzhughNagumo`, `preprocessing.py` and `notebooks/isochrons/` removed from the module map. Unit 6: `losses/` named in the module map, which the docs check requires of a new package directory; the full map follows in unit 8. Unit 8: the module map, the method core and the data flow as of this branch. | Confirmed | None |
| `notebooks/isochrons/` — deleted (unit 0, Joon's decision of 2026-11-30). | Confirmed | None |
| `src/neighborwatch/continuous/fitzhugh.py` — deleted (unit 0); nothing imported it. | Confirmed | None |
| `src/neighborwatch/preprocessing.py` — deleted (unit 0); nothing imported it. | Confirmed | None |
| `docs/references.bib` — entries for Schreiber 1993 and Diks 1996, which the roadmap cites. | Confirmed | None |
| `docs/references.md` — regenerated by `just references`. | Confirmed | None |
| `scripts/checks/check_docs.py` — rule 7 reads a row of *Review notes* in its *Change* cell only, so that a marker named in Joon's *Thoughts* or *Modifications* cell does not fail a merged change document (Joon's decision of 2026-12-01). | Confirmed | None |
| `docs/document-conventions.md` — § Unconfirmed decisions states the same exception. | Confirmed | None |
| `src/neighborwatch/continuous/ode_base.py` — renamed to `continuous/vector_field.py` (`git mv`). | Confirmed | None |
| `src/neighborwatch/continuous/vector_field.py` — `AbstractODE` becomes `AbstractVectorField` with `dim` and an abstract autonomous `vector_field(u)`; `SolverConfig`, a frozen dataclass of `solver`, `dt0`, `rtol`, `atol`, `max_steps` and `throw`, raises on the combinations that `_infer_stepsize_controller` rejected and carries it as the method `stepsize_controller(ts)`; `ode_term` hands a field to diffrax as `f(t, u, args)`; `solve_ode` takes a field, times, an initial state and a `SolverConfig`. | Agree with most, but not with _Autonomous. This is just a wrapper to make the vector_field conform to the diffeqsolve's expected signature. This can easily be done in ode_term instead as we assume autonomous ODEs in the project. Later, if we introduce nonautonomous ODEs, that's when we think about potentially autonomous/non-autonomous ODE classes. We only revert if there was a clear performance reason for doing so (ex. new design recompiles unnecessarily), but I doubt it. | Removed _Autonomous, absorbed its logic into ode_term. |
| `src/neighborwatch/continuous/__init__.py` — exports `AbstractVectorField`, `SolverConfig` and `ode_term` from `vector_field.py`; module docstring. | Confirmed | None |
| `src/neighborwatch/continuous/lorenz.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Lorenz63` and `Lorenz96`; the hand-written `jacobian` of `Lorenz63` moves to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | Confirmed. Would be nice to tag citations to the systems (should be in my manuscript) | Deferred to Claude. |
| `src/neighborwatch/continuous/chen.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Chen99` and `HyperChen05`; their hand-written `jacobian` methods move to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | Confirmed. Would be nice to tag citations to the systems (should be in my manuscript) | Deferred to Claude. |
| `src/neighborwatch/continuous/rossler.py` — `rhs(t, u, args)` becomes `vector_field(u)` in `Rossler76` and `Rossler79`; their hand-written `jacobian` methods move to `tests/oracles.py`; `dim` a static field with its default in place of a `ClassVar`, which ty rejects as an override of `AbstractVectorField.dim`; docstrings. | Confirmed. Would be nice to tag citations to the systems (should be in my manuscript) | Deferred to Claude. |
| `src/neighborwatch/continuous/tangent.py` — `TangentODE` becomes a plain `eqx.Module` wrapping a field, with `vector_field(u)` on its tuple state `(x, Tx)`; only `analysis/lyapunov.py` uses it, through diffrax. | This somewhat overlaps with the variational equation implementations we use for neighborhood method, correct? Wonder if we should combine the two or leave as is. Also, with only one user, do we leave it here, or send it to lyapunov.py? Provide an assessment. | To be discussed. |
| `src/neighborwatch/transforms/transformed.py` — `TransformedODE` subclasses `AbstractVectorField`; `rhs` becomes `vector_field(u)`. | Confirmed | None |
| `src/neighborwatch/analysis/jacobian.py` — `jacobian(field, u)` is `jax.jacfwd` of `vector_field`, without the `hasattr` branch and without `eqx.filter_jit`; `one_step_jacobian` hands the field to diffrax through `ode_term`. | Good, but one_step_jacobian should also use SolverConfig and solve_ode, no? | Revised one_step_jacobian to use solve_ode and SolverConfig. |
| `src/neighborwatch/analysis/lyapunov.py` — `AbstractODE` renamed; the three diffrax calls take the field through `ode_term`. | Also seeing diffeqsolves here. Unless we are using advanced functionalities of diffeqsolve that our solve_ode does not wrap (ex. Events) better to use our helpers, no? Also in that regard, making TangentODE also an AbstractVectorField will make the code be smoother (since that's what solve_ode expects). | To be discussed. |
| `src/neighborwatch/models/neuralode.py` — `rhs` becomes `vector_field(u)`; the step-size controller comes from a `SolverConfig` built from the model's own fields; diffrax takes the field through `ode_term`. Unit 2: `NeuralODE` is an `AbstractVectorFieldModel` with the fields `network`, `solver` (a `SolverConfig`), `dim` and `context_length = 1`; it no longer builds its MLP, and `_diffeqsolve`, `step` and `solve` are gone; docstrings. | Looks good. Can we make context_length init=False as well so one cannot assign value to it? Or does this clash with kw_only? | To be discussed. |
| `src/neighborwatch/neighborhood/neighborhood.py` — method core. `NeuralNeighborhoodFlow.rhs` becomes `vector_field(u)` and calls `self.ode.vector_field`; the import of `_infer_stepsize_controller` and its call become a `SolverConfig` built from the values the flow already reads; diffrax takes the field through `ode_term`. Unit 2, method core: the three `model.solve` call sites (`propagate_neighborhood` without Taylor expansion, and the two longer-trajectory solves of the two losses) become `model.predict(t[:1], u0[None], t)`, which drops the `max_steps=32768` of the first in favor of the model's own `SolverConfig`; `NeuralNeighborhoodFlow` reads `solver` and `dt0` from `self.ode.solver` in place of its four solver properties, and keeps its own `solve`. Unit 5, method core: `NeighborhoodSegmentLoader`, `sample_neighbor_inds` (with its default key built at import, its draws with replacement and its fallback for too few neighbors), `AdjacencyMatrix`, `_build_adjacency_matrix` and `save_loader_cache` are deleted, with the efficient method's batch-splitting rule; the two losses read `batch.ts`, `batch.centers`, `batch.neighbors` and `batch.valid` in place of unpacking a tuple, and compute the same for a given batch. Unit 7: deleted. | Confirmed. Will comment on the individual files that this was refactored into. | None |
| `src/neighborwatch/loss_functions.py` — method core. `AbstractODE` renamed in the import and the annotation of `JacobianMatchingMSE`; the two `jacobian` calls drop the time argument. Unit 2, method core: the three `model.solve` call sites become `model.predict(ts[:1], u[:1], ts)`, without the `args` and `**kwargs` that `predict` does not take. Unit 5, method core: `MSELoss`, `JacobianMatchingMSE` and `DySLIMLoss` read `batch.ts` and `batch.centers` in place of unpacking a tuple. Unit 7: deleted. | Confirmed. Will comment on the individual files that this was refactored into. | None |
| `src/neighborwatch/data/utils.py` — `generate_ode_dataset` takes a `SolverConfig` in place of `**solve_ode_kwargs`. Unit 3: `seed` of `generate_ode_dataset` has no default (R12); it returns NumPy arrays with the times repeated per trajectory; the `match` on `n_data` and `u0` becomes a check that exactly one is given, which also rejects both `None` (the `match` let it through, and ty flagged the shape); module and function docstrings, for the clean scope. | With jax.lax.map supporting batch_size, don't need to import batched_vmap from jax_ott anymore. | Rewrote code to use jax.lax.map. |
| `src/neighborwatch/misc.py` — `solve_batch` passes a `SolverConfig` to `solve_ode`. Unit 2: `solve_batch` calls `model.predict` with the model's own `SolverConfig`, in place of `solve_ode` with `max_steps=None`. | This looks like an incoherent collection. <ul><li>load_experiemnt is to be removed, correct? Since we have developed new protocol for saving model runs. <li> calculate_lyapunov seems to belong with the rest of the lyapunov methods. Could also swap jax_ott's batched_vmap with jax.lax.map as well. <li>What do we want to use solve_batch for? If it is batched model predictions, predict_batch would be a more apt name. If we want to do batched ode_solve, keep the name, but maybe create a new continuous/solve.py and place this with SolverConfig, solve_ode and solve_batch. Also drop jax_ott dependency (jax.lax.map instead) and make utils.py use this function instead of rolling its own. <li>If we use batched_vmap alot, would it be better to roll our own instead and use that throughout instead of doing jax.lax.map everywhere?<ul> | To be discussed. |
| `scripts/data_generation/generate_ode_data.py` — passes a `SolverConfig` to `solve_ode`. Unit 3: `to_xarray` writes the content hash of the times, repeated per trajectory, and the states into the attribute `content_hash`. | Confirmed... but the script seems mismatched with the rest of our conventions. Stuff like solve_ode_batch and estimate_lyapunov_spectrum seem like functionalities we already have. It also rolls its own to_xarray and saves a Dataset in the format speficied in the code. Shouldn't it use TimeSeriesDataset instead? | To be discussed. |
| `pyproject.toml` — `src/neighborwatch/continuous` joins the clean scope, in `clean` and in ruff's per-file-ignores pattern (assumption A3 of the handoff). Unit 2: `src/neighborwatch/models` joins the clean scope in the same two places. Unit 3: the files `data/dataset.py`, `data/identity.py` and `data/utils.py` of `src/neighborwatch` join the clean scope in the same two places; `data/loaders.py` stays outside until unit 5. Unit 4: the files `neighborhood/noise.py`, `neighborhood/selection.py` and `neighborhood/table.py` of `src/neighborwatch` join the clean scope in the same two places. Unit 5: the three file entries of `data/` become the directory entry `src/neighborwatch/data`, so `data/loaders.py` joins the clean scope, and `neighborhood/cache.py` joins as a file entry, in the same two places. Unit 6: `src/neighborwatch/losses` joins the clean scope as a directory entry, in the same two places. Unit 7: the four file entries of `neighborhood/` become the directory entry `src/neighborwatch/neighborhood`, in the same two places. | Confirmed | None |
| `tests/oracles.py` — new: the hand-written Jacobians of the six true systems as free functions, five moved from the classes and one written for Lorenz96. | Confirmed | None |
| `tests/helpers.py` — the tolerances `jacobian`, `transformed_field` and `linear_solve`, and the solver setting `SOLVER["tight"]`. Unit 2: the solver settings `data`, `bounded` and `bounded_no_throw`. Unit 3: the tolerances `standardized_variance` and `sampling_sigmas`. Unit 6: the tolerances `weighted_sum`, `trajectory_term` and `propagation`, and `linear_ode`, moved from `tests/test_models.py`. | Confirmed | None |
| `tests/test_vector_field.py` — new: `jacobian` against the oracles of the six systems, the standardized Lorenz63 field, `solve_ode` on a linear field against SciPy's `expm`, and the combinations that `SolverConfig` rejects. | Confirmed | None |
| `src/neighborwatch/models/abstract.py` — unit 2: the three rungs of the model contract. `AbstractDynamicsModel` has abstract `dim`, `context_length` and `predict(ts_context, context, ts_target)`; `AbstractJacobianModel` adds an abstract `jacobian(u)`; `AbstractVectorFieldModel` has a `solver: SolverConfig`, implements `jacobian` by `analysis.jacobian.jacobian` and `predict` by one `solve_ode` from the last context row at `ts_context[-1]`. `step`, the scan `solve` and the pytree state aliases are deleted. | Confirmed. Would it be good to fix the context_length of AbstractVectorFieldModel to be 1? | To be discussed. |
| `src/neighborwatch/models/build.py` — new, unit 2: `build_mlp(dim, width, depth, activation, *, key)`, the MLP that `NeuralODE` used to build, and `build_neural_ode(..., solver, *, key)`, whose `key` is the integer seed that the Hydra configurations and run names carry; neither has a default key (R12). After the review of unit 3: `build_neural_ode` takes a PRNG key, as `build_mlp` does. | Confirmed, though not sure if we need both build_mlp and build_neuralode (especially so since build_mlp fixes the input and output sizes to be the same, which is not the case for JacobianODE). Will become clear after implementing baselines so reassess then. | None |
| `src/neighborwatch/models/__init__.py` — unit 2: exports the three rungs and the two builders; module docstring. | Confirmed | None |
| `src/neighborwatch/training/base.py` — unit 2: the checkpoint metadata is `None` when `train` gets no `config`, in place of failing on `config["model"]`. Unit 5: `train` takes a keyword-only `key` with no default, split into the keys of `init` of the training and the validation loader. Unit 7: `train` and `make_step_fn` take a `Loss` in place of the deleted `AbstractDynamicsLoss`. | Confirmed. | None |
| `scripts/training/configs/model/neuralode.yaml` — unit 2: targets `build_neural_ode`, with the solver settings as a nested `SolverConfig` (`max_steps: 4096` and `throw: true`, diffrax's defaults that the old model used). After the review of unit 3: `max_steps: 8192` (Joon's decision of 2026-12-01). | Confirmed | None |
| `tests/test_models.py` — new, unit 2: a linear `NeuralODE` against SciPy's `expm` and its Jacobian against its weight, the shape of a prediction and its independence of every context row but the last, and `throw=False` against `throw=True` through a finite-time blow-up. After the review of unit 3: passes a key to `build_neural_ode`. Unit 6: `linear_ode` moves to `tests/helpers.py`, which `tests/test_losses.py` also imports it from. | Confirmed | None |
| `tests/test_training_bridge.py` — new, unit 2, marked `slow`: two steps of `VanillaTrainer` for each of the four method files, composed by Hydra, on 4 Lorenz63 trajectories of 200 points; the overrides that the small dataset forces are listed in the file. Unit 3: the dataset is standardized by `Coordinates.of` of itself, in place of the removed `standardize()` without arguments. Unit 5: the two neighborhood methods get a table from `build_neighbor_table` with their `selection` block as written; `train` takes a loader key split from the model's seed; the efficient method's override is 2 centers in place of `loader_cache_path`; a new fast test checks that the efficient method's centers times one more than its neighbors equal vanilla's batch size, as the method files are written. Unit 7: each method's loss is a `Loss`, and its `check` passes on the method's model and loader. | Confirmed | None |
| `src/neighborwatch/data/dataset.py` — unit 3: `TimeSeriesDataset` is a frozen dataclass of NumPy arrays with the fields `t`, `u`, `period`, `lyapunovs`, `coordinates` and `content_hash`, which `hash_trajectories(t, u)` computes at construction (SHA-256 over dtype, shape and C-order bytes of each array). `Coordinates` records the mean, the scale and the content hash of the set they come from; `standardize(coordinates)` replaces `standardize()`, `destandardize` and `apply_transform`. `add_noise(noise_std, *, seed)` takes an absolute standard deviation and a seed without default. `from_hdf5` raises when the stored `content_hash` disagrees with the arrays and computes it when the attribute is missing (A6). `split_along_time` and the `to_hdf5` TODO are deleted. After the review of unit 3: `add_noise` takes one integer or several as `seed`. | Need to make generate_ode_data.py match the API TimeSeriesDataset. Making that script create a TimeSeriesDataset, then saving that through a TimeSeriesDataset.to_hdf5 seems like a sensible design. Don't like the name of Coordinates. StandardizingScale? AffineScale? Standardizer? | To be discussed. |
| `src/neighborwatch/data/identity.py` — new, unit 3: `DatasetView` (`content_hash`, `num_trajectories`, `noise_level`, `noise_seed`, `coordinates`) with a 16-character `digest()`; `load_view(train_path, *, num_trajectories, noise_level, noise_seed)` standardizes the first `num_trajectories` clean trajectories by their own statistics and then adds noise of standard deviation `noise_level`; `apply_view(path, view)` returns a `ViewedSplit` of another split, `clean` and `noisy`, in the view's coordinates and with its noise. After the review of unit 3: `split_noise_seed` joins the noise seed with the content hash of the split's clean file, and `load_view` and `apply_view` draw with it, so two splits of one view get different noise (Joon's decision of 2026-12-01). | Don't like the design here. <ul><li> Don't like having two classes to represent a view of a Dataset. Makes more sense to have DatasetView, and makke noisy be its cached property. <li> Need to rethink responsibility between TimeSeriesDataset and DatasetView. Currently, both have info on standardization, noise, and subsampling. Makes more sense for TimeSeriesDataset to represent the full original data, and DatasetView to handle all transforms.<li> load_view and apply_view also looks like methods of DatasetView. split_noise_seed also doesn;'t need to be a standalone function. <ul>| To be discussed. |
| `src/neighborwatch/data/__init__.py` — unit 3: exports `Coordinates`, `DatasetView`, `ViewedSplit`, `load_view` and `apply_view`. | Confirmed | None |
| `scripts/training/train_baselines.py` — unit 3: the training set comes from `load_view` with `noise_seed` from the configuration, and the validation set is the noisy form of `apply_view` under the same view; the commented-out `time_slice` lines are removed. Unit 5: the loader key and the keys of the training and validation tables are split from `jax.random.key(cfg.model.key.seed)`; a method file with a `selection` block gets its training table from `load_or_build_table`, cached under `neighbor_tables/` beside the training file, and its validation table from `validation_table`. Unit 7: the loss is a `Loss`, and `check` runs on the model with the training and the validation loader before training (decision 10.12). | Confirmed | None |
| `scripts/training/configs/data/base.yaml` — unit 3: `noise_seed: 0`. | Confirmed | None |
| `scripts/analysis_lyapunov.py` — unit 3, load lines only: the noise relative to each split's own standard deviation is written out with `seed=0`, the old default, and the noisy training statistics become `Coordinates`; the order (noise, then standardization) is unchanged. | Why are we not using DatasetView API here as we did for train_baselines? Also, need to fix the order throughout the codebase: standardization, then noise. Doing that in DatasetView only (instead of repeating logic) would better ensure consistency. | To be discussed. |
| `scripts/analysis_sinkhorn.py` — unit 3, load lines only: as `analysis_lyapunov.py`. | Same problems as analysis_lyapunov. | To be discussed. |
| `tests/conftest.py` — unit 3: the jaxtyping import hook strips `.py` from a clean-scope entry, so that a file entry names its module. | Confirmed | None |
| `tests/test_dataset_identity.py` — new, unit 3: the variance `1 + p**2` of each coordinate of a noisy training set within a bound derived from the number of points; the noise fixed by its seed and the clean split untouched; the content hash across a write and a load and under a change in the last bit; a different digest for each field of a view; a file whose stored hash disagrees raises. After the review of unit 3: a second file of the same shape gets other noise than the training set under one view. | write_hdf5 should be removed and absorbed into a new TimeSeriesDataset.to_hdf5. | To be discussed. |
| `docs/datasets/lorenz63.md` — new, unit 3: the dataset record of the Lorenz63 files of the training configuration. After the review of unit 3: the noise seed of a split. | This would be updated once we newly generate datasets, correct? | To be discussed. |
| `scripts/training/configs/model/base.yaml` — after the review of unit 3: `key` is built by `jax.random.key` from `seed: 0`, in place of the integer `key: 0`. | Confirmed | None |
| `scripts/training/configs/training/vanilla.yaml` — after the review of unit 3: the run name reads `model.key.seed`. | Confirmed | None |
| `src/neighborwatch/neighborhood/noise.py` — method core. New, unit 4: `estimate_noise_level(u)` returns a `NoiseLevel` of two estimates, the median absolute deviation times 1.4826 of the second differences `(u[i-1] - 2 u[i] + u[i+1]) / sqrt(6)` and of the third differences `(-u[i-1] + 3 u[i] - 3 u[i+1] + u[i+2]) / sqrt(20)` along time, per trajectory and coordinate, averaged over both (decision 10.4). It replaces `estimate_noise_stdev` for the new route; `radius_selection.py` stays until unit 5 deletes it with the loader that imports it. | Logic is good, give me references for the robust scalle and the noise estimators. Put them in the docstrings as well. | Deferred to Claude. |
| `src/neighborwatch/neighborhood/table.py` — method core. New, unit 4: `NeighborTable`, an `eqx.Module` of int32 `indices [centers, max_neighbors]` into the flattened training set and int32 `counts [centers]`, with the inner and outer radius and the two noise estimates as float64 scalars; unused slots hold the center's own index. | Confirmed for now. | None |
| `src/neighborwatch/neighborhood/selection.py` — method core. New, unit 4: `SelectionSettings` (strategy `"annulus"` or `"nearest"`, `inner_multiplier` 8, `outer_fraction` 0.05, `max_neighbors` 256, `theiler_window` 50, `metric` `"full_state"`), which raises on an unknown strategy or metric; `find_outer_radius`, the radius at which the annulus holds `outer_fraction` of the points on average as `find_r_max` defines it, found by two histogram passes over chunked distances in JAX in place of the KD-tree sweep; `search_neighbors`, which fills a table at given radii, for every point as a center and a candidate, outside a Theiler window, with no truncation by a segment length (decisions 10.5 to 10.8); `build_neighbor_table(u, settings, *, key)`, which composes the three; and `SELECTOR_VERSION = 1`. After unit 5: the docstring of `find_outer_radius` no longer names the deleted `radius_selection.py`. | Don't like the global variables _CENTER_CHUNK and _HISTOGRAM_BINS. These should be arguments instead. The code overall has an overengineered aspect to it and does not feel cohesive enough. _padded_chunk looks like it could be reimplemented with jnp fuction. | To be discussed. |
| `tests/test_neighbor_selection.py` — new, unit 4: the noise estimate exactly zero on integer lines and within a derived sampling bound of the noise on lines plus Gaussian noise; the two orders more than 10% apart on a noisy sine at 8 points per period and within 5% at 100; unknown settings raise; on 4,000 Lorenz63 points, the radii against their definitions, both strategies against SciPy's KD-tree with the same filtering, the allowed range and the Theiler window of every stored neighbor, the nearest strategy leaving out only farther points, and `counts` against the valid slots. | relative_spread looks like it should be a method of NoiseLevel. stored may also beling with NeighborTable. | Confirmed |
| `src/neighborwatch/neighborhood/cache.py` — method core. New, unit 5: `cache_key(view, settings)`, a digest of the view's digest, every field of `SelectionSettings` and `SELECTOR_VERSION`; `load_or_build_table(u, view, settings, cache_dir, *, key, build=build_neighbor_table)`, which reads `cache_dir/<key>/table.npz`, raises when its stored hash of `u` differs from the array passed in (R11), and otherwise builds and writes the table with that hash; `validation_table(u_validation, training_table, settings, *, key)`, which calls `search_neighbors` with the training table's radii and noise estimates. Only the training table is cached (decision 10.9). | Don't like this module. Almost all of the functions here seem like they should be methods of the relevant class. Most obvious ones are _read_table and _write_table, but others seem like they should be refactored too. | To be discussed. |
| `src/neighborwatch/neighborhood/radius_selection.py` — method core. Deleted, unit 5: `find_r_min` and `find_r_max` had no caller left once the old loader was deleted. | Confirmed | None |
| `src/neighborwatch/data/loaders.py` — unit 5, rewritten for the clean scope: `Batch`, an `eqx.Module` of `ts`, `centers`, `neighbors` (or `None`) and `valid`, is the one batch record. `SegmentLoader` takes an optional `NeighborTable` with `num_neighbors` and `neighbor_rollout_length`, computes at construction which stored neighbors have a full neighbor rollout after them, and draws `num_neighbors` of the eligible ones per center without replacement by the top scores of uniform random numbers; a center with fewer is not valid and gets its own segment as every neighbor. `init(key)` takes the key of the draws, and `aux_data` and `get_auxdata` are deleted. The batching strategies lose the default `random_seed`, and `batch_size` is an abstract property in place of an `AbstractVar`, which ty rejected against the narrower field types. | This is the old loader code. Are we planning to rewrite this as well? If not, need to check if the current code could be made more clear. | To be discussed. |
| `scripts/training/configs/method/neighborhood.yaml` — unit 5: the loader is `SegmentLoader` with `neighbor_rollout_length` equal to the segment length, as the old truncation was; `r_min_kwargs` and `r_max_kwargs` become a `selection` block of `SelectionSettings` with the strategy `annulus` and every other field written out at its default. Unit 7: `loss_fn` targets `Loss` with the terms `trajectory` and `neighborhood` (the MMD discrepancy at the bandwidths `(0.2, 0.5, 0.9, 1.3)`), weights 1.0 and 100, and the propagation `second_order`; `subsavedir` reads the weight from `default_weights` and resolves to the same string. | Confirmed | None|
| `scripts/training/configs/method/efficient_neighborhood.yaml` — unit 5: as `neighborhood.yaml`, and the batch-splitting rule of the old loader written out as 64 centers with 31 neighbors (decision 10.23); `efficient_neighborhood` and `loader_cache_path` are deleted. Unit 7: as `neighborhood.yaml`, with `include_neighbors: true` on the trajectory term (decision 10.17). | Confirmed | None |
| `tests/test_neighbor_cache.py` — new, unit 5: a change of any field of the view or the settings, or of the selector version, changes the cache key; a second call reads the cache without a build; a cache of other data raises; the validation table carries the training radii; a key fixes the draws; a center is valid exactly when it has enough eligible neighbors, and its drawn neighbors are distinct stored ones with a full neighbor rollout after them; over 20,000 draws for one center every eligible neighbor is drawn with a count within five binomial standard deviations of uniform. | Seems to be seeing multiple functions to generate lorenz dataset in tests. May want to check there are no functions repeating existing test helpers or existing functionality in neighborwatch. | To be discussed. |
| `src/neighborwatch/losses/propagation.py` — method core. New, unit 6: the content of `NeuralNeighborhoodFlow` and of the branches of `NeighborhoodMSELoss.propagate_neighborhood` as three functions of one signature, `(model, ts, center0, neighbors0) -> (centers, neighbors)`: `second_order` and `first_order` solve the variational equations of the private `_VariationalEquations` with the arithmetic of `NeuralNeighborhoodFlow.vector_field`, taking every solver setting from `model.solver` (`max_steps` and `throw` included, in place of the literal `max_steps=8192`); `exact` predicts the center and its neighbors together with `exact_neighbor_solve`. `Propagation` pairs each function with the model class it needs, `PROPAGATIONS` maps the three names to them, and `get_propagation` raises on an unknown name. Unit 7, method core: the docstring of `_VariationalEquations` names the submitted method at `3b12b0d` in place of the deleted `NeuralNeighborhoodFlow`. | Don't think we agreed to call time evolving neighborhoods as propagation, no? Also, maybe better to implement variational equation in continuous, as an AbstractVectorField of its own. Then one could use solve_ode and SolverConfig to obtain its solutions. Also don't like that we have a _VariationalEquation that works with orders 1 and 2, but still have to define first_order and second_order for the get_propagation convenience method. Think get_propagation is good, but we can ditch first_order, second_order and PROPAGATIONS and just dispatch in the function body. | To be discussed. |
| `src/neighborwatch/losses/discrepancies.py` — method core. New, unit 6: `AbstractNeighborhoodDiscrepancy`, called on the predicted and observed neighbors and centers at one time; `MMDDiscrepancy(bandwidth)`, `maximum_mean_discrepancy` on the neighbor positions with the centers ignored, as the inner `neighborhood_loss` of the old classes; `PairedDisplacementDiscrepancy`, the mean squared difference of paired displacements (assumption A2), which Joon has not prototyped. | Confirmed | None |
| `src/neighborwatch/losses/prediction.py` — method core. New, unit 6: `Prediction`, an `eqx.Module` of `centers`, `neighbors` and `neighbors_exact`, and `rollout(model, batch, propagation, neighbor_rollout_length, *, exact_neighbors)`, which builds it once per batch by the route of `NeighborhoodMSELoss.__call__`: the propagation over the neighbor rollout, then the centers continued by `model.predict` from their last propagated state; without a propagation, the centers predicted from their first state. With the propagation `exact`, `neighbors_exact` is the array of `neighbors` (decision 10.23); otherwise each neighbor is predicted on its own over its center's times. Unit 7, method core: `Prediction` gains `jacobians [batch, dim, dim]` or `None`, and `rollout` a keyword `jacobians` that fills it with the model's Jacobian at the first observed state of each segment and raises for a model that is not an `AbstractJacobianModel` (decision 10.12); the docstring no longer names the deleted `NeighborhoodMSELoss`. | Confirmed for now. MAy change in the future as I evaluate models and test out the feel of this API. | None |
| `src/neighborwatch/losses/terms.py` — method core. New, unit 6: `AbstractTerm` with the abstract properties `needs_neighbors`, `needs_exact_neighbors` and required_model_type`; `TrajectoryTerm(include_neighbors=False)`, the trajectory loss of `NeighborhoodMSELoss`, and with `include_neighbors` the mean over centers and neighbors of each one's mean squared error, as `EfficientNeighborhoodMSELoss` computes (decision 10.17); `NeighborhoodTerm(discrepancy)`, the neighborhood loss: the mean over times and the masked mean over centers of the discrepancy. Unit 7, method core: `AbstractTerm` gains the abstract property `needs_jacobians`, false for the two terms above; `UnconditionalRegularization(bandwidth)` and `ConditionalRegularization(bandwidth)`, the `mmd1` and `mmd2` of `DySLIMLoss`: at each time the MMD of `maximum_mean_discrepancy` between the predicted centers and the observed initial states, or the observed centers at that time, averaged over the times (decision 10.18); `JacobianMatchingTerm(targets)`, the Jacobian loss of `JacobianMatchingMSE`, which reads `Prediction.jacobians` and requires an `AbstractJacobianModel`, with `true_system_targets(system)` as its one target provider (decision 10.19); the docstring of `TrajectoryTerm` no longer names the deleted class. | Don't like the naming of _CenterTerm. This is the more typical form of loss, no? (Since it is our method that adds the neighborhood logic). Also, true_system_targets looks like unnecessary helper. Can't JacobianMatching term just receive the ODE and compute the Jacobian within. | To be discussed. |
| `src/neighborwatch/losses/loss.py` — method core. New, unit 6: `Loss(terms, default_weights, propagation, neighbor_rollout_length)`, which raises on different names of terms and weights, on an unknown propagation, and unless the propagation and the neighbor rollout length are given exactly when a term needs neighbors; `compute_terms(model, batch)` returns the values by term name and an empty dictionary of further scalars; `__call__(model, batch, weights=None)` returns the sum of weight times value and the two dictionaries merged; `check(model, loader)` raises, naming every term whose needs the model or the loader does not meet. Unit 7, method core: `needs_jacobians`, which `compute_terms` passes to `rollout`. | Confirmed | Changed jnp.sum(jnp.stack(....)) into a plain sum. |
| `src/neighborwatch/losses/__init__.py` — new, unit 6: exports the public names of the four modules; module docstring. Unit 7: exports the three new terms, `JacobianTargets` and `true_system_targets`. | Confirmed | None |
| `tests/test_losses.py` — new, unit 6: each discrepancy zero on equal arguments; the total equal to the weighted sum of the terms for weights drawn by Hypothesis; the trajectory term of a rotation on data offset by a constant `c` equal to `mean(c**2) * (T - 1) / T`, at times where the rotation turns by 60 degrees; `second_order` against `exact` for the quadratic Lorenz63 field; the error ratios near 4 and 8 for `first_order` and `second_order` when the displacements halve; the shared exact neighbor solve; `Loss.check` and the constructor raising. Unit 7: `rollout` called with `jacobians=False`; both DySLIM regularizations zero on a batch that is the same at every time with a model that holds its state; the Jacobian matching term zero for the Lorenz63 field wrapped as a model against its own targets, and equal to `mean((A - B)**2)` for two linear fields drawn by Hypothesis; the loader of the check test moves to `_segment_loader`. | test_total_is_a_weighted_sum_of_terms is a trivial test. Isn't test_trajectory_term_of_offset_rotations also checking for a trivial result? | To be discussed.  |
| `src/neighborwatch/training/vanilla.py` — unit 7: `make_step_fn` takes a `Loss`, and its three loss calls are `loss(model, batch)` without `args_`, which `metric_fn` still receives. | Confirmed | None |
| `scripts/training/configs/method/vanilla.yaml` — unit 7: `loss_fn` targets `Loss` with the one term `trajectory` at weight 1.0. | Confirmed | None |
| `scripts/training/configs/method/dyslim.yaml` — unit 7: `loss_fn` targets `Loss` with the terms `trajectory`, `unconditional` and `conditional` at weights 1.0, 1 and 100, the two regularizations at the bandwidths `(0.2, 0.5, 0.9, 1.3)`, the default of `maximum_mean_discrepancy` that `DySLIMLoss` used; `subsavedir` reads the weights from `default_weights` and resolves to the same string. | Confirmed | None |
| `docs/decisions/0002-model-contract.md` — unit 8: ADR-0002, three model rungs over one vector-field base class. | Confirmed | None |
| `docs/decisions/0003-dataset-identity.md` — unit 8: ADR-0003, a clean dataset with a content hash, and a view. | In Forces, we don't need to keep the old datasets. Upon changes to the code according to the discussions above, this doc will need updating as well. | To be discussed. |
| `docs/decisions/0004-neighbor-table.md` — unit 8: ADR-0004, neighbor selection into a cached, fixed-shape table. | Confirmed | None |
| `docs/decisions/0005-loss-of-terms.md` — unit 8: ADR-0005, a loss is named weighted terms over one shared prediction. | Confirmed | None |
| `docs/coding-standards.md` — unit 8: the new wording of R1, rules R10 to R12, and the clean scope after this branch. | Confirmed | None |
| `docs/findings.md` — unit 8: rows F13 to F16, each unconfirmed, and a dated line on what the branch changed behind F6 to F10. | F15 - we will likely be revising the losses later (better bandwidths and/or remove initial condition from the trajectory loss).  F16 - checked lab note. For 18d, r_max_init=6.0 was passed in though a command line override. Also, why is F11,12 missing?| To be discussed. |
| `docs/papers/watch-your-neighbors.md` — unit 8: the evidence cells of D2 to D4 name the code of this branch beside the old lines. | Confirmed | None |
| `CLAUDE.md` — unit 8: R1 names `neighborhood/` and `losses/`, and the other rules are R2 to R12. | Confirmed | None |
| `.claude/agents/implementer.md` — unit 8: the method core is named as `neighborhood/` and `losses/`. | Confirmed | None |

### Round 2: from `7d79038`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/plans/2026-12-01-contracts-round-2.md` — new: the handoff of round 2, written by the planning session after Joon's review, with the bibliography entries of its section 11 resolved at Crossref. Unit 9: the frontmatter status is `executed`. | Confirmed | None |
| `docs/index.md` — the plan of round 2 listed; this document `in-progress` again. Unit 9: the four ADRs `amended`, this document `landed`, the plan of round 2 `executed`. | Confirmed | None |
| `docs/changes/2026-12-01-contracts.md` — status `in-progress`; the plan of round 2 among the sources; one paragraph of *Summary* names round 2; this round opened. unit 1: the rows of unit 1. Unit 5: the rows of unit 5. Unit 7: the rows of unit 7. Unit 9: status `landed`; *Summary*, *Design*, *Tests* and *Open issues* gain round 2. | Confirmed | None |
| `docs/glossary.md` — unit 0 of round 2: the row **neighborhood evolution**, with the code name that unit 3 creates. Unit 9: the code names after round 2, and the dataset view defined with its standardization. | Confirmed | None |
| `docs/findings.md` — unit 0: rows F11 and F12 from the first plan's table, in number order; F16 states the `r_max_init=6.0` of Joon's lab note and loses its marker; F15 notes that Joon expects to revise the bandwidths and the initial step; a new row F17 on the bias of the second-order noise estimate. Unit 9: a dated line that F14 is closed for the analysis scripts and that the cache key of F7 reads the PRNG key. | Confirmed | None |
| `docs/roadmap.md` — unit 0: the units of round 2 as a second table of *Branch 3* (B12, unconfirmed); stage 2 gains the item on the bandwidths and the initial step. Unit 9: the units of round 2 appended to *Done*. | Confirmed | None |
| `docs/references.bib` — unit 0: the nine entries of the plan's section 11, with Rössler's name in Unicode as the conventions document asks; the author of `diks1996estimating` is `Diks, C.`. | Confirmed | None |
| `docs/references.md` — unit 0: regenerated by `just references`. | Confirmed | None |
| `src/neighborwatch/continuous/lorenz.py` — unit 0: the docstrings of `Lorenz63` and `Lorenz96` cite their sources. | Confirmed | None |
| `src/neighborwatch/continuous/chen.py` — unit 0: the docstrings of `Chen99` and `HyperChen05` cite their sources. | Confirmed | None |
| `src/neighborwatch/continuous/rossler.py` — unit 0: the docstrings of `Rossler76` and `Rossler79` cite their sources. | Confirmed | None |
| `scripts/checks/check_changes.py` — repair before unit 1 of round 2: a commit with a `Co-Authored-By` trailer of Claude is not a review commit. The orchestrator's commit `9bfc452` was made under Joon's identity in his local clone, and the check read its new rows as a review. | Confirmed | None |
| `tests/test_check_changes.py` — new: `review_commits` skips a commit that Claude authored or co-authored, and keeps Joon's. | Confirmed | None |
| `docs/document-conventions.md` — the definition of a review commit names the trailer. | Confirmed | None |
| `src/neighborwatch/continuous/solve.py` — new, unit 1: `SolverConfig` and `solve_ode` moved here from `vector_field.py`; `solve_ode` passes its times `ts` to `stepsize_controller` (B6, unconfirmed); `solve_ode_batch` maps `solve_ode` over initial states with `jax.lax.map` and takes `batch_size` as a keyword without a default. After unit 2: `solve_ode` is annotated for a state that is an array or a pytree of arrays. | Looks good | None |
| `src/neighborwatch/continuous/vector_field.py` — unit 1: keeps `AbstractVectorField` and `ode_term`; `SolverConfig` and `solve_ode` moved to `solve.py`. After unit 2: `AbstractVectorField.vector_field` is annotated for a pytree of arrays, and the docstring says that a field with such a state documents its `dim`. | Confirmed | None |
| `src/neighborwatch/continuous/__init__.py` — unit 1: imports `SolverConfig` and `solve_ode` from `solve.py`, and exports `solve_ode_batch`. Unit 2: exports `VariationalEquations`; the export of `TangentODE` is gone. | Confirmed | None |
| `src/neighborwatch/data/utils.py` — unit 1: `generate_ode_dataset` calls `solve_ode_batch` with its own `batch_size` in place of its inner `solve_batch`. Unit 5: `generate_ode_dataset` builds a `TimeSeriesDataset` without the removed `coordinates` argument. | Agree with the edits. The remaining generate_ode_dataset function seems to belong in dataset.py. | Moved generate_ode_dataset to data/dataset and deleted the now empty data/utils. Used Claude Code to clean up broken dependencies but worth checking if any remain in the docs. |
| `src/neighborwatch/misc.py` — unit 1: `calculate_lyapunov` moved to `analysis/lyapunov.py`; `solve_batch` renamed `predict_batch`, which takes `batch_size` as a keyword and uses `jax.lax.map` in place of `ott.utils.batched_vmap`. | Confirmed. Maybe worth thinking if the remaining functions have better places to live in. | To be discussed |
| `src/neighborwatch/analysis/lyapunov.py` — unit 1: `calculate_lyapunov` moved in from `misc.py`, with `jax.lax.map` in place of `ott.utils.batched_vmap` at the same batch size. Unit 2: `lyapunov_naive` and `lyapunov_gr` solve `VariationalEquations` at order 1 with `solve_ode` and take a `SolverConfig` in place of `solver`, `rtol`, `atol` and keyword arguments; `lyapunov_nonlinear` uses `solve_ode_batch` as a plain `vmap`, and its `key` has no default and comes before the defaulted arguments; `calculate_lyapunov` passes a `SolverConfig` with its former tolerances. After unit 2: the two Lyapunov functions pass and receive the pair `(center, displacements)`. | Don't like configs baked in the function body. | Made calculate_lyapunov accept explicit solver config and set the default to the values used in scripts/data_generation/generate_ode_data. |
| `src/neighborwatch/models/abstract.py` — unit 1: `AbstractVectorFieldModel` fixes `context_length` at 1 as a static field that no constructor takes. | Confirmed | None |
| `src/neighborwatch/models/neuralode.py` — unit 1: `NeuralODE` loses its own `context_length`. | Confirmed | None |
| `scripts/analysis_lyapunov.py` — unit 1: imports `calculate_lyapunov` from `neighborwatch.analysis.lyapunov`. Unit 5: the load lines build a training view and a test view with the training standardization, after `downsample`, at the level `noise_std_relative` and the literal seed 0 (B5, unconfirmed); the order is now standardization by the clean training statistics, then noise. | Confirmed | None |
| `scripts/analysis_sinkhorn.py` — unit 1: calls `predict_batch` with the batch size of 5000 that `solve_batch` held. Unit 5: the load lines build the same two views as `analysis_lyapunov.py`, with the same order and seed. | Confirmed | None |
| `tests/test_vector_field.py` — unit 1: `solve_ode_batch` equals `solve_ode` on each initial state within `TOL["linear_solve"]`, at batch sizes `None`, `0` and 3 over 7 states. Unit 2: `unpack` inverts `pack`, with and without a time axis; at order 1 the displacement derivative is `jacobian(field, c) @ d` on Lorenz63; the linear field of the tests moved to `tests/helpers.py`. After unit 2: the test of `pack` against `unpack` is deleted with the two methods; a new test solves `VariationalEquations` of a linear field against the matrix exponential and checks the time axis of both arrays. Unit 4: the standardized Lorenz63 test builds a `Standardization`. | Confirmed | None |
| `tests/test_models.py` — unit 1: a built `NeuralODE` has `context_length == 1`, and passing `context_length=2` raises `TypeError`. | Not sure if this behavior is something worth writing tests for. | To be discussed. |
| `src/neighborwatch/continuous/variational.py` — new, unit 2, method core: `VariationalEquations`, an `AbstractVectorField` with a flat state of the center followed by the displacements, at order 1 or 2, with `pack` and `unpack`. Its `vector_field` carries the arithmetic of `_VariationalEquations` unchanged. After unit 2, on Joon's decision of 2026-12-01 in the session: the state is the pair `(center, displacements)` and no longer a flat array; `pack`, `unpack` and `num_displacements` are gone, and `dim` is that of the inner field. The arithmetic is unchanged. | Looks good. | Added docstring citing Nzoyem et al. 2025 for the second order Taylor expansion using nested JVPs. |
| `src/neighborwatch/continuous/tangent.py` — deleted, unit 2: `TangentODE` is `VariationalEquations` at order 1. | Confirmed | None |
| `src/neighborwatch/losses/propagation.py` — unit 2, method core: `_solve_variational` calls `solve_ode` on a `VariationalEquations` with `model.solver`; `_VariationalEquations` is deleted. On one fixed batch the outputs of `second_order` and `first_order` differ from those before by at most a relative 2.8e-14. After unit 2, method core: `_solve_variational` passes and receives the pair, without `pack` and `unpack`. Unit 3, method core: renamed `losses/evolution.py` with `git mv`; git records the rewrite as a deletion and a new file. | Confirmed | None |
| `src/neighborwatch/losses/evolution.py` — new, unit 3, method core: the content of `losses/propagation.py` under its new name. One public entry, `evolve_neighborhood(model, ts, center0, neighbors0, *, method)`, dispatches in its body on `"second_order"`, `"first_order"` and `"exact"`, raises `ValueError` on another name, and raises when a method of the variational equations gets a model that is not an `AbstractVectorFieldModel`; `second_order`, `first_order`, `exact`, `Propagation`, `PROPAGATIONS` and `get_propagation` are removed; the private `_model_requirement` gives the model class of each method (B9, unconfirmed); `exact_neighbor_solve` stays public. | Don't like the name _model_requirement, which is too generic. Also feel like this paired method, requirement, and computation might be better abstracted into a Strategy pattern, but not sure how worth it will be to invest in another refactor. | To be discussed. |
| `scripts/data_generation/generate_ode_data.py` — unit 2: the `lyapunov_gr` call passes a `SolverConfig` with the tolerances of the system configuration. Unit 4: imports `hash_arrays` from `neighborwatch.utils.hashing` and calls it in place of `hash_trajectories`, which computed the same digest; nothing else changes until unit 6. Unit 6: the work of `main` moves into `generate_datasets`, which takes the resolved settings as arguments and returns a `TimeSeriesDataset` per split; `main` instantiates the system, calls it and saves each dataset with `to_hdf5`. `to_xarray`, the local `solve_ode_batch` and `estimate_lyapunov_spectrum` are removed: the solves call `neighborwatch.continuous.solve_ode_batch` with the configuration's `batch_size`, and the Lyapunov spectrum is `calculate_lyapunov`, which solves at `rtol=atol=1e-7` with no bound on the steps in place of the system's tolerances with 4096 steps. The period is estimated once, on the split named `train`, and sets the times of every split (decision 10.17); settings without that split raise `ValueError`. The initial states keep their keys, `init_mean` and `init_std`. | Confirmed. Note that the changes to lyapunov.py fixes the tolerance change made previously. Also generate_ode_data and generate_ode_dataset in the neighborwatch package has somewhat overlapping duties. Anyway to reuse the logic instead of having two independent implementations? | To be discussed. |
| `tests/test_lyapunov.py` — new, unit 2: for a symmetric linear field, the exponents of `lyapunov_gr` equal the sorted eigenvalues within a bound derived from the time span and the leading minors of the eigenvector matrix. The test passed on the code before the rewrite. | Confirmed | None |
| `tests/helpers.py` — unit 2: `LinearField`, shared by two test files, and `TOL["lyapunov_solve"]`. Unit 3: `TOL["propagation"]` is renamed `TOL["neighborhood_evolution"]`; `TOL["weighted_sum"]` is removed with its one test; the reason of `TOL["trajectory_term"]` names the zero vector field of its new test. Unit 4: `lorenz63_dataset(num_trajectories, t_end, *, seed)` builds the clean Lorenz63 data of four test files with the burn-in, step and solver settings that each of them used; `TOL["standardized_mean"]` and `TOL["standardization_round_trip"]` for the new laws of `Standardization`. | Confirmed | None |
| `src/neighborwatch/losses/loss.py` — unit 3, method core: the field and the argument `propagation` of `Loss` are named `evolution`; the constructor and `check` read `_model_requirement` of `evolution.py`. What the loss computes is unchanged. | Confirmed | None |
| `src/neighborwatch/losses/prediction.py` — unit 3, method core: the argument `propagation` of `rollout` is named `evolution`, and the neighbors are evolved by `evolve_neighborhood`. What the prediction computes is unchanged. | Confirmed | None |
| `src/neighborwatch/losses/terms.py` — unit 3, method core: `AbstractTerm` gives concrete defaults (no neighbors, no exact neighbors, no Jacobians, any model) as properties, and each term overrides only what differs; `_CenterTerm` is deleted, and the two regularizations derive from `AbstractTerm`; `JacobianMatchingTerm` takes the true system as `system` and computes its targets by `analysis.jacobian.jacobian`; `JacobianTargets` and `true_system_targets` are removed. No term changes what it computes. | Confirmed | None |
| `src/neighborwatch/losses/__init__.py` — unit 3, method core: exports `evolve_neighborhood` and `exact_neighbor_solve` from `evolution.py`; the exports of the removed names are gone. | Confirmed | None |
| `scripts/training/configs/method/vanilla.yaml` — unit 3: the key `propagation` of the loss is named `evolution`. | Confirmed | None |
| `scripts/training/configs/method/dyslim.yaml` — unit 3: the key `propagation` of the loss is named `evolution`. | Confirmed | None |
| `scripts/training/configs/method/neighborhood.yaml` — unit 3: the key `propagation` of the loss is named `evolution`. Unit 7: the `selection` block writes out `radius_bins: 1024`. | Confirmed | None |
| `scripts/training/configs/method/efficient_neighborhood.yaml` — unit 3: the key `propagation` of the loss is named `evolution`. Unit 7: the `selection` block writes out `radius_bins: 1024`. | Confirmed | None |
| `tests/test_losses.py` — unit 3: the tests call `evolve_neighborhood` and the argument `evolution`; the weighted-sum test is deleted (decision 10.10); the rotation test is replaced by a zero vector field on data that jump by `c` after the first time, against `mean(c**2) * (T - 1) / T`; a new test: `evolve_neighborhood` raises on an unknown method; the Jacobian matching tests pass the true system to `JacobianMatchingTerm`. Unit 5: `_segment_loader` gives `SegmentLoader` the arrays `t` and `u` of the same zeros. | Confirmed | None |
| `src/neighborwatch/utils/hashing.py` — new, unit 4: `hash_arrays(*arrays)`, the SHA-256 over the dtype, the shape and the C-order bytes of each array (B3, unconfirmed). | Confirmed | None |
| `src/neighborwatch/data/dataset.py` — unit 4: `hash_trajectories` is replaced by `hash_arrays`, which gives the same digest; `to_hdf5` writes the layout that `from_hdf5` reads and raises when the trajectories have different times or when the period or the Lyapunov spectrum is `None`; `from_hdf5` raises on a file without a stored content hash (decision 10.15). `Coordinates`, `add_noise` and `standardize` stay until unit 5. Unit 5: `TimeSeriesDataset` is the file as loaded, with the fields `t`, `u`, `period`, `lyapunovs` and `content_hash`; `Coordinates`, the field `coordinates`, `add_noise` and `standardize` are removed; `downsample` stays (B4, unconfirmed). | Confirmed. Right now, it seems we are using the same t array for all trajectories, yet storing multiple copies of t in the TimeSeriesDataset. Worth fixing at this stage? | To be discussed |
| `src/neighborwatch/neighborhood/cache.py` — unit 4, method core, the hash helper only: `_hash_array` is replaced by `hash_arrays`, which gives the same digest on one array, so no cached table is invalidated. Unit 8: deleted (B7). `_write_table` and `_read_table` became `NeighborTable.save` and `NeighborTable.load`, `cache_key` became `SelectionSettings.cache_key`, and `load_or_build_table` and `validation_table` moved to `selection.py` unchanged. | Confirmed | None |
| `src/neighborwatch/transforms/bijections.py` — unit 4: `Standardization` replaces `Standardize`: an `AbstractBijection` with the float64 NumPy leaves `mean` and `scale`, the static field `source`, and `Standardization.compute(u)` (decision 10.12). The abstract methods of `AbstractBijection` take and return JAX arrays and have docstrings. | Confirmed | None |
| `src/neighborwatch/transforms/__init__.py` — unit 4: exports `Standardization` in place of `Standardize`; a module docstring. | Confirmed | None |
| `src/neighborwatch/transforms/transformed.py` — unit 4: docstrings and annotations for the clean scope; `TransformedODE` computes what it did. | Confirmed |  None|
| `pyproject.toml` — unit 4: `src/neighborwatch/transforms` joins the clean scope and ruff's copy of it (B10). | Confirmed | None |
| `tests/test_dataset_identity.py` — unit 4: the fixture comes from `lorenz63_dataset`, with a placeholder period and spectrum that the file needs; `write_hdf5` is removed in favor of `to_hdf5`, and a file with another stored hash or none is a rewritten copy; new tests: a dataset survives `to_hdf5` and `from_hdf5` with the same hash, `to_hdf5` raises on different times and on a missing period, a file without a stored hash raises, `hash_arrays` equals a pinned literal that `hash_trajectories` gave at `a799c80`, `Standardization.compute` standardizes its own source and inverts, and a `Standardization` built from JAX arrays holds NumPy arrays. Unit 5: the tests of the view use `DatasetView` and keep the laws of round 1: the standard deviation of `view.noisy` is `sqrt(1 + p**2)` within a bound derived from the number of points; one seed gives one noise, another seed other noise, and `view.clean` does not depend on the seed; two files of one shape get different noise; the noise of the first `n` trajectories does not depend on the count; each field of the view and of its standardization enters the digest, and the digest reads the resolved count; `is_statistics_source` is true for the training view and false for another file or count; the arrays of a view are read-only; a count outside the file raises. | Some tests look trivial. test_standardization_holds_numpy_arrays is essentially testing np.asarray, no? test_standardization_of_its_own_source also looks like a roundabout testing of Standardization itself. Worth weeding out trivial tests. | To be discussed. |
| `tests/test_neighbor_cache.py` — unit 4: the local Lorenz63 generator is replaced by `lorenz63_dataset` with the same settings. Unit 5: the training set is `view.noisy` of a `DatasetView`, the loader takes `view.t` and `view.noisy`, the changed views replace the dataset and the standardization, and the validation split is a view of another file under the same standardization. Unit 7: `test_every_field_changes_the_key` changes `radius_bins` too, and patches `SELECTOR_VERSION` to its value plus one, since the value is now 2. Unit 8: the tests import from `selection` and call `SelectionSettings.cache_key`; the second call of `test_second_call_reads_the_cache` uses the same PRNG key, since under `annulus` another key names another entry. New: two PRNG keys give two cache keys under `annulus` and one under `nearest`; a table survives `save` and `load` with equal arrays and dtypes; `load` with another hash raises. | This test file looks quite verbose. Why? Can we do better? Also noticing that there are a lot of helper methods present compared to other tests. | To be discussed. |
| `tests/test_neighbor_selection.py` — unit 4: the fixture builds its data by `lorenz63_dataset` with the same settings. Unit 7: the helpers `relative_spread` and `stored` are replaced by `NoiseLevel.relative_spread()` and `NeighborTable.stored(center)`; the fixture and `search_at_radii_of` convert each table to NumPy leaves once, which takes the file from 29 s to 20 s; `find_outer_radius` is called with `radius_bins=1024`. New tests: the outer radius and the tables under both strategies are equal at a chunk size of 500, which divides the 4000 centers, and at 256, which does not; a `radius_bins` of 0 or 1 raises. | Confirmed | None |
| `tests/test_training_bridge.py` — unit 4: the fixture builds its data by `lorenz63_dataset` with the same settings. Unit 5: the test builds the training view of `train_baselines.py` from the configuration's noise level and seed, checks that it is the source of its statistics, and gives the loader `view.t` and `view.noisy`. | Confirmed | None |
| `src/neighborwatch/data/identity.py` — unit 5: `DatasetView` is a frozen dataclass of the dataset, its `Standardization`, `num_trajectories` (`None` for all), `noise_level` and `noise_seed`, built by its plain constructor (decisions 10.11 and 10.13). `t`, `clean` and `noisy` are cached, read-only NumPy arrays of the view's trajectories; `clean` raises without `jax_enable_x64`. The noise is drawn for the whole file from NumPy's default generator seeded with `noise_seed` and the first 64 bits of the content hash, then cut to the view. `digest()` hashes the content hash, the resolved count, the noise level and seed, and the source, mean and scale of the standardization; `is_statistics_source` compares the source with `hash_arrays` of the view's unstandardized states. `ViewedSplit`, `split_noise_seed`, `load_view` and `apply_view` are removed. | view.py seems to be a better name for this module. Also, what is entropy? Does numpy rng not have something like fold_in? Finally, aren't cached properties already readonly? Do we need a dedicated _read_only helper? | Name changed from identity.py to view.py. Working out inconsistencies in the docs deferred to Claude. |
| `src/neighborwatch/data/__init__.py` — unit 5: the exports of `Coordinates`, `ViewedSplit`, `load_view` and `apply_view` are removed. | Confirmed | None |
| `src/neighborwatch/data/loaders.py` — unit 5: `SegmentLoader` takes the arrays `t` and `u` as its first two arguments in place of a dataset, and raises when their first two axes disagree; `get_trajectory_segments`, `_segments` and `_eligible_slots` take the arrays (decision 10.14). The method files call the partial with the keywords they had. | Confirmed | None |
| `scripts/training/train_baselines.py` — unit 5: two `from_hdf5` loads, a training view standardized by `Standardization.compute` of its unstandardized states, and a validation view with the same standardization; the script raises when the training view is not the source of its statistics; the table and the loaders read `view.t` and `view.noisy`. Unit 8: `load_or_build_table` and `validation_table` are imported from `neighborhood.selection`; the two calls are unchanged. | Confirmed | None |
| `scripts/data_generation/configs/config.yaml` — unit 6: `batch_size: 0`, one `vmap` per split, with a comment that the content hash of a stored file depends on it (decision 10.16). | Confirmed | None |
| `tests/test_data_generation.py` — new, unit 6, slow: for Lorenz63 with 3 trajectories per split over short spans, the three datasets share one period and one sampling interval; each has a finite Lyapunov spectrum of length 3; two calls with the same settings give the same content hashes; a dataset survives `to_hdf5` and `from_hdf5`; settings without a split named `train` raise. The test loads the script by path. | Confirmed | None |
| `src/neighborwatch/neighborhood/selection.py` — unit 7, method core: the constants `_CENTER_CHUNK` and `_HISTOGRAM_BINS` are gone. `radius_bins: int = 1024` is a field of `SelectionSettings`, at least 2, which `cache_key` reads with the other fields; `chunk_size: int = 256` is a keyword of `find_outer_radius`, `search_neighbors` and `build_neighbor_table`, and `find_outer_radius` takes `radius_bins` as a keyword without a default. The histogram is a `vmap` over the centers of a chunk and a `jax.lax.scan` over the chunks with the histogram as carry, plus one `vmap` over the centers left over; the search is `_select_center`, a function of one center, mapped by `jax.lax.map` with `batch_size=chunk_size`; `_padded_chunks`, `_histogram_chunk`, `_select_chunk` and the masks of padded centers are removed (decision 10.18). `SELECTOR_VERSION` is 2, so every cache key changes. On the fixture of the test file the tables under `annulus` and `nearest` and the outer radius at the default settings are equal to those before. Unit 8, method core, the search unchanged: `SelectionSettings.cache_key(view, *, key)` digests the view's digest, `SELECTOR_VERSION` and every field as before, and under `annulus` also the PRNG key's data by `hash_arrays` (decision 10.21); a key under `nearest` keeps its value. `load_or_build_table` and `validation_table` moved here from `cache.py` with their behavior unchanged (B7), and the module docstring describes the cache. | Confirmed for now. We will be looking at the neighbor selection algorithm in depth later, so not scrutinizing for now. The module feels less clear than othe parts of the codebase though. | None for now. |
| `src/neighborwatch/neighborhood/noise.py` — unit 7, method core: `NoiseLevel.relative_spread()`, the difference of the two estimates relative to the third-order one; the docstring of `estimate_noise_level` cites Gasser et al. 1986 and Dai et al. 2017, and that of `_robust_scale` cites Hampel 1974. | Noise level and estimate_noise_level is really tightly coupled, so the latter could be an alternate constructor for the former. Not sure if we do the refactor though, since if we add other noise estimators, we would need another refactor then. | To be discussed. |
| `src/neighborwatch/neighborhood/table.py` — unit 7, method core: `NeighborTable.stored(center)`, the valid slots of a row as a NumPy array, for JAX or NumPy leaves. Unit 8, method core: `NeighborTable.save(path, *, u_hash)` and the class method `NeighborTable.load(path, *, u_hash)` replace `_write_table` and `_read_table` with the same file format, the fields by `dataclasses.fields`; `load` raises when the stored hash differs (R11, decision 10.22). | Instead of haveing noise_second and third_order separately as attributes, why not just have the noise level? Also, noise level should be optional I feel, since if we have an inner radius specified, then noise level does not affect neighbor selection. It would also simplify table construction for the validation data case. | To be discussed. |
| `docs/decisions/0002-model-contract.md` — unit 9: amended for one solve module, the batched solve, the fixed context length and `VariationalEquations` with its pair state. | Confirmed | None |
| `docs/decisions/0003-dataset-identity.md` — unit 9: amended for the dataset as the file, `DatasetView` as the owner of the transforms, `Standardization`, the required content hash and the generation script. | Confirmed | None |
| `docs/decisions/0004-neighbor-table.md` — unit 9: amended for `radius_bins`, `chunk_size`, the table's own `save` and `load`, and the cache key with the PRNG key. | Confirmed | None |
| `docs/decisions/0005-loss-of-terms.md` — unit 9: amended for `evolve_neighborhood`, the defaults of `AbstractTerm` and `JacobianMatchingTerm(system)`. | Confirmed | None |
| `docs/coding-standards.md` — unit 9: R1 names `continuous/variational.py`; R2 allows a frozen dataclass to hold a module with NumPy leaves; `transforms` in the clean scope. | Confirmed | None |
| `CLAUDE.md` — unit 9: the wording of R1, and the fact that a commit by Claude is authored as Claude in a local clone. | Confirmed | None |
| `.claude/agents/implementer.md` — unit 9: the method core includes `continuous/variational.py`; the commit is authored as Claude. | Confirmed | None |
| `docs/architecture.md` — unit 9: the module map and the data flow after round 2. | Confirmed | None |
| `docs/datasets/lorenz63.md` — unit 9: the generation, the noise and the preprocessing as the code of round 2 does them, and a line that the record is rewritten when the files are regenerated. | Confirmed | None |
| `docs/verification.md` — unit 9: an open row for the first run on regenerated data (decision 10.23). | Confirmed | None |

### Round 3: from `79f5d0e`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-01-contracts.md` — status `in-progress`; this round opened. The rows of this round. The documents commit: status `landed`; *Summary*, *Design*, *Tests* and *Open issues* gain round 3, and the open issue on the tolerances of the Lyapunov spectra is removed as closed. | Confirmed | None |
| `docs/index.md` — this document `in-progress` again. The documents commit: this document `landed`. | Confirmed | None |
| `docs/architecture.md` — the module of `DatasetView` is named `view`, after the rename of `79f5d0e`. With `misc.py` deleted: its line is removed from the module map, and the line of `io.py` names `load_experiment`. The documents commit: the list of test files names `test_neighbor_draws`. | Confirmed | None |
| `docs/glossary.md` — the code name of the dataset view is `DatasetView` in `data/view.py`. | Confirmed | None |
| `docs/datasets/lorenz63.md` — the two citations of `data/identity.py` name `data/view.py`. The documents commit: the Lyapunov spectrum is solved at the tolerances of the system file, as every other solve. | Confirmed | None |
| `src/neighborwatch/continuous/variational.py` — method core, whitespace only: the trailing space in the docstring that `79f5d0e` added is removed by the `trailing-whitespace` hook. | Confirmed | None |
| `src/neighborwatch/data/__init__.py` — the imports are sorted by ruff after the rename of `identity.py` to `view.py`. | Confirmed | None |
| `tests/test_neighbor_cache.py` — the imports are sorted by ruff after the rename. With the single time axis: the three tests of the draws read the number of time points from `view.t.shape[0]`. With the table of four arrays: the two lists of field names lose the noise fields, and `test_second_call_reads_the_cache` counts the builds by a `monkeypatch` of `selection.build_neighbor_table`, in place of the removed parameter `build`. After Joon's row of round 2, the file keeps the cache key, `save` and `load`, the cache and the validation table, at 153 lines from 427. The tests of the loader's draws moved to `tests/test_neighbor_draws.py` with their helpers. `assert_tables_equal` is replaced by `eqx.tree_equal`, which compares dtypes too. `changed_views` is replaced by one changed view, since `tests/test_dataset_identity.py` checks each field of the digest. The fixtures build their view by `training_view`. | Confirmed | None |
| `src/neighborwatch/data/view.py` — the content of `data/identity.py` under the name that Joon gave it in `79f5d0e`; no line of it differs. With the single time axis: `DatasetView.t` is the dataset's shared, read-only time axis, a plain property. After Joon's questions on the row of round 2: the variable `entropy` is named `seed`, with a comment that NumPy mixes a sequence of integers into one seed; `_read_only` is deleted, since `clean` is NumPy's read-only view of a JAX array and `noisy` sets its own write flag, without a copy. The noise of a view changes with the content hash of its dataset (*Tests*). | Confirmed | None |
| `src/neighborwatch/analysis/lyapunov.py` — `calculate_lyapunov(model, t, u0, config, *, batch_size)` takes a required `SolverConfig` in the position that `solve_ode_batch` gives it, and `batch_size` as a keyword; the default config of `79f5d0e` is gone, so each caller names its settings. | Confirmed | None |
| `src/neighborwatch/analysis/jacobian.py` — `one_step_jacobian` takes a required `SolverConfig` in place of the default `SolverConfig(atol=1e-7, rtol=1e-7)`. Nothing in `src/`, `scripts/` or `tests/` calls it. | Confirmed | None |
| `scripts/data_generation/generate_ode_data.py` — `generate_datasets` passes its `solver_config` to `calculate_lyapunov`, so the Lyapunov spectrum is solved at the tolerances of the system file with no bound on the steps, as the trajectories are. With the reduced `generate_ode_dataset`: `generate_datasets` calls it for the trajectories of each split and adds the period and the Lyapunov spectrum with `copy.replace`, in place of its own solve and `np.tile`. | Confirmed | None |
| `scripts/analysis_lyapunov.py` — passes `SolverConfig(rtol=1e-8, atol=1e-10, max_steps=None)` to `calculate_lyapunov`, the tolerances of the five system files, in place of the function's default. With `misc.py` deleted: `load_experiment` is imported from `neighborwatch.io`. | Confirmed | None |
| `src/neighborwatch/data/dataset.py` — `TimeSeriesDataset.t` is one time axis of shape `[time]` that the trajectories share, where it was a copy per trajectory; the content hash is `hash_arrays(t, u)` of that axis, so every content hash changes. The dataset holds read-only views of `t` and `u`, and the caller's arrays keep their write flag. `__getitem__` returns the shared times with the states of one trajectory, `__len__` counts the rows of `u`, and the class docstring names the map-style protocol. `to_hdf5` loses the check of different times, which cannot occur. `generate_ode_dataset(ode, ts, u0, solver_config, *, batch_size)` solves from states that are already on the attractor: the burn-in, the draw of the initial states and the exclusive pair `n_data` and `u0` are gone, and `batch_size` has no default. The module docstring names the function, in place of the sentence that `79f5d0e` added. | Confirmed | None |
| `src/neighborwatch/data/loaders.py` — `SegmentLoader`, `get_trajectory_segments` and `_segments` take the shared times of shape `[time]`; the loader raises when `t` does not have one time per point of a trajectory, and reads the counts of trajectories and of points from `u`. `Batch.ts` keeps its shape `[batch, time]`. | Confirmed | None |
| `scripts/analysis_sinkhorn.py` — indexes the shared time axis of the test view, `view_test.t[idx_long]`. With `misc.py` deleted: `predict_batch` is a function of the script, unchanged, and `load_experiment` is imported from `neighborwatch.io`. | Confirmed | None |
| `tests/helpers.py` — the import of `generate_ode_dataset` from `data/dataset.py`, from `79f5d0e`. `lorenz63_dataset` draws the standard normal states and runs the burn-in of 50 time units itself, then calls the reduced `generate_ode_dataset`; its states are bit-equal to those before (*Tests*). `training_view`, moved in from `tests/test_dataset_identity.py` for the two neighbor test files; `TOL["standardized_mean"]` is removed with its one test. | Confirmed | None |
| `tests/test_dataset_identity.py` — the import from `data/view.py`, from `79f5d0e`. With the single time axis: `reversed_dataset` reverses the states only; the test of the trajectory count compares the shared times; the half of the `to_hdf5` test on different times is removed with the check, and the test is named `test_to_hdf5_raises_without_a_period`. New: a write through the dataset's `t` or `u` raises, and the array that the caller passed in can still be written. After Joon's row of round 2: `test_standardization_holds_numpy_arrays` is deleted, and `test_standardization_of_its_own_source` is replaced by the round-trip law in `tests/test_vector_field.py`; the unit variance stays covered by the law of the noisy variance and the source by the test of the statistics source, and the zero mean is no longer asserted. `training_view` moved to `tests/helpers.py`. | Confirmed | None |
| `tests/test_losses.py` — `_segment_loader` passes one time axis. | Confirmed | None |
| `src/neighborwatch/losses/evolution.py` — method core, after Joon's row of round 2: `_model_requirement` is the public `required_model_class`, with a docstring of its arguments and returns. `evolve_neighborhood` checks its model against that function, in place of its own `isinstance` check and its own `match` on the method names, so the class that a method needs is stated once; `_unknown_method` is folded into the one place that raises it. What each method computes is unchanged. | Looks good. | None |
| `src/neighborwatch/losses/loss.py` — method core: the constructor and `check` call `required_model_class`. | Confirmed | None |
| `src/neighborwatch/losses/__init__.py` — method core: exports `required_model_class`. | Confirmed | None |
| `src/neighborwatch/neighborhood/noise.py` — method core, after Joon's rows of round 2 on `noise.py` and `table.py`: `estimate_noise_level(u, *, order)` returns one float, the estimate from differences of order `order` by `np.diff`, divided by the square root of the central binomial coefficient `C(2 order, order)`, which is the 6 and the 20 of the code before. It raises on an order below 1 and on trajectories with no more time points than the order. `NoiseLevel` and its `relative_spread` are removed. On the fixture of the selection tests the estimate at order 2 is bit-equal to the one before, and the estimate at order 3 differs by a relative 1.8e-15 (*Tests*). | Confirmed | None |
| `src/neighborwatch/neighborhood/table.py` — method core: the fields `noise_second_order` and `noise_third_order` are removed, so a stored table has four arrays; the docstring of `inner_radius` says that the noise estimate is its quotient by the inner multiplier. | Confirmed | None |
| `src/neighborwatch/neighborhood/selection.py` — the import of `DatasetView` from `data/view.py`, from `79f5d0e`. Method core: `build_neighbor_table` reads the noise estimate at order 2; `search_neighbors` loses its argument `noise`, and `validation_table` no longer rebuilds a `NoiseLevel` from the training table; `load_or_build_table` loses its parameter `build`, which only a test passed, together with the alias `Builder`. `SELECTOR_VERSION` is 3, since the stored file has other fields, so every cache key changes. The tables of the fixture are equal to those before (*Tests*). | Confirmed | None |
| `tests/test_neighbor_selection.py` — the noise tests call `estimate_noise_level` at order 2 and at order 3; `relative_spread` is a helper of the test file again, since nothing in the package reads the comparison of the two orders; `search_at_radii_of` passes no noise, and the test of the radii compares the inner radius with 8 times the estimate at order 2. New: an order below 1 raises, and so do trajectories with no more time points than the order. | Confirmed | None |
| `tests/test_models.py` — `test_context_length_is_fixed_at_one` is deleted, after Joon's row of round 2: it asserted a constant and that Python rejects an unknown keyword. | Confirmed | None |
| `tests/test_vector_field.py` — new, moved from `tests/test_dataset_identity.py` and made a Hypothesis law: `inverse` of a `Standardization` returns the state that the standardization took, within `TOL["standardization_round_trip"]`. | Confirmed | None |
| `tests/test_neighbor_draws.py` — new: the tests of the loader's neighbor draws, from `tests/test_neighbor_cache.py`, with `neighbor_loader`, `first_batch`, `point_indices`, `eligible_counts` and `RepeatedSegment`. `test_drawn_neighbors_are_distinct_stored_neighbors` and `test_no_neighbor_starts_near_the_end` are one test, which asserts what both did except the weaker of their two subset checks. | Confirmed | None |
| `src/neighborwatch/misc.py` — deleted, after Joon's row of round 2: `load_experiment` moved to `io.py`, `predict_batch` moved to its one caller, and the four re-exported metrics had no reader. | Confirmed | None |
| `src/neighborwatch/io.py` — `load_experiment`, moved in unchanged from `misc.py`, beside `load_model`, which it calls. | Confirmed | None |
| `docs/decisions/0003-dataset-identity.md` — amended for the single time axis, the read-only arrays and `generate_ode_dataset`, with the two superseded designs and a line of *History*. | Confirmed | none |
| `docs/decisions/0004-neighbor-table.md` — amended for the noise estimate at a given order, the table without noise fields and `SELECTOR_VERSION` 3, with the superseded design and a line of *History*. | Confirmed | None |
| `docs/decisions/0005-loss-of-terms.md` — amended for `required_model_class`, with a line of *History*. | Confirmed | None |
| `docs/roadmap.md` — a paragraph on round 3 under *Branch 3*, and the seven items of the round appended to *Done*. | Confirmed | None |
