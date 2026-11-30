---
type: change
status: landed
updated: 2026-11-30
sources:
  - "../plans/2026-11-30-conventions.md"
---

# Change: `prune-and-fold`

## Summary

The branch deletes the code that the paper no longer needs and folds the three packages
under `packages/` into one package, `neighborwatch`, under `src/`. It changes nothing
that the remaining code computes: the loss histories of 20 training steps for Vanilla,
DySLIM and the efficient Neighborhood method are the same after the deletions and after
the fold as before them, digit for digit. It implements units 5 to 8 of the plan
[`2026-11-30-conventions.md`](../plans/2026-11-30-conventions.md).

## Design

**What was deleted, and on whose decision.** Joon agreed the list on 2026-11-30: the
tangent-evolution and pushforward losses with `pushforward.py`, the multiterm trainer
with the `multiterm` switch of every loss, the recurrent models with `nn/`,
`ODEModel`, the `jet` path of the Neighborhood propagator, the configuration
`neuralode_fixed.yaml`, `dynamical_systems/utils.py`, and `save_model`,
`save_model_eqx` and `load_model_eqx` of `io.py` (assumption A5, which Joon confirmed
in his review of `conventions`). The code is deleted and not archived (decision A8).
The recurrent models can return under the contracts that are designed next, and the
Rössler systems stay as a benchmark. The deletions are undone by `git revert 5c80592`.

**Edits of the method core (rule R1).** Each is a deletion of the agreed list; none
adds or rewrites logic. Line numbers refer to `ce1fe7f`, in the files as they were
under `packages/dynamics_discovery/src/dynamics_discovery/`.

- `pushforward.py`: the whole file.
- `loss_functions.py:3,6,8,13`: the imports of `functools.partial`, `diffrax`, `jax` and `einops.rearrange`, which only the deleted losses used; `:11`: `TangentODE` dropped from an import that keeps `AbstractODE`.
- `loss_functions.py:62,69,74`: the `multiterm` field, argument and assignment of `JacobianMatchingMSE`; `:99-102`: its branch, of which the weighted sum is kept.
- `loss_functions.py:110-255`: `tangent_evolution_matrix`, `TangentEvolutionMatchingMSE` and `PushforwardMatchingMSE`.
- `neighborhood/neighborhood.py:18`: the import of `jet`; `:210,216,220`: the `use_taylor_mode` field, argument and assignment of `NeuralNeighborhoodFlow`; `:259-273`: the branch on it, of which the body of the `else` is kept, the second-order term by nested `filter_jvp`.
- `neighborhood/neighborhood.py:314-315`: the `use_taylor_mode` and `multiterm` fields of `NeighborhoodMSELoss`; `:340-342`: the argument in its call of `NeuralNeighborhoodFlow`, which the formatter then put on one line; `:403-406`: its `multiterm` branch, of which the weighted sum is kept.
- `neighborhood/neighborhood.py:414-415,422-423,429-430`: the same two fields, arguments and keywords of `EfficientNeighborhoodMSELoss`; `:496-499`: its `multiterm` branch, of which the weighted sum is kept.

Unit 7 changed the method core in its import lines only: `dynamical_systems` became
`neighborwatch` in three imports of `loss_functions.py` and in two of
`neighborhood/neighborhood.py`, and isort added a blank line after each block.

**The package layout** is [ADR-0001](../decisions/0001-package-layout.md): one package
under `src/neighborwatch/`, with every subpackage name kept (assumption A4, confirmed
by Joon). The modules were moved with `git mv`, and `git diff -M` shows 54 renames. A
moved module changed only in its import lines, with two exceptions that the plan did
not foresee:

- `plotting/styles/__init__.py` names `neighborwatch.plotting.styles` in its docstring, where it named `matplotlib_utils.styles`.
- `tests/test_metrics_statistical.py` gained a module docstring and a function docstring, because `tests` is in the clean scope, which requires them. Its logic is unchanged.

The fold is undone by `git revert 3d7acc1`.

**One `pyproject.toml`.** The project is named `neighborwatch`, builds with
`hatchling`, and declares the union of the four dependency lists; `h5py` and `lineax`
came from the packages. The Python floor is 3.13. No installed version changed.
`scripts/checks/check_dependencies.py` lost the list of workspace members that
`conventions` had given it.

**Other edits outside the plan's lists.**

- `io.py`: the docstring of `load_model` named the deleted `save_model`; it now names `training/base.py`, which writes the checkpoints that the function reads.
- `docs/changes/2026-11-30-conventions.md` became `merged`, with Joon's confirmation of its three open choices in place of the markers. `check-changes` requires this of a change document whose branch is merged.
- `docs/architecture.md` lists the package directories in a sentence above the tree. Rule 5 of `check_docs.py` did not find them otherwise (*Open issues*).
- `CLAUDE.md`, `.claude/agents/implementer.md`, `docs/coding-standards.md`, `docs/glossary.md` and `docs/verification.md` name the new paths, and the glossary's line numbers follow the deletions.

**The plan's standing.** Assumptions A1 to A6 were confirmed by Joon in his review of
`conventions`, and A7 to A10 are as that change document records them. One command of
unit 5 departs from the plan: DySLIM runs with a batch size of 256, because the
configured 2048 needs 11.5 GB of memory and the cloud session has 7 GB. The plan's
status is `executed`.

**Round 2: the module `transforms/transformed.py`.** In his review Joon renamed
`transforms/tranformed.py`, whose name was a typo, and left the readers to this round.
The one reader was the import in `transforms/__init__.py`; with it stale, the package
did not import. `pyproject.toml` loses the `codespell` exception for the old name. The
exception's comment, and the `conventions` change document, said that the notebooks
import the module by that name. That was wrong: no notebook contains the old name, so
the rename breaks none of them.

**Round 2: two glossary terms.** Joon found "propagator" and "discrepancy" too generic
in his review, and chose their replacements on 2026-11-30. The row of the discrepancy
is now *neighborhood discrepancy*, which may change again when the paper is drafted.
The row of the propagator became two rows, *second-order variational equations* for
the system of Eq. 7 and *exact neighbor solve* for the evolution without an expansion.
"Propagator" is in their *Avoid* cells, because the chaos literature uses it for the
tangent linear propagator, the Jacobian of the flow map, which is a first-order object.
The roadmap's item on ablations uses the new names.

## Bugs fixed

None. `conventions` had left `packages/dynamics_discovery/pyproject.toml` at a Python
floor of 3.12 while the code used `copy.replace`; the single `pyproject.toml` declares
3.13.

## Tests

On the final commit, with `JAX_PLATFORMS=cpu`, `uv run just test default` ended in
`2 passed`: `tests/test_imports.py`, which imports every module of `neighborwatch`, and
`tests/test_metrics_statistical.py`, which pytest now collects. `uv run just check`
exited 0. No test is marked `slow`.

**The loss histories.** The branch has no goldens (Joon's decision of 2026-11-30). In
their place, three training runs of 20 steps were recorded on the first commit of the
branch, before any deletion, and repeated after unit 6 and after unit 7. The data are
a small Lorenz63 set made on CPU:

```
uv run python scripts/data_generation/generate_ode_data.py launcher=local \
  system=lorenz63 num_trajectories.train=8 num_trajectories.validation=8 \
  num_trajectories.test=8 system.lyapunov_estimation.t_max=20.0 \
  savedir=/tmp/nw5/data hydra.run.dir=/tmp/nw5/hydra/datagen
```

Each run is the command below with `method=vanilla`; with `method=dyslim
method.loader_partial.batch_strategy.batch_size=256`; and with
`method=efficient_neighborhood method.loader_partial.loader_cache_path=null`:

```
uv run python scripts/training/train_baselines.py launcher=local method=<method> \
  training.max_epochs=20 training.wandb_mode=disabled data.noise_std_relative=0.05 \
  data.dataset.loadpath.train=/tmp/nw5/data/lorenz63_train.hdf5 \
  data.dataset.loadpath.validation=/tmp/nw5/data/lorenz63_validation.hdf5 \
  data.dataset.loadpath.test=/tmp/nw5/data/lorenz63_test.hdf5 \
  training.savedir=<out>/results hydra.run.dir=<out>/hydra
```

The history of a run is its 20 printed lines `step=..., loss=...`, which show eight
significant digits. Before the deletions, each command was run twice and gave the same
history both times. After unit 6 and again after unit 7, the implementer and the
orchestrator each ran the three commands, and every history was identical to the
recorded one. The first and last losses are 0.10509395 and 0.07520887 for Vanilla,
0.92870707 and 1.0937849 for DySLIM, and 53.65667154 and 42.89319307 for the efficient
Neighborhood method. The histories were kept outside the repository and nothing of
them is committed.

The comparison covers the three methods on Lorenz63 with a Neural ODE. It does not
cover `NeighborhoodMSELoss` (the method `neighborhood`), `JacobianMatchingMSE`, the
other systems, the analysis scripts, or a GPU.

After round 2, `uv run just test default` ended in `2 passed` again; on the review commit
`ebf8ae6` it ended in `1 failed, 1 passed`, because `transforms/__init__.py` imported
the old module name. The three loss histories were run once more and were identical to
the recorded ones.

## Open issues

- **Not decided by the plan:** `preprocessing.py`, `continuous/fitzhugh.py`, `Chen99` and `notebooks/isochrons/` stay as they were; nothing decided whether they belong to the paper.
- **`misc.py`** stays with `calculate_lyapunov`, which `scripts/analysis_lyapunov.py` reads; the evaluation contract replaces both.
- **The notebooks no longer import** (assumption A1): they name `dynamical_systems`, `dynamics_discovery` and `matplotlib_utils`. The tag `iclr2027-submission` keeps the state in which they ran.
- **`models/abstract.py:14-15`** defines the aliases `LatentState` and `StackedLatentState`, which nothing reads since `AbstractLatentDynamicsModel` was deleted. The plan deletes from line 81 only, so they stay.
- **`check_docs.py`, rule 5,** reads every backticked span of `docs/architecture.md` with one pattern over the whole text. A fenced block shifts the pairing of the backticks after it, so directory names below the tree were not found, and the sentence that lists them sits above the tree. The same pattern is in UniversalForceReconstruction.
- **The opening commit `ce1fe7f` fails `check-changes`**, because the change document of `conventions` was still `landed` after its merge; `6746d0c` sets it to `merged`.
- **The round 2 rows of the `conventions` change document have empty *Thoughts*.** Joon confirmed its three open choices in the session, and the cells are his to fill.
- **`prek.toml`** still names `packages/` in the `files` pattern of `check-docs`. The pattern matches nothing there now, and the file was outside what unit 7 may change.
- **Neither `implementer` commit ran with the agent's push hook.** The agent file was created after the session registered the repository, so the units were briefed to a general-purpose subagent that read the file first; neither pushed.

## Review notes

### Round 1: from `db25786`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-11-30-prune-and-fold.md` — this document, opened as a draft; units 6 and 7: their rows; unit 8: completed, status `landed`. | Confirmed | None |
| `docs/index.md` — the change document of `prune-and-fold` listed, and the one of `conventions` shown as `merged`; unit 8: ADR-0001 listed, this document `landed`, the plan `executed`. | Confirmed | None |
| `docs/roadmap.md` — `conventions` marked merged, and `prune-and-fold` marked current; unit 8: units 5 to 7 appended to the Done ledger. | Confirmed | None |
| `docs/changes/2026-11-30-conventions.md` — status `merged`; the three `[unconfirmed]` markers of its round 2 replaced by Joon's confirmation of 2026-11-30. | Review complete, all good. Had done them before, but must have gotten lost during my blunder when merging the old branch into master. | Filled in the round 2 review cells. |
| `packages/dynamics_discovery/src/dynamics_discovery/pushforward.py` — method core. Deleted (unit 6 item 1); its only reader was `PushforwardMatchingMSE`. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/loss_functions.py` — method core. `tangent_evolution_matrix`, `TangentEvolutionMatchingMSE` and `PushforwardMatchingMSE` deleted with the imports that only they used (item 2); the `multiterm` field, argument and branch of `JacobianMatchingMSE` deleted, so it returns the weighted sum (item 3). | Confirmed | None |
| `src/neighborwatch/neighborhood/neighborhood.py` — method core. Unit 7 moved it here from `packages/dynamics_discovery/src/dynamics_discovery/neighborhood/` and renamed its imports; unit 6: The `multiterm` fields, arguments and branches deleted, so both losses return the weighted sum (item 3); the `jet` import and `use_taylor_mode` deleted, and the branch of `NeuralNeighborhoodFlow.rhs` replaced by the body of its `else` (item 6). | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/training/` — `multiterm.py` deleted with its export in `__init__.py` (item 3). | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/models/` — `latent_rnn.py`, `ode_model.py` and `AbstractLatentDynamicsModel` of `abstract.py` deleted, with their exports in `__init__.py` (items 4 and 5). | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/nn/` — deleted (item 4); its only reader was `models/latent_rnn.py`. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/io.py` — `save_model`, `save_model_eqx` and `load_model_eqx` deleted with the imports that only they used (item 8, assumption A5); the docstring of `load_model` names `training/base.py` as the writer of its checkpoints, in place of the deleted `save_model`. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/utils.py` — deleted, since nothing read it (item 8). | Confirmed | None |
| `scripts/training/configs/training/multiterm.yaml` — deleted with `MultitermTrainer` (item 3). | Confirmed | None |
| `scripts/training/configs/model/` — `latent_rnn.yaml` and `latent_lstm.yaml` deleted with the recurrent models (item 4), and `neuralode_fixed.yaml` deleted (item 7). | Confirmed | None |
| `scripts/training/configs/method/` — the `use_taylor_mode` line of `neighborhood.yaml` and `efficient_neighborhood.yaml` deleted (item 6). | Confirmed | None |
| `src/neighborwatch/` — the three packages folded into one with `git mv`: the modules of `dynamical_systems`, `dynamics_discovery` and `matplotlib_utils` (now `plotting/`) moved with only their import lines changed (unit 7 items 1 and 3); the method core (`neighborhood/`, `loss_functions.py`) changed in import lines only; `ruff` reordered five import blocks (first-party names moved); `metrics/__init__.py` is the one of `dynamical_systems`, `__init__.py` is empty, one `py.typed`; the docstring of `plotting/styles/__init__.py` names `neighborwatch.plotting.styles`. | Confirmed | None |
| `packages/` — deleted: the three `pyproject.toml` files, the three empty READMEs, the empty `__init__.py` of `dynamics_discovery/utils` and of `dynamics_discovery/metrics`, the second `py.typed`. | Confirmed | None |
| `pyproject.toml` — one project `neighborwatch` with the union of the four dependency lists, `hatchling`, the `cuda` extra kept, the workspace and source tables removed (item 5); the comment of `[tool.codespell]` names `neighborwatch/transforms/tranformed.py`. | Let's fix the typo and its dependencies | Changed to transformed.py. Fixing other breakages deferred to Claude. |
| `uv.lock` — regenerated; the only changes are the removed workspace members and the project renamed. | Confirmed | None |
| `tests/test_imports.py` — imports every module of `neighborwatch` (item 6). | Confirmed | None |
| `tests/test_metrics_statistical.py` — moved from `packages/dynamical_systems/tests/`; import path changed. | Confirmed | None |
| `scripts/` — import lines of the analysis and generation scripts, the `_target_` lines of the configs under `scripts/training/configs/` and `scripts/data_generation/configs/` (items 3 and 4), and `scripts/checks/check_dependencies.py`, which drops the `packages/` paths (item 6). | Confirmed | None |
| `docs/architecture.md` — unit 7: the module map of `src/neighborwatch/`, with the deleted modules gone; unit 8: the link to ADR-0001. | Confirmed | None |
| `docs/decisions/0001-package-layout.md` — unit 8: ADR-0001, one package `neighborwatch` with the subpackage names kept. | Confirmed | None |
| `docs/plans/2026-11-30-conventions.md` — unit 8: status `executed`; the body is unchanged. | Confirmed | None |
| `docs/findings.md` — unit 8: one dated line gives the paths of F5 to F10 after the fold. | Confirmed | Confirmed the new findings and removed the unconfirmed markers. Agree on all. |
| `docs/papers/watch-your-neighbors.md` — unit 8: the code paths of the open differences follow the fold. | Confirmed | None |
| `docs/glossary.md` — unit 8: the code names point at `src/neighborwatch`, with the line numbers after the deletions. | Confirmed. Confirmed most of the terms as well. Don't like propagator and discrepancy. Both are too generic. | [unconfirmed] markers removed for resolved items. To be discussed. |
| `docs/verification.md` — unit 8: the numerical test is named at its new path. | Confirmed | None |
| `docs/coding-standards.md` — unit 8: the clean scope names `src/neighborwatch`. | Confirmed | None |
| `CLAUDE.md` — unit 8: the repository facts and rule R1 name the single package. | Confirmed | None |
| `.claude/agents/implementer.md` — unit 8: the method core is named at its new path. | Confirmed | None |

### Round 2: from `ebf8ae6`

| Change | Thoughts | Modifications |
|---|---|---|
| `src/neighborwatch/transforms/__init__.py` — imports `TransformedODE` from `.transformed`, the module that Joon renamed in `ebf8ae6`. | Confirmed | None |
| `pyproject.toml` — the `codespell` exception for the old module name removed, with its comment. | Confirmed | None |
| `docs/changes/2026-11-30-prune-and-fold.md` — *Design* gains the round 2 paragraph, and *Tests* the counts after it. | Confirmed | None |
| `docs/glossary.md` — *neighborhood discrepancy* for the discrepancy; *second-order variational equations* and *exact neighbor solve* in place of the propagator; both markers removed on Joon's choice of 2026-11-30. | Confirmed | None |
| `docs/roadmap.md` — the item on ablations names the two ways to evolve a neighborhood as the glossary does. | Confirmed | None |
