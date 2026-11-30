---
type: change
status: in-progress
updated: 2026-11-30
sources:
  - "../plans/2026-11-30-conventions.md"
---

# Change: `prune-and-fold`

## Summary

The branch deletes the code that the paper no longer needs and folds the three packages
under `packages/` into one package, `neighborwatch`, under `src/`. It changes nothing
that the remaining code computes. It implements units 5 to 8 of the plan
[`2026-11-30-conventions.md`](../plans/2026-11-30-conventions.md). This document is a
draft until unit 8.

## Design

Unit 8 writes this section: the deletions in the method core by file and line, the
package layout, and the standing of the plan's assumptions.

## Bugs fixed

None so far.

## Tests

Unit 8 writes this section. The comparison that the branch rests on is a loss history
of 20 training steps for each of three methods, recorded before any deletion (unit 5)
and repeated after units 6 and 7.

## Open issues

- The round 2 rows of the `conventions` change document have empty *Thoughts*. Joon confirmed its three open choices in the session of 2026-11-30 after the merge, and the document is `merged` on that word; the cells are his to fill.
- The opening commit `ce1fe7f` of this branch fails `check-changes`: once `conventions` was merged, its change document had to be `merged` to be skipped, and it was still `landed`. The commit after it sets the status.

## Review notes

### Round 1: from `db25786`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-11-30-prune-and-fold.md` — this document, opened as a draft; unit 6: the rows of the deletions. | | |
| `docs/index.md` — the change document of `prune-and-fold` listed, and the one of `conventions` shown as `merged`. | | |
| `docs/roadmap.md` — `conventions` marked merged, and `prune-and-fold` marked current. | | |
| `docs/changes/2026-11-30-conventions.md` — status `merged`; the three `[unconfirmed]` markers of its round 2 replaced by Joon's confirmation of 2026-11-30. | | |
| `packages/dynamics_discovery/src/dynamics_discovery/pushforward.py` — method core. Deleted (unit 6 item 1); its only reader was `PushforwardMatchingMSE`. | | |
| `packages/dynamics_discovery/src/dynamics_discovery/loss_functions.py` — method core. `tangent_evolution_matrix`, `TangentEvolutionMatchingMSE` and `PushforwardMatchingMSE` deleted with the imports that only they used (item 2); the `multiterm` field, argument and branch of `JacobianMatchingMSE` deleted, so it returns the weighted sum (item 3). | | |
| `src/neighborwatch/neighborhood/neighborhood.py` — method core. Unit 7 moved it here from `packages/dynamics_discovery/src/dynamics_discovery/neighborhood/` and renamed its imports; unit 6: The `multiterm` fields, arguments and branches deleted, so both losses return the weighted sum (item 3); the `jet` import and `use_taylor_mode` deleted, and the branch of `NeuralNeighborhoodFlow.rhs` replaced by the body of its `else` (item 6). | | |
| `packages/dynamics_discovery/src/dynamics_discovery/training/` — `multiterm.py` deleted with its export in `__init__.py` (item 3). | | |
| `packages/dynamics_discovery/src/dynamics_discovery/models/` — `latent_rnn.py`, `ode_model.py` and `AbstractLatentDynamicsModel` of `abstract.py` deleted, with their exports in `__init__.py` (items 4 and 5). | | |
| `packages/dynamics_discovery/src/dynamics_discovery/nn/` — deleted (item 4); its only reader was `models/latent_rnn.py`. | | |
| `packages/dynamics_discovery/src/dynamics_discovery/io.py` — `save_model`, `save_model_eqx` and `load_model_eqx` deleted with the imports that only they used (item 8, assumption A5); the docstring of `load_model` names `training/base.py` as the writer of its checkpoints, in place of the deleted `save_model`. | | |
| `packages/dynamical_systems/src/dynamical_systems/utils.py` — deleted, since nothing read it (item 8). | | |
| `scripts/training/configs/training/multiterm.yaml` — deleted with `MultitermTrainer` (item 3). | | |
| `scripts/training/configs/model/` — `latent_rnn.yaml` and `latent_lstm.yaml` deleted with the recurrent models (item 4), and `neuralode_fixed.yaml` deleted (item 7). | | |
| `scripts/training/configs/method/` — the `use_taylor_mode` line of `neighborhood.yaml` and `efficient_neighborhood.yaml` deleted (item 6). | | |
| `src/neighborwatch/` — the three packages folded into one with `git mv`: the modules of `dynamical_systems`, `dynamics_discovery` and `matplotlib_utils` (now `plotting/`) moved with only their import lines changed (unit 7 items 1 and 3); the method core (`neighborhood/`, `loss_functions.py`) changed in import lines only; `ruff` reordered five import blocks (first-party names moved); `metrics/__init__.py` is the one of `dynamical_systems`, `__init__.py` is empty, one `py.typed`; the docstring of `plotting/styles/__init__.py` names `neighborwatch.plotting.styles`. | | |
| `packages/` — deleted: the three `pyproject.toml` files, the three empty READMEs, the empty `__init__.py` of `dynamics_discovery/utils` and of `dynamics_discovery/metrics`, the second `py.typed`. | | |
| `pyproject.toml` — one project `neighborwatch` with the union of the four dependency lists, `hatchling`, the `cuda` extra kept, the workspace and source tables removed (item 5); the comment of `[tool.codespell]` names `neighborwatch/transforms/tranformed.py`. | | |
| `uv.lock` — regenerated; the only changes are the removed workspace members and the project renamed. | | |
| `tests/test_imports.py` — imports every module of `neighborwatch` (item 6). | | |
| `tests/test_metrics_statistical.py` — moved from `packages/dynamical_systems/tests/`; import path changed. | | |
| `scripts/` — import lines of the analysis and generation scripts, the `_target_` lines of the configs under `scripts/training/configs/` and `scripts/data_generation/configs/` (items 3 and 4), and `scripts/checks/check_dependencies.py`, which drops the `packages/` paths (item 6). | | |
| `docs/architecture.md` — unit 7: the module map of `src/neighborwatch/`, with the deleted modules gone. | | |
