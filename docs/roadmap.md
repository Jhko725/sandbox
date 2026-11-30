---
type: roadmap
status: current
updated: 2026-11-30
sources:
  - "plans/2026-11-30-conventions.md"
  - "docs/roadmap.md of the branch docs-conventions at 5b78193"
---

# Roadmap

The current plan for `neighborwatch`, branch by branch. This file is kept correct now:
finished work is appended to the *Done* ledger at the bottom, one row per item in
chronological order, and the history is `git log -p docs/roadmap.md`. It is updated in
the same commit as the work that changes it. Decisions live in `docs/decisions/` and in
the change documents under `docs/changes/`.

The submission state is kept by the tag `iclr2027-submission` at `3b12b0d`, the commit
behind the ICLR 2027 submission that was withdrawn on 2026-11-13. The repository is free to
change behind it.

## Branch 1: `conventions` (merged on 2026-11-30)

The working conventions of UniversalForceReconstruction, ported to this repository. The
branch is planned in [`plans/2026-11-30-conventions.md`](plans/2026-11-30-conventions.md),
and its change document is
[`2026-11-30-conventions.md`](changes/2026-11-30-conventions.md).

| Unit | Item |
|---|---|
| 0 | Create the branch and the tag, and commit the plan |
| 1 | Remove the empty package, make CUDA optional, and move two notebooks |
| 2 | Add the task runner, the hooks, the check scripts, the test configuration and CI |
| 3 | Add `CLAUDE.md`, the `implementer` agent, the Claude hooks and rules, and the `docs/` tree |
| 4 | Write the documents of the branch, then stop for Joon's review |

## Branch 2: `prune-and-fold` (current)

Created from `master` after Joon has merged `conventions`, and planned in the same
document. It deletes the code that the paper no longer needs and folds the three
packages into one package, `neighborwatch`, without changing what the remaining code
computes.

| Unit | Item |
|---|---|
| 5 | Record the loss histories of three short training runs before any deletion |
| 6 | Delete the agreed code |
| 7 | Fold the three packages into `neighborwatch` |
| 8 | Write the documents of the branch, then stop for Joon's review |

## Later work

The order below is the plan's. Until the contracts are designed, `efficient_neighborhood`
is the default method, because it uses as many points per step as Vanilla and DySLIM.

1. The contracts for neighbor selection and caching, for loss terms, and for evaluation: a design round, then a second handoff. [unconfirmed]
2. Ablations of the loss and of how a neighborhood is evolved (the second-order variational equations against the exact neighbor solve), with strong Vanilla baselines. [unconfirmed]
3. The validity map over dimension and dataset size. [unconfirmed]
4. The comparison with JacobianODE. [unconfirmed]
5. Applications of the Jacobian. [unconfirmed]
6. The venue decision between ICML and *Chaos*. [unconfirmed]

## Done

| When | Branch | What | Record |
|---|---|---|---|
| 2026-11-30 | `conventions` | Unit 1: the empty `lyapunov` package removed, CUDA made an optional extra, two notebooks moved to `notebooks/prototyping/` | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `conventions` | Unit 2: the task runner, the hooks, the check scripts, the test configuration and CI, with the style repairs of the existing code that the hooks required | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `conventions` | Unit 3: `CLAUDE.md`, the `implementer` agent, the Claude hooks and rules, and the `docs/` tree | [`changes/2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) |
| 2026-11-30 | `prune-and-fold` | Unit 5: the loss histories of 20 training steps recorded for Vanilla, DySLIM and the efficient Neighborhood method, before any deletion | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
| 2026-11-30 | `prune-and-fold` | Unit 6: the tangent-evolution and pushforward losses, the multiterm trainer, the recurrent models, `ODEModel`, the `jet` path and three functions of `io.py` deleted | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
| 2026-11-30 | `prune-and-fold` | Unit 7: the three packages folded into `neighborwatch` under `src/`, with one `pyproject.toml` and the tests at the root | [`changes/2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) |
