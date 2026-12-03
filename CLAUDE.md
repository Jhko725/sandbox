# Working conventions for Claude in this repository

This repository holds the code behind the paper *Watch Your Neighbors*, which trains
Neural ODEs on chaotic time series with a loss on the deformation of phase-space
neighborhoods. Joon's working rules are in `.claude/rules/`: `working-rules.md` for
every session, and `python.md` and `notebooks.md` when a file of that kind is read. The
conventions they rest on are in the `code-conventions` skill. Where a skill and this
repository's files disagree, this repository's files take precedence: the skill serves
several repositories and can describe a format that this one has replaced. This file
carries the session protocol and the facts Claude cannot infer from the code. Where
each convention is enforced here is [`docs/coding-standards.md`](docs/coding-standards.md)
for code and [`docs/document-conventions.md`](docs/document-conventions.md) for
documents; both name the checks that stand in for prose.

## Start of a session

In a fresh clone, run `uv run just setup` first: it syncs the environment and installs
the git hooks, without which a commit runs no check.

This reading list is for a session that plans, reviews or orchestrates. A subagent that
implements one commit from a brief reads what its brief names, and nothing else here.

1. Read `docs/index.md`, then `docs/architecture.md`, then the current branch of
   `docs/roadmap.md`.
2. Find the branch's change document `docs/changes/<YYYY-MM-DD>-<branch>.md`. Its
   *Review notes* table is the current state of the review: rows with *Thoughts* or
   *Modifications* filled in are instructions for this session, and those two columns
   are never edited except when asked.
3. Read `docs/findings.md` for anything that constrains the task, and the glossary
   before naming a quantity.

## During and at the end of a session

- The change document follows `docs/document-conventions.md` § Change documents and is
  updated in the same commit as the code: every file the commit touches gets a row in
  the open round of *Review notes*, with its *Change* cell filled, in that commit. The
  open round is the last one. A round is closed once Joon has filled a *Thoughts* cell
  of it: its rows are never edited again, and the next change opens a new round under
  ``### Round <n>: from `<commit>` ``, naming his latest review commit. Claude fills
  *Modifications* only when asked. A test's outcome is stated only after that test has
  run on the code the document describes.
- `docs/roadmap.md` is the single current plan: finished items are appended to its
  *Done* ledger, never inserted or deleted, in the same commit as the work.
- `docs/architecture.md` follows every module move, rename, addition or removal;
  `docs/index.md` lists every document under `docs/` with its status.
- A decision that Claude takes without Joon is marked `[unconfirmed]` where it is
  stated; `just pending` lists every marker.
- `just check` is clean, and the test files of the touched modules pass at the `dev`
  profile; the full tier runs once at the end (`docs/coding-standards.md` § Tiers).

## One rule of the code

**The method core is Joon's (R1).** Claude writes infrastructure: packaging and
tooling, tests, data generation and loading, evaluation and analysis scripts, figures
from recorded results, and documents. Joon writes `neighborhood/` and
`losses/` of `src/neighborwatch`, and `continuous/variational.py`, and every claim of
the paper. Claude
reviews the method core, and refactors it only after Joon has a working prototype, in a
branch that Joon reviews file by file. A commit by Claude that touches the method core
says so in the change document's *Design*. No hook guards these files: the change
document and the diff show every edit of them. Conclusions in `docs/findings.md` and in
experiment reports are Joon's, or are marked `[unconfirmed]`.

The other rules (R2 to R12) and the checks that enforce them are in
`docs/coding-standards.md`.

## Repository facts

- Python 3.13. One package, `neighborwatch`, under `src/`
  (`docs/decisions/0001-package-layout.md`). `uv sync` gives a CPU environment with the `dev` group, which is uv's
  default; `uv sync --extra cuda` adds CUDA. Set `JAX_PLATFORMS=cpu` in a cloud
  session, which has 2 cores and 7 GB of memory.
- The stack is JAX, equinox, diffrax, optax, orbax-checkpoint, Hydra with the submitit
  launcher, wandb, ott-jax, xarray with h5netcdf, and SciPy. The training and data
  scripts enable `jax_enable_x64` at the top.
- Experiments are Hydra scripts under `scripts/`: `data_generation/generate_ode_data.py`
  (configurations in `system/`), `train.py` (the tree `configs/` at the repository root, with the groups `data/`,
  `model/`, `method/`, `training/` and `launcher/`), `evaluate.py` with
  `configs/evaluate.yaml`, and `collect.py`. Trained runs land under `results/`, which git ignores.
- The tag `iclr2027-submission` at `3b12b0d` keeps the state behind the withdrawn ICLR
  submission, in which the notebooks ran.
- Every command is a recipe in the `justfile` (`uv run just --list`), and CI runs the
  same recipes.
- `just check` runs `prek run --all-files`, which sees only tracked files: `git add` a
  new file before running it, or the check passes without having read the file.
- The session that changes a dependency regenerates `uv.lock` with `uv lock` and
  commits it with the change.
- A pushed commit is never amended or rebased, and a branch is never force-pushed: a
  change to a pushed commit is a new commit on top, because Joon may already have
  merged it. A hook in `.claude/settings.json` blocks every `git rebase` and
  force-push, and a `git commit --amend` unless, where the amend would run,
  `git branch -r --contains HEAD` prints nothing and no branch that
  `git ls-remote --heads` lists for a remote is HEAD or has HEAD as an ancestor; it
  blocks the amend when it cannot tell.
- A commit by Claude is authored as `Claude <noreply@anthropic.com>` and ends with a
  `Co-Authored-By` trailer of the model that wrote it. In a local clone the git
  identity is Joon's, so the commit passes `--author`, and `just check` runs with
  `GIT_AUTHOR_NAME` and `GIT_AUTHOR_EMAIL` set the same way. `check-changes` tells a
  review commit of Joon's from a commit of Claude's by the author and the trailer.
- The notebooks are Joon's own records: `.claude/rules/notebooks.md` says what Claude
  may change in them.
