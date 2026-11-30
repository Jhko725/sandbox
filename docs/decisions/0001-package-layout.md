---
type: decision
status: accepted
updated: 2026-11-30
id: ADR-0001
sources:
  - "../plans/2026-11-30-conventions.md"
---

# ADR-0001: One package, `neighborwatch`

## Context

### Motivation

- The repository was a `uv` workspace named `sandbox`, with the packages `dynamical_systems`, `dynamics_discovery` and `matplotlib_utils` under `packages/`. It was meant to become a monorepo across Joon's projects. Joon gave that plan up on 2026-11-30: new development happens in other repositories, and this one serves the paper *Watch Your Neighbors* only.
- The conventions ported from UniversalForceReconstruction assume one package under `src/` and one `tests/` directory at the root. With three packages, the dependency check needed a list of workspace members, the references check could not read the docstrings, and the one numerical test sat outside the directory that pytest collects (plan, units 2 and 7).
- The contracts for neighbor selection, loss terms and evaluation are designed next, and they redesign `neighborhood/` and the losses. A layout that is settled before that round keeps the two changes apart.

### Forces

- The fold must change no number: three loss histories of 20 steps were recorded before the deletions and compared after the fold.
- Joon reviews the fold as a move, file by file, so a moved module may change only in its import lines.
- The notebooks are Joon's records and are not edited, so they keep the old package names.

## Decision

The repository holds one package, `neighborwatch`, under `src/neighborwatch/`, with one `pyproject.toml`, one `uv.lock`, and the tests in `tests/` at the root. The repository and the project carry the same name.

Every subpackage keeps the name it had in its workspace package:

- `continuous/`, `analysis/`, `transforms/`, `metrics/` and `linalg.py` come from `dynamical_systems`.
- `data/`, `models/`, `neighborhood/`, `training/`, `utils/`, `loss_functions.py`, `io.py`, `misc.py`, `custom_types.py` and `preprocessing.py` come from `dynamics_discovery`, and its `metrics/error.py` joins `metrics/`.
- `plotting/` is `matplotlib_utils`.

A shared package across projects is created when a second project needs one.

## Consequences

- The recipes and the checks of UniversalForceReconstruction apply without a workspace exception: `check_dependencies.py` reads one `pyproject.toml`, and `check_references.py` reads the docstrings under `src/neighborwatch`.
- The notebooks no longer import. The tag `iclr2027-submission` keeps the state in which they ran, and a notebook is updated when its evaluation is rebuilt or when Joon asks.
- `metrics/` holds modules from two former packages, and `custom_types.py` exists at the package root and in `plotting/`. Both are named in `docs/architecture.md` as known issues, for the contracts round to settle.
- The Python floor is 3.13, the floor of the former root project; `dynamics_discovery` had declared 3.12 while using `copy.replace`.

## Alternatives rejected

- **Keep the workspace of three packages.** It serves a monorepo that no longer exists, and every check would carry a workspace exception.
- **Redesign the subpackages during the fold.** The review could then not read the fold as a move, and the contracts round would redesign `neighborhood/` and the losses a second time.
- **Keep the name `sandbox`.** The name says nothing about the paper, and the repository now holds one project.

## History

- 2026-11-30, `prune-and-fold`: accepted. Joon decided the single package and the name, and confirmed the kept subpackage names in his review of `conventions`.
