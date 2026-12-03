---
type: reference
status: current
updated: 2026-12-03
sources:
  - "UniversalForceReconstruction docs/coding-standards.md at b80a341"
  - "plans/2026-11-30-conventions.md, sections 2 and 5"
---

# Coding standards

This document says where this repository enforces the conventions for code, tests and
docstrings, and which checks stand in for prose. The conventions themselves, with the
reasoning behind them, are in the `code-conventions` skill, and the pervasive ones are in
`.claude/rules/working-rules.md` and `.claude/rules/python.md`, copied from Joon's
global `CLAUDE.md`, which a cloud session does not load. The conventions for the
documents under `docs/` are in [`document-conventions.md`](document-conventions.md).
Read this document when a task touches tiers, scopes, rules or checks.

## Tiers

The commands are the recipes of the `justfile` (`uv run just --list`), and CI runs the
same recipes. `just test [profile] [paths]` runs pytest at `-n auto`, the machine's core
count; the Hypothesis profiles are `dev` (10 examples), `default` (50) and `ci` (100,
derandomized).

| Purpose | Recipe |
|---|---|
| Fast, while editing | `just test dev <test files of the touched modules>` (`slow` tests excluded) |
| Full, once at the end | `just test default`, then `just test ci` before a merge |
| Slow tier | `just test-slow [profile]`: the tests marked `slow` |
| Every hook | `just check`: the `prek` hooks on every tracked file. The last hook, `types`, runs `just types`: `ty` on the clean scope, then a grep for `ty: ignore` there |
| What awaits Joon | `just pending`: every unconfirmed marker under `docs/` with its file and line ([`document-conventions.md`](document-conventions.md) § Unconfirmed decisions) |

`prek run --all-files` sees only the files that git tracks, so a new file is staged
before `just check` runs.

## Scopes

The strict checks apply to listed clean paths (rule R6). The list is held once, as
`clean` under `[tool.neighborwatch]` of `pyproject.toml`. It started as `tests`,
`scripts/checks` and `scripts/docs` (assumption A6 of the plan
[`plans/2026-11-30-conventions.md`](plans/2026-11-30-conventions.md)). The branch
`contracts` added the modules that it wrote or rewrote: `src/neighborwatch/continuous`,
`models`, `data`, `neighborhood` and `losses` (assumption A3 of the plan
[`plans/2026-12-01-contracts.md`](plans/2026-12-01-contracts.md)). Its second round
added `src/neighborwatch/transforms`, which it rewrote. The branch `runner` added
`src/neighborwatch/training` and `src/neighborwatch/experiment` (assumption C10 of the
plan [`plans/2026-12-02-runner.md`](plans/2026-12-02-runner.md)). The branch
`evaluation` added `src/neighborwatch/evaluation`, which it wrote, and
`src/neighborwatch/metrics`, whose functions it documented and annotated (assumption C6
of the plan [`plans/2026-12-03-evaluation.md`](plans/2026-12-03-evaluation.md)). An entry is a
directory or one file. The check scripts, `just check`'s `ty` call and the jaxtyping
import hook of `tests/conftest.py` read the list with `tomllib`; ruff's per-file ignores
in `pyproject.toml` carry a copy, because ruff cannot read it. A module joins the list
in the branch that rewrites it and never leaves. There is no `legacy/` directory: code
outside the list is deleted or rewritten by a later branch.

## Rules

Rules R1 to R9 come from section 5 of the plan
[`plans/2026-11-30-conventions.md`](plans/2026-11-30-conventions.md), which renumbers
the rules of UniversalForceReconstruction for this repository. Rules R10 to R12 and the
wording of R1 come from section 5 of the plan
[`plans/2026-12-01-contracts.md`](plans/2026-12-01-contracts.md). The second round of
that branch named `continuous/variational.py` in R1 and added the last sentence of R2
([`plans/2026-12-01-contracts-round-2.md`](plans/2026-12-01-contracts-round-2.md),
section 5).

- **R1. The method core is Joon's.** Claude writes infrastructure: packaging and
  tooling, tests, data generation and loading, evaluation and analysis scripts, figures
  from recorded results, and documents. Joon writes `neighborhood/` and `losses/` of
  `src/neighborwatch`, and `continuous/variational.py`, and every claim of the paper. Claude reviews the method core,
  and refactors it only after Joon has a working prototype, in a branch that Joon
  reviews file by file. A commit by Claude that touches the method core says so in the
  change document's *Design*. Conclusions in `docs/findings.md` and in experiment
  reports are Joon's, or carry the unconfirmed marker of
  [`document-conventions.md`](document-conventions.md) § Unconfirmed decisions.
- **R2. Containers.** A value that a JAX transform sees is an `eqx.Module`. A value
  that stays out of tracing is a frozen `@dataclass` holding NumPy or Python values,
  never a `jax.Array`. A static field never holds an array. A frozen dataclass may hold
  an `eqx.Module` whose leaves are NumPy arrays.
- **R3. Nothing JAX-related runs at import or at construction.**
- **R4. float64 throughout.** The functions that take stored data in, `DatasetView` and
  the neighbor selection, raise when `jax_enable_x64` is off; notebooks and scripts
  enable it at the top.
- **R5. Copied files name their source.** A file copied from a reference repository
  opens with one comment line giving the repository, the path, and the commit.
- **R6. The strict checks apply to listed clean paths.** The list is the `clean` list
  of § Scopes. A module joins the list in the branch that rewrites it and never leaves.
  There is no `legacy/` directory: code outside the list is deleted or rewritten by a
  later branch.
- **R7. American English** in code, identifiers, docstrings, and documents.
- **R8. A check reads; a test executes.** A check script reads text or syntax and never
  imports the package. A test executes the package.
- **R9. A test pins a property of our code that could be wrong.** It never pins the
  behavior of JAX, diffrax, or NumPy. A formula is not tested against a second copy of
  the same formula.
- **R10. One route to a derivative.** The Jacobian of a vector field is obtained by
  differentiating `vector_field`. A class does not carry a hand-written Jacobian; a
  hand-written one lives under `tests/` as an oracle.
- **R11. A cache names what it was computed from.** A cached array is stored with the
  key of its inputs and a hash of the array it was computed on. A reader that finds a
  different hash raises; it does not recompute silently.
- **R12. A random draw has a named key.** No function has a default PRNG key, and no
  key is built at import.

## Containers

Rule R2 follows the equinox ecosystem, in which every pytree of diffrax, optimistix and
lineax is an `eqx.Module` and a frozen dataclass appears only for data that must not be
a pytree node. A mutable `@dataclass` is only for configuration schemas and stateful
services. `scripts/checks/check_containers.py` checks the rule on the clean scope under
`src/neighborwatch`. A check
takes the names of the files to read from `prek` and applies its own skip list to them.

## Checks

The configuration lives in `prek.toml` and in the tool sections of `pyproject.toml`,
with a comment there on each non-obvious setting. This table says what each check is
for; the files have the current values. Every hook of `prek.toml` runs in `just check`
and in CI.

| Hook or check | Rule it enforces | Scope |
|---|---|---|
| `trailing-whitespace` | no trailing whitespace | every tracked file outside the excluded paths |
| `end-of-file-fixer` | every file ends in one newline | as above |
| `check-added-large-files` | no large file is added by accident | as above |
| `check-merge-conflict --assume-in-merge` | no conflict marker in any file, in or out of a merge | as above |
| `ruff-check` | lint: `E`, `F`, import order, no invalid escape (`W605`), the banned `dataclasses.replace` (`TID251`), docstrings present (`D100` to `D103`), at most 8 decision points in one function (`C901`) | Python outside the notebooks; the `D` and `C901` rules on the clean scope only |
| `ruff-format` | one formatting | as `ruff-check` |
| `codespell` | American English, irregulars and typos | outside the change documents, the plans, the notebooks and the data |
| `check-spelling` (`scripts/checks/check_spelling.py`) | American English, the productive `-ise` families | Python, Markdown, TOML and YAML outside the excluded paths |
| `check-md-math` (`scripts/checks/check_md_math.py`) | math that renders in both Markdown previews; the frontmatter parses | `docs/` |
| `check-references` (`scripts/checks/check_references.py`) | every citation key has an entry in `docs/references.bib`, where a venue with a year (`ICLR 2027`) is not a key; `docs/references.md` equals the generated page; every relative link resolves | `docs/` except `docs/changes/` and `docs/plans/`, the package, `tests/`, `scripts/`, `README.md`, `CLAUDE.md` |
| `check-docstrings` (`scripts/checks/check_docstrings.py`) | docstring headers on their own line; private functions documented; modules under 600 lines; no docstring opens with a numbered plan label such as `Item 4:` | the clean scope |
| `check-changes` (`scripts/checks/check_changes.py`) | each round of a change document's *Review notes* covers exactly the files changed in its range; the open round is the last one and starts from the latest review commit; a round is closed once a *Thoughts* cell of it is filled; in a commit by Claude, the rows of a closed round are as in `HEAD` | every commit |
| `check-containers` (`scripts/checks/check_containers.py`) | rule R2 | the clean scope under `src/neighborwatch` |
| `check-docs` (`scripts/checks/check_docs.py`) | the closed `type` and `status` vocabularies, the required headings and their templates in `document-conventions.md`, the index, the chronological Done ledger, every package directory in `docs/architecture.md`, superseded ADRs, no unconfirmed marker in a settled document | `docs/` |
| `check-dependencies` (`scripts/checks/check_dependencies.py`) | every imported package is declared in a `pyproject.toml`; the package imports nothing from `scripts/`, `notebooks/` or `tests/` | the packages, `tests/`, `scripts/` |
| `ty`, run by the hook `types` through `just types` | the types check, with no `ty: ignore` comment (a grep, because `ty` honors the comments) | the clean scope, at the locked `ty` at every commit; CI also runs the newest `ty` |
| `tests/test_imports.py` | every module of the three packages imports on CPU | the packages |

## Deliberate exceptions

- **No hook reads the notebooks, the data, the results or the figures.** `prek.toml`
  excludes them, because they stay byte for byte. The notebooks are Joon's records, and
  `.claude/rules/notebooks.md` says what may change in them.
- **`docs/changes/` and the bodies under `docs/plans/` are skipped by the spelling
  checks, the math check and `check-references`.** A change document holds Joon's words
  verbatim, and a committed plan is a frozen record of what was planned.
