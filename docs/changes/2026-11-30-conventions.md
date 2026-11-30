---
type: change
status: merged
updated: 2026-11-30
sources:
  - "../plans/2026-11-30-conventions.md"
---

# Change: `conventions`

## Summary

The branch gives the repository behind *Watch Your Neighbors* the working conventions
of UniversalForceReconstruction. It makes `uv sync` give a CPU environment, removes the
empty `lyapunov` package, and adds the task runner, the `prek` hooks, the check
scripts, the test configuration and CI. It then adds the Claude configuration
(`CLAUDE.md`, the rules, the `implementer` agent and the hooks) and the `docs/` tree
that the checks expect. No change alters what a loss, a loader or a trainer computes.
The branch implements units 0 to 4 of the plan
[`2026-11-30-conventions.md`](../plans/2026-11-30-conventions.md).

## Design

**The conventions are ported in full, and `docs-conventions` is dropped.** The formats
of the branch `docs-conventions` at `5b78193` are older versions of the same
conventions, and one set now serves Joon's repositories. The alternative, merging
`docs-conventions` and adapting it, would have kept two sets of formats alive.
Reverting the branch is one `git revert` per commit; the deleted `lyapunov` package was
empty.

**Sources.** The copied Python files and the `justfile` open with the line
`# From UniversalForceReconstruction <path> at b80a341.` (rule R5). The Markdown
documents carry no such line. `CLAUDE.md`, `.claude/rules/`,
`.claude/agents/implementer.md`, `docs/document-conventions.md`,
`docs/coding-standards.md`, `docs/index.md`, `docs/glossary.md`,
`docs/verification.md` and `docs/references.md` are modeled on the files of the same
path in UniversalForceReconstruction at `b80a341`. `docs/architecture.md`,
`docs/roadmap.md`, rows F1 to F4 of `docs/findings.md` and the *Figures* table of
`docs/papers/watch-your-neighbors.md` carry content of the branch `docs-conventions` at
`5b78193`. The paper record replaces `paper-map.md`, and `verification.md` replaces
`metrics.md`, because Joon chose the reference's forms on 2026-11-30. ADR-0001 and
ADR-0002 of `5b78193` are not carried over: the first concerned test tiers and goldens,
which Joon decided against, and the second is now stated by
`docs/document-conventions.md`.

**The assumptions of the plan, with their standing.**

- A1. The notebooks are not updated to the new package name; the tag keeps the state in which they ran.
- A2. The rules are renumbered R1 to R9 for this repository, because the reference's R1, R5 and R9 concern units and dimensions.
- A3. Four adaptations of the document conventions: no type `format`; the dataset headings `1. Origin`, `2. System and noise`, `3. Files`, `4. Preprocessing`, `5. Known problems`; no *Dimension* column in the glossary; no **Units** line in a design document.
- A4. The package layout after the fold keeps every subpackage name.
- A5. `save_model`, `save_model_eqx` and `load_model_eqx` of `io.py` are deleted with the agreed list in `prune-and-fold`.
- A6. The clean scope starts as `tests`, `scripts/checks` and `scripts/docs`.
- A7. The session that changes a dependency regenerates and commits `uv.lock`. The plan states it as a procedure and marks it neither way.
- A8. Delete by default, with no `legacy/` directory. Decided by Joon.
- A9. The change document and the diff enforce the method-core boundary; no hook blocks an edit of the method core. Decided by Joon.
- A10. `docs-conventions` is dropped unmerged once its content is carried over. Decided by Joon; he deletes the branch.

**The assumptions of the orchestrator.** Joon left these three questions to the
orchestrating session on 2026-11-30.

- S1. The source line of rule R5 has the form `# From UniversalForceReconstruction <path> at b80a341.`, so that it fits in 88 characters.
- S2. `omegaconf` and `lineax`, which the code imports directly, are declared as dependencies; no installed version changed.
- S3. Unit 2 landed with `check-docs` and `check-references` failing, because the committed plan is a document and the plan assumed that none existed; unit 3 makes them pass.

**Edits of the method core (rule R1).** Joon agreed each of these on 2026-11-30, and
none changes behavior. Line numbers refer to `3b12b0d` unless stated.

- `dynamics_discovery/neighborhood/neighborhood.py`: lines 21 to 27 deleted, four names imported twice; line 28 imports `IntScalarLike` in their place; lines 455 and 456 deleted, the unused `segment_length` (unit 2). The trailing spaces inside two message strings removed, at lines 122 and 260, which are 115 and 253 after unit 2 (`cd09405`).
- `dynamics_discovery/loss_functions.py`: lines 223 and 224, and 272 and 273, deleted, the unused `batch_size` (unit 2).
- `dynamics_discovery/neighborhood/radius_selection.py`: the trailing spaces inside the message string at lines 81 and 82 removed (`cd09405`).

The whitespace edits of `cd09405` widen the edits that the plan agreed, by the lines of
`neighborhood.py` and `radius_selection.py` above.

**Repairs of the existing code (`cd09405`).** The commit is not in the plan. The new
hooks failed on the existing code, and Joon decided on 2026-11-30 to repair it, since
no repair changes the implementation logic. The repairs are trailing whitespace inside
message strings in `continuous/ode_base.py`, `data/utils.py`, `neighborhood.py`,
`radius_selection.py` and `utils/tree.py`; a final newline in 26 YAML configurations
and in `dash_gridded.mplstyle`; the spelling in `linalg.py:40` (the accent of a French
title restored), `metrics/statistical.py:68`, `io.py:106` (a word inside a URL, which
carries a `codespell:ignore` marker), `nn/rnn.py:86`, `models/abstract.py` and
`data/dataset.py:72`; and `from copy import replace` in place of
`from dataclasses import replace` at `data/dataset.py:2`. The module
`transforms/tranformed` is not renamed, because the notebooks import it; `codespell`
ignores the word. Unit 2 also deleted both `t_norm` and `t_long_norm` at
`scripts/analysis_sinkhorn.py:32-33`, since the first was read only by the second.

**Adaptations of the copied checks.** The plan's unit 2, item 4, lists the places where
the copies differ from their sources. The copies differ at these places as well:

- `check_containers.py` lost `in_scope` with the `NamedTuple` rule, which alone used it.
- `check_dependencies.py` gained `MEMBERS` and `MEMBER_MODULES`: the import names of the workspace members under `packages/` are exempt until unit 7 folds them.
- The rule numbers that the copies cite follow this repository's numbering (R7 of the reference is R6 here) in `justfile`, `check_containers.py`, `check_docstrings.py` and `tests/conftest.py`.
- `codespell` takes `ignore-words-list = "tranformed"`.
- `.claude/hooks/block_history_rewrite.py` names the finding of UniversalForceReconstruction that its docstring cites, since this repository's finding 10 is another one.

**Departures from the plan.** Three items of the plan were not carried out as written.

- Unit 0: the tag `iclr2027-submission` is not on the remote. The session's git proxy refused the push of a tag with HTTP 403, while it accepted the branch (*Open issues*).
- Unit 3, item 13: `tests/test_docs.py` is not created. The reference's file at `b80a341` holds only the glossary-dimension test, which the plan excludes, so the copy would be empty. The headings test that the plan's evidence expects is rule 8 of `scripts/checks/check_docs.py` there and here. In its place, a required heading was removed from a scratch copy of `docs/document-conventions.md`, and `check_docs.py` failed on it.
- Unit 3, item 9: `docs/findings.md` carries F10. The plan's table routes F10 to the paper record only, while its section 8 speaks of the evidence of F5 to F10 in the ledger; the ledger follows section 8, and the paper record carries F10 as well.

**Round 2: venues are not citation keys.** `check_references.py` read a conference
followed by a year, such as ICLR 2027, as a citation key, so the documents of round 1
wrote "the ICLR submission". Joon chose on 2026-11-30 to narrow the check rather than
keep that wording, because this repository's documents name submissions by venue
often. A key whose surname is in `VENUES` (`ICLR`, `ICML`, `NeurIPS`) is now skipped,
and the three documents name the submission plainly again. The alternative, a
`references:ignore` marker on each such line, would have put a marker in rendered
prose. The copy now differs from UniversalForceReconstruction at this rule, and the
same change is owed there so that the two repositories keep one check. Reverting it is
one `git revert`.

**Round 2: the docstring citations move to the bibliography.** Joon asked for this in
his review of `docs/references.bib`. Two docstrings outside the method core carried
their own reference lists: the Gram-Schmidt function of `dynamical_systems/linalg.py`
and `sinkhorn_divergence` of `dynamical_systems/metrics/measure_distances.py`. Each now
cites by key, and `docs/references.bib` gains four entries. Three choices were made
without Joon, who confirmed each after the merge:

- The entries for Schiff et al. 2024 and Björck 1994 were checked against the publishers' records. The entries for Laplace 1816 and Schmidt 1908 follow the docstring's own list with its transcription errors corrected ("Thiorie", "Courtier", "Pulermo"), and were not checked against the originals. Confirmed by Joon on 2026-11-30.
- The docstring said that classical Gram-Schmidt "came later [2]", where [2] was Laplace again. The sentence now cites Schmidt 1908, the list's third entry, which nothing else cited. Confirmed by Joon on 2026-11-30.
- The links to source code that the docstrings give (TensorFlow Probability, swirl-dynamics, DynaMix, ChaosRNN, dysts, optax, ConFIG) stay as links, since they name code and not a work with an author and a year. The citations in `models/latent_rnn.py` and `training/multiterm.py` are left alone, because unit 6 deletes both files. Confirmed by Joon on 2026-11-30.

`check_references.py` does not read `packages/`, so nothing checks these keys until
unit 7 moves the modules under `src/neighborwatch`.

## Bugs fixed

None. The repairs of `cd09405` and of unit 2, item 9, change no behavior.

## Tests

The root suite is `tests/test_imports.py`, which imports every module of the three
packages on CPU. On the final commit, with `JAX_PLATFORMS=cpu`, `uv run just test default` ended in
`1 passed`, and `uv run just check` exited 0 with all 15 hooks passing, `ty` clean on
the clean scope, and no `ty: ignore` there. No test marked `slow` exists. The test
`packages/dynamical_systems/tests/test_metrics_statistical.py` is outside `testpaths`
until unit 7 moves it, and it was not run on this branch.

Each check script was run on one planted violation and failed on it: a `-ise` spelling,
text after a docstring header, an inline math span that Markdown changes, an undeclared
import, a frozen dataclass that holds a `jax.Array` (in a scratch copy with a `src/`
clean path), a review row outside a round, a document type outside the vocabulary, and
a broken relative link. `.claude/hooks/block_history_rewrite.py`, given
`git commit --amend` on the pushed `02e1bb9`, exited 2 and refused it.

The commit `02e1bb9` of unit 2 fails `check-docs` and `check-references` (S3); every
commit after it passes.

## Open issues

- The tag `iclr2027-submission` exists at `3b12b0d` in the orchestrator's clone but not on the remote yet; Joon pushes it.
- `packages/dynamics_discovery/pyproject.toml` declares `requires-python = ">=3.12"`, but `data/dataset.py` and `neighborhood/neighborhood.py` use `copy.replace`, which is Python 3.13. The single `pyproject.toml` of unit 7 settles the floor.
- Rows F1 to F4 of `docs/findings.md` name documents of the branch `docs-conventions` (`experiments/lorenz96-dimension.md`, `metrics.md`, `paper-map.md`) that do not exist here. They are carried with their wording, as the plan asks.
- The hook of `.claude/settings.json` was run by hand on a tool-call payload. Whether the harness fires it is confirmed by the next session that starts in this repository.

## Review notes

### Round 1: from `3b12b0d`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/plans/2026-11-30-conventions.md` — unit 0: the handoff, committed verbatim under a frontmatter block. | Confirmed | None |
| `packages/lyapunov/` — unit 1: the empty package deleted. | Confirmed | None |
| `pyproject.toml` — unit 1: `jax` without CUDA, the `cuda` extra, `lyapunov` removed; unit 2: `omegaconf` declared, the clean scope under `[tool.neighborwatch]`, the ruff, pytest, `ty` and `codespell` sections, and the `dev` group. | Confirmed | None |
| `packages/dynamical_systems/pyproject.toml` — unit 1: `jax` without CUDA. | Confirmed | None |
| `packages/dynamics_discovery/pyproject.toml` — unit 1: `jax` without CUDA and the `[project.scripts]` table deleted; unit 2: `lineax` and `omegaconf` declared. | Confirmed | Ran uv sync --all-extras |
| `packages/dynamics_discovery/src/dynamics_discovery/__init__.py` — unit 1: the placeholder `main` deleted. | Confirmed | None |
| `packages/matplotlib_utils/src/matplotlib_utils/__init__.py` — unit 1: the placeholder `hello` deleted. | Confirmed | None |
| `notebooks/prototyping/` — unit 1: `prototype.ipynb` and `neuralode_lyapunov.ipynb` moved from the root, with no changed line. | Confirmed | None |
| `uv.lock` — units 1 and 2: regenerated. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/continuous/ode_base.py` — `cd09405`: trailing whitespace inside message strings removed. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/linalg.py` — `cd09405`: the accent of a French title restored. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/metrics/statistical.py` — `cd09405`: a spelling corrected. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/metrics/__init__.py` — unit 2: the alias that the notebooks import carries `noqa: F401` with its reason. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/data/dataset.py` — `cd09405`: `copy.replace` in place of `dataclasses.replace`, and a spelling corrected. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/data/utils.py` — `cd09405`: trailing whitespace inside a message string removed. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/io.py` — `cd09405`: a spelling corrected, the URL marked for `codespell`; unit 2: a long line wrapped. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/models/abstract.py` — `cd09405`: a spelling corrected. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/nn/rnn.py` — `cd09405`: a spelling corrected. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/utils/tree.py` — `cd09405`: trailing whitespace inside a message string removed. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/neighborhood/neighborhood.py` — method core. `cd09405`: trailing whitespace inside two message strings removed; unit 2: the duplicate imports and the unused `segment_length` deleted. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/neighborhood/radius_selection.py` — method core. `cd09405`: trailing whitespace inside a message string removed. | Confirmed | None |
| `packages/dynamics_discovery/src/dynamics_discovery/loss_functions.py` — method core. Unit 2: the two unused `batch_size` assignments deleted. | Confirmed | None |
| `packages/matplotlib_utils/src/matplotlib_utils/styles/dash_gridded.mplstyle` — `cd09405`: a final newline. | Confirmed | None |
| `scripts/configs_analysis/` — `cd09405`: final newlines and trailing whitespace. | Confirmed | None |
| `scripts/data_generation/configs/` — `cd09405`: final newlines and trailing whitespace. | Confirmed | None |
| `scripts/training/configs/` — `cd09405`: final newlines and trailing whitespace. | Confirmed | None |
| `scripts/analysis_sinkhorn.py` — unit 2: the unused `t_long_norm` and the `t_norm` that only it read deleted. | Confirmed | None |
| `scripts/training/train_baselines.py` — unit 2: a long comment wrapped. | Confirmed | None |
| `justfile` — unit 2: the recipes, copied from UniversalForceReconstruction. | Confirmed | None |
| `prek.toml` — unit 2: the hooks, copied without the archive hook. | Confirmed | None |
| `.github/workflows/ci.yml` — unit 2: CI runs `just check` and `just test ci` on CPU. | Confirmed | None |
| `.gitignore` — unit 2: `.hypothesis/` and `.ruff_cache/` ignored; unit 4: the line break that unit 2 lost after `figures/` restored. | Confirmed | None |
| `scripts/checks/` — unit 2: nine check scripts and the Markdown parser, copied and adapted. | Confirmed | None |
| `scripts/docs/generate_references.py` — unit 2: the generator of `docs/references.md`, copied. | Confirmed | None |
| `tests/` — unit 2: `conftest.py`, `helpers.py` with an empty `TOL` table, and `test_imports.py`. | Confirmed | None |
| `CLAUDE.md` — unit 3: the session protocol, rule R1 and the repository facts. | Confirmed | None |
| `README.md` — unit 3: what the repository is and how to start. | Confirmed | None |
| `.claude/settings.json` — unit 3: registers the history-rewrite hook for `Bash`. | Confirmed | None |
| `.claude/hooks/` — unit 3: `block_history_rewrite.py` and `block_push.py`, copied. | Confirmed | None |
| `.claude/rules/` — unit 3: `working-rules.md` and `python.md` copied; `notebooks.md` written for this repository. | Confirmed | None |
| `.claude/agents/implementer.md` — unit 3: the agent, with no archive in its boundary and the method core guarded by the brief. | Confirmed | None |
| `docs/document-conventions.md` — unit 3: the conventions of UniversalForceReconstruction with the adaptations of A3. | Confirmed | None |
| `docs/coding-standards.md` — unit 3: the tiers, the scope, rules R1 to R9 and the checks. | Confirmed | None |
| `docs/index.md` — unit 3: every document with its status; unit 4: the change document is `landed`. | Confirmed | None |
| `docs/architecture.md` — unit 3: the module map with the method core marked. | Confirmed | None |
| `docs/roadmap.md` — unit 3: the two branches with their units, the later work, and the Done ledger; unit 4: units 1 to 3 appended to it. | Confirmed | None |
| `docs/findings.md` — unit 3: rows F1 to F10. | Confirmed | None |
| `docs/papers/watch-your-neighbors.md` — unit 3: the paper record, with the figures and the open differences. | Confirmed | None |
| `docs/glossary.md` — unit 3: the ten terms of the Neighborhood method. | Confirmed | None |
| `docs/verification.md` — unit 3: the table, with no claim yet. | Confirmed | None |
| `docs/references.bib` — unit 3: the one work that the documents cite. | Confirmed. Let's also move existing citations in docstrings here. | Deferred to Claude. |
| `docs/references.md` — unit 3: generated from `references.bib`. | Confirmed | None |
| `docs/changes/2026-11-30-conventions.md` — unit 3: this document, as a draft; unit 4: completed, status `landed`. | Confirmed | None |

### Round 2: from `858d704`

| Change | Thoughts | Modifications |
|---|---|---|
| `scripts/checks/check_references.py` — a key whose surname is a venue in `VENUES` (`ICLR`, `ICML`, `NeurIPS`) is skipped. | Confirmed | None |
| `docs/document-conventions.md` — § References says that a conference with a year is not a key. | Confirmed | None |
| `docs/coding-standards.md` — the row of `check-references` names the venue exception. | Confirmed | None |
| `docs/roadmap.md` — "the ICLR 2027 submission" written plainly. | Confirmed | None |
| `docs/papers/watch-your-neighbors.md` — "the ICLR 2027 submission" and "reviewer maHS, ICLR 2027" written plainly. | Confirmed | None |
| `docs/changes/2026-11-30-conventions.md` — *Design* gains the round 2 decision, and *Open issues* loses the item it settles. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/linalg.py` — the Gram-Schmidt docstring cites Björck 1994, Laplace 1816 and Schmidt 1908 by key, and its own reference list is removed. | Confirmed | None |
| `packages/dynamical_systems/src/dynamical_systems/metrics/measure_distances.py` — the docstring of `sinkhorn_divergence` cites Schiff et al. 2024 by key. | Confirmed | None |
| `docs/references.bib` — four entries added: Schiff et al. 2024, Björck 1994, Laplace 1816, Schmidt 1908. | Confirmed | None |
| `docs/references.md` — regenerated. | Confirmed | None |
