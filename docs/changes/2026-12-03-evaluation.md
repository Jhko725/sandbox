---
type: change
status: in-progress
updated: 2026-12-03
sources:
  - "../plans/2026-12-03-evaluation.md"
---

# Change: `evaluation`

## Summary

The branch gives `neighborwatch` one evaluation of a trained run: ten metrics under one
contract, computed against the clean test set in the training coordinates, stored as
one netCDF file in the run directory and collected into one table over runs and seeds.
It also records what a run costs in time and memory. It implements units 0 to 9 of the
plan [`2026-12-03-evaluation.md`](../plans/2026-12-03-evaluation.md). The work is under
way, and this section is completed in unit 9.

## Design

The decisions of the branch are in section 10 of the plan. This section is written in
unit 9, with the decisions and the deviations of each unit.

**Unit 0, the evidence of finding F22.** The plan cites
`scripts/analysis_sinkhorn.py:46-47` and `scripts/analysis_lyapunov.py:39`. At
`4ac94f5` the two reads of the noisy test states are at `:52` and `:42`, and the row
cites those lines.

## Bugs fixed

None so far.

## Tests

The baseline at `3f4d15f`, which differs from `4ac94f5` by the plan and its line in the
index, run by the session of unit 0 on 2026-12-03 on the CPU: `uv run just test` gives
`159 passed`, `uv run just test-slow` gives `9 passed`, and `uv run just check` passes.
Nothing is red and no `xfail` is pinned. The counts of each unit are added as it lands.

## Open issues

The open issues of the change document of `runner` stand.

- **Two sentences still count the old steps of the branch.** Section 11 of the plan
  renumbers Joon's closing steps of this branch from 4 and 5 to 1 and 2, and says that
  every section it does not name is unchanged. `docs/roadmap.md`, *Open topics*, still
  reads "step 5 of branch 5", and row V1 of `docs/verification.md` still reads "step
  4". Both are left for Joon. [unconfirmed]

## Review notes

### Round 1: from `4ac94f5`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-03-evaluation.md` — this document, opened in unit 0. | | |
| `docs/plans/2026-12-03-evaluation.md` — the handoff, saved from the Project; its frontmatter status is `planned`. | | |
| `docs/index.md` — lists the plan and this document; the change document of `runner` is `merged`. | | |
| `docs/changes/2026-12-02-runner.md` — status `merged`. | | |
| `docs/roadmap.md` — unit 0: the text of section 11 of the plan. `runner` is merged, `evaluation` is current with its ten units and Joon's two closing steps, and stage 3 gains the benchmark of one training step. | | |
| `docs/findings.md` — unit 0: rows F20 (`valid_prediction_time` against the paper's definition), F21 (`power_spectrum1d` does not standardize) and F22 (the analysis scripts read noisy test states), each marked as unconfirmed. | | |
