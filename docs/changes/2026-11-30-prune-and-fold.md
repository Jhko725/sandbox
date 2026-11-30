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
| `docs/changes/2026-11-30-prune-and-fold.md` — this document, opened as a draft. | | |
| `docs/index.md` — the change document of `prune-and-fold` listed, and the one of `conventions` shown as `merged`. | | |
| `docs/roadmap.md` — `conventions` marked merged, and `prune-and-fold` marked current. | | |
| `docs/changes/2026-11-30-conventions.md` — status `merged`; the three `[unconfirmed]` markers of its round 2 replaced by Joon's confirmation of 2026-11-30. | | |
