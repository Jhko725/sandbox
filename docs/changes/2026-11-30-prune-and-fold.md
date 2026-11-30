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

- The change document of `conventions` keeps the status `landed` on `master`. Its round 2 has no *Thoughts* yet and its *Design* carries three `[unconfirmed]` markers, and a `merged` document may carry none.

## Review notes

### Round 1: from `db25786`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-11-30-prune-and-fold.md` — this document, opened as a draft. | | |
| `docs/index.md` — the change document of `prune-and-fold` listed. | | |
| `docs/roadmap.md` — `conventions` marked merged, and `prune-and-fold` marked current. | | |
