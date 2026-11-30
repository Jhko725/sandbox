---
paths:
  - "notebooks/**"
---

# Notebooks

The notebooks are Joon's own records of his work. Claude does not restructure them: no
reordering, splitting, merging or deleting of cells, and no new cells. Claude never
clears or regenerates an output, because the outputs are the only rendering of several
of the paper's tables.

- No notebook is updated to follow a change in the package (assumption A1 of
  `docs/plans/2026-11-30-conventions.md`). The tag `iclr2027-submission` keeps the state
  in which they ran. This stands until Joon lifts it; a notebook is then updated cell by
  cell, only as far as the change in the package needs.
- A notebook is moved only with `git mv`, so that its content stays byte for byte.
