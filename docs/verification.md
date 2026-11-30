---
type: verification
status: current
updated: 2026-11-30
---

# Verification

One row per numerical claim: the test that carries it, the oracle it is compared
against, the tolerance, the tier, and its state. A claim with no row is unverified. A
row is added when the claim is made, and it is marked green, with the commit, when the
test passes.

No numerical claim of the code has a row yet. The root suite holds only
`tests/test_imports.py`, which pins no number. The one numerical test,
`packages/dynamical_systems/tests/test_metrics_statistical.py:11`, compares
`gaussian_filter1d` with SciPy's, but pytest does not collect it from the root. The
metrics that the paper reports get their rows with the evaluation contract of
[`roadmap.md`](roadmap.md).

| # | Claim | Test | Oracle | Tolerance | Tier | State |
|---|---|---|---|---|---|---|
