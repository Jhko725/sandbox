---
type: verification
status: current
updated: 2026-12-03
---

# Verification

One row per numerical claim: the test that carries it, the oracle it is compared
against, the tolerance, the tier, and its state. A claim with no row is unverified. A
row is added when the claim is made, and it is marked green, with the commit, when the
test passes.

No numerical claim of the code has a row yet; row V1 holds the place of one run that
has not been made. The root suite holds
`tests/test_imports.py`, which pins no number, and one numerical test,
`tests/test_metrics_statistical.py:13`, which compares `gaussian_filter1d` with
SciPy's and predates these conventions. The
metrics that the paper reports get their rows with the evaluation contract of
[`roadmap.md`](roadmap.md).

| # | Claim | Test | Oracle | Tolerance | Tier | State |
|---|---|---|---|---|---|---|
| V1 | `scripts/train.py` trains on the regenerated stored data: 100 steps of each of the three methods run to the end, and one neighbor table is built on the GPU. The row records the outcome of each method and the time to build the table. | none: a run on Joon's machine after the first implementation of the branch `evaluation` and before its exit check, as step 4 of that branch in the roadmap (Joon's decision of 2026-12-03, which supersedes decision 10.16 of the plan of `runner` and decision 10.23 of round 2 of `contracts`) | none | none | none | open: not yet run |
