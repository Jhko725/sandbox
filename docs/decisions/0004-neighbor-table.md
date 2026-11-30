---
type: decision
status: accepted
updated: 2026-12-01
id: ADR-0004
sources:
  - "../plans/2026-12-01-contracts.md"
---

# ADR-0004: Neighbor selection into a cached, fixed-shape table

## Context

### Motivation

- The neighbors of every center were held as an adjacency matrix built by a KD-tree inside the loader, about 2000 indices per center on the stored data (plan, decision 10.7).
- The cache of that matrix was keyed by the dataset name only, and nothing called the function that wrote it (finding F7).
- Points of the same trajectory close in time counted as neighbors (finding F8). Such neighbors carry no information on the Jacobian.
- The loader drew neighbors with replacement from a key built at import, so the draws did not vary with the seed, and a center with too few neighbors fell back to itself.
- The candidates were truncated by the segment length when the matrix was built, so the matrix depended on the rollout length.
- The noise level behind the inner radius came from a spline fit with a smoothing parameter.

### Forces

- The table must fit in memory at 50,000 points and serve every rollout length.
- A batch must have a fixed shape under `jit`.
- The search must not become slower with the dimension of the state, since the planned experiments reach 40 dimensions.
- A cache must never return a table that was computed on other data (rule R11).

## Decision

`build_neighbor_table(u, settings, *, key)` turns the noisy standardized training set into a `NeighborTable`, in four steps.

- **The noise level.** `estimate_noise_level` takes second differences along time, divided by the square root of 6, and scales them by the median absolute deviation times 1.4826. The estimate from third differences is stored with it as a check.
- **The radii.** The inner radius is `inner_multiplier` (8) times the noise estimate. The outer radius is the radius at which the annulus holds `outer_fraction` (0.05) of the points on average over all centers.
- **The search.** Squared distances between a chunk of centers and all points are computed in JAX. Every point is a center and a candidate. Points of the same trajectory within the Theiler window (50 steps, half a period) of a center are excluded.
- **The table.** `indices` has `max_neighbors` (256) slots per center, into the flattened training set, and `counts` has the number of valid slots. The strategy `annulus` stores a uniform random subset of the annulus, drawn with the key; the strategy `nearest` stores the nearest points between the two radii. Both stay until one training comparison decides, and the other is then deleted.

`load_or_build_table` caches the table as `table.npz` under a directory named by `cache_key(view, settings)`, a digest of the view's digest, every field of `SelectionSettings` and `SELECTOR_VERSION`. The file stores a hash of the array, and a reader that finds another hash raises. `validation_table` builds the table of another split with the radii and the noise estimates of the training table.

`SegmentLoader` draws the neighbors of a batch from the table. A stored neighbor is eligible when its trajectory has enough later points for the neighbor rollout. A center is valid when it has at least `num_neighbors` eligible neighbors, and the draw takes that many distinct eligible slots with a key that `init(key)` receives. The loader yields one `Batch` record for every method: `ts`, `centers`, `neighbors` or `None`, and `valid`.

## Consequences

- The table holds 256 indices per center and does not depend on the rollout length. About 1% of the stored neighbors are ineligible at a rollout of 11 steps on trajectories of 1000 points (plan, decision 10.22).
- The draws of two runs differ when their keys differ, and no key is built at import (rule R12).
- The batch stream differs from the old loader's, so the loss histories recorded on `prune-and-fold` are not reproduced.
- Building the table costs time quadratic in the number of points: 15 s for 10,000 points in 54 dimensions on a CPU in one run of unit 4.
- The efficient method is two numbers in its method file, 64 centers and 31 neighbors, which a test compares with the batch size of Vanilla.
- `radius_selection.py`, the adjacency matrix and `NeighborhoodSegmentLoader` are deleted. Findings F7, F8 and F10 are closed for runs after the branch.

## Alternatives rejected

- **A KD-tree.** It is faster only below about 12 dimensions, and it runs on the CPU. It stays in the tests as the oracle.
- **The whole annulus per center.** It costs about 2000 indices per center, and the fit error stopped improving near 256.
- **Truncate candidates when the table is built.** Each rollout length would need its own table.
- **Reserve a fixed future for every neighbor.** The reserve is wrong once a rollout exceeds it.
- **A spline fit for the noise level.** It has a smoothing parameter; the difference estimate has none and recovered 1% and 10% noise on Lorenz63 to within 3% in the planning round.
- **A cache keyed by the dataset name.** It returns a table for data with another noise level or seed.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the noise estimate, the two strategies, the Theiler window, the table, the search and the cache in design rounds 4 to 10 (plan, decisions 10.4 to 10.10 and 10.22).
