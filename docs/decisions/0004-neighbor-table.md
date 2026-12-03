---
type: decision
status: amended
updated: 2026-12-03
id: ADR-0004
sources:
  - "../plans/2026-12-01-contracts.md"
  - "../plans/2026-12-01-contracts-round-2.md"
  - "../plans/2026-12-02-runner.md"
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

`build_neighbor_table(u, settings, *, key, chunk_size)` turns the noisy standardized training set into a `NeighborTable`, in four steps.

- **The noise level.** `estimate_noise_level(u, order=2)` takes second differences along time, divided by the square root of 6, and scales them by the median absolute deviation times 1.4826. The function takes the order of the difference as a keyword; the tests compare the estimates at order 2 and at order 3, and nothing else reads the order 3.
- **The radii.** The inner radius is `inner_multiplier` (8) times the noise estimate. The table stores the radii and not the estimate, which is the inner radius divided by the multiplier. The outer radius is the radius at which the annulus holds `outer_fraction` (0.05) of the points on average over all centers. `find_outer_radius` locates it with two histogram passes of `radius_bins` (1024) bins each, so the bin count sets the resolution of the radius.
- **The search.** Squared distances from each center to all points are computed in JAX. Every point is a center and a candidate. Points of the same trajectory within the Theiler window (50 steps, half a period) of a center are excluded.
- **The table.** `indices` has `max_neighbors` (256) slots per center, into the flattened training set, and `counts` has the number of valid slots. The strategy `annulus` stores a uniform random subset of the annulus, drawn with the key; the strategy `nearest` stores the nearest points between the two radii. Both stay until one training comparison decides, and the other is then deleted.

`SelectionSettings` holds every setting that changes the table, `radius_bins` among them, and the module has no tuning constant. `chunk_size` is a keyword of the functions and not a setting: it is the number of centers whose distances are held at once, and the table does not depend on it. The histogram is a `vmap` over the centers of a chunk and a `scan` over the chunks, and the search maps one center with `jax.lax.map`.

A table saves and loads itself. `NeighborTable.save(path, *, u_hash)` writes an `.npz` file with a hash of the array the table was built from, and `NeighborTable.load(path, *, u_hash)` raises when the stored hash differs. `load_or_build_table` caches the table under a directory named by `SelectionSettings.cache_key(view, *, key)`. That key is a digest of the view's digest, every field of the settings and `SELECTOR_VERSION`, and under the strategy `annulus` also of the data of the PRNG key. `validation_table` builds the table of another split with the radii of the training table. Both functions are in `neighborhood/selection.py`.

`SegmentData` holds a `NeighborData`, the table's indices and the eligibility array, beside the trajectories, and its methods `draw_batch` and `gather_batch` in `data/loaders.py` draw the neighbors of a batch from it ([ADR-0006](0006-trainer-run-experiment.md)). A stored neighbor is eligible when its trajectory has enough later points for the neighbor rollout. A center is valid when it has at least `num_neighbors` eligible neighbors, and the draw takes that many distinct eligible slots with the key that the caller passes. Every method gets one `Batch` record: `ts`, `centers`, `neighbors` or `None`, and `valid`.

## Consequences

- The table holds 256 indices per center and does not depend on the rollout length. About 1% of the stored neighbors are ineligible at a rollout of 11 steps on trajectories of 1000 points (plan, decision 10.22).
- The draws of two runs differ when their keys differ, and no key is built at import (rule R12).
- Under `annulus` each model seed builds and caches its own table, and the spread of a result over seeds includes the stored subset. Under `nearest` the key changes nothing, and every seed reads one table.
- A change of `radius_bins` names another cache entry; a change of `chunk_size` does not.
- `SELECTOR_VERSION` is 3 since round 3, when the stored file lost its noise fields, and the digest of a view changed with ADR-0003, so no table cached before round 3 is read.
- The batch stream differs from the old loader's, so the loss histories recorded on `prune-and-fold` are not reproduced.
- Building the table costs time quadratic in the number of points: about 8 s for 10,000 points in 54 dimensions on a 14-core CPU in the runs of round 2. It is not timed on a GPU.
- The efficient method is two numbers in its method file, 64 centers and 31 neighbors, which a test compares with the batch size of Vanilla.
- `radius_selection.py`, the adjacency matrix, `NeighborhoodSegmentLoader` and `neighborhood/cache.py` are deleted. Findings F7, F8 and F10 are closed for runs after the branch.

## Alternatives rejected

- **A KD-tree.** It is faster only below about 12 dimensions, and it runs on the CPU. It stays in the tests as the oracle.
- **The whole annulus per center.** It costs about 2000 indices per center, and the fit error stopped improving near 256.
- **Truncate candidates when the table is built.** Each rollout length would need its own table.
- **Reserve a fixed future for every neighbor.** The reserve is wrong once a rollout exceeds it.
- **A spline fit for the noise level.** It has a smoothing parameter; the difference estimate has none and recovered 1% and 10% noise on Lorenz63 to within 3% in the planning round.
- **Both noise estimates in the table, as a record `NoiseLevel`.** *Superseded* on 2026-12-02: nothing outside the tests read the third-order estimate or the spread of the two, and `validation_table` rebuilt the record only to pass it through. Joon may revive the comparison for sparser datasets.
- **A cache keyed by the dataset name.** It returns a table for data with another noise level or seed.
- **A cache key without the PRNG key.** *Superseded* on 2026-12-01: under `annulus` a run with another model seed read the table that the first seed had built.
- **The PRNG key in the cache key under every strategy.** Under `nearest` the key changes nothing, and it would force a rebuild for each seed.
- **Module constants for the chunk size and the bin count, and padded chunks.** *Superseded* on 2026-12-01: the bin count changes the outer radius and belongs in the cache key, and `jax.lax.map` and `scan` replace padding written by hand.
- **Cache functions in a module of their own.** *Superseded* on 2026-12-01: each function of `cache.py` belonged to one class.
- **`jax.lax.map` over single centers for the histogram.** It timed a little faster on a CPU in the planning session; Joon chose the scan over chunks because a GPU should prefer it and it carries `[bins]` numbers and not `[centers, bins]`.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the noise estimate, the two strategies, the Theiler window, the table, the search and the cache in design rounds 4 to 10 (plan, decisions 10.4 to 10.10 and 10.22).
- 2026-12-01, `contracts`, round 2: amended after Joon's review of round 1. `radius_bins` became a setting and `chunk_size` a keyword, the search lost its own chunking, the table gained `save` and `load`, the cache key became a method that reads the PRNG key under `annulus`, and `neighborhood/cache.py` was deleted (plan of round 2, decisions 10.18, 10.21 and 10.22).
- 2026-12-02, `contracts`, round 3: amended after Joon's review of round 2. The noise estimate became one number at a given order, the table lost its noise fields, `load_or_build_table` lost the builder that only a test passed, and `SELECTOR_VERSION` became 3 (Joon's decisions of 2026-12-02 in the session; change document, *Design*).
- 2026-12-02, `runner`: amended. The eligibility array and the draws now live in `SegmentData`, `draw_batch` and `gather_batch`, and `SegmentLoader` is deleted (plan of `runner`, decision 10.5; ADR-0006).
- 2026-12-03, `runner`, round 2: amended. The table's indices and the eligibility array are the record `NeighborData`, which `SegmentData` holds, and the draws are methods of `SegmentData` ([`changes/2026-12-02-runner.md`](../changes/2026-12-02-runner.md), *Design*, Round 2).
