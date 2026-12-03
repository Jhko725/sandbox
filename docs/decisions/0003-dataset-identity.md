---
type: decision
status: amended
updated: 2026-12-03
id: ADR-0003
sources:
  - "../plans/2026-12-01-contracts.md"
  - "../plans/2026-12-01-contracts-round-2.md"
  - "../plans/2026-12-03-evaluation.md"
---

# ADR-0003: A clean dataset with a content hash, and a view

## Context

### Motivation

- A training set was made in the training script: load the file, standardize, add noise with a default seed. Nothing recorded which noise realization or which statistics a run had used, and two runs could not be shown to train on the same data.
- Validation data were loaded without noise, while Appendix C of the submission says that checkpoints were selected on noisy validation data (finding F6).
- The cache of neighbors was keyed by the dataset name only (finding F7). A cache needs an identity of the array it was computed on (rule R11).

### Forces

- A real dataset has one noise realization. The comparison of methods over model seeds must not vary it.
- The noise level must keep its meaning as a fraction of the standard deviation of the clean data.

## Decision

A training set is fixed by two layers.

- **The dataset.** `TimeSeriesDataset` is the file as loaded: a frozen dataclass of the NumPy arrays `t` and `u` with the named fields `period`, `lyapunovs`, `lyapunov_settings` and `content_hash`. `lyapunov_settings` is a `LyapunovSettings` of the span, the step and the tolerances with which `lyapunovs` was computed, so that the spectrum of a model can be computed alike; the file stores them as four attributes, and a file without them does not load. The trajectories share the one time axis `t`, as they do in the file. The dataset holds read-only views of both arrays, so a write through it raises and cannot leave the content hash stale. The content hash is `hash_arrays(t, u)`, the SHA-256 of the two arrays with their shapes and dtypes. `to_hdf5` writes the file, and `from_hdf5` reads it and raises when the file stores no content hash or one that differs from the hash of its arrays.
- **The view.** `DatasetView` is a frozen dataclass of the dataset, a `Standardization`, the number of trajectories used, the noise level and the noise seed. It owns every transform: `clean` and `noisy` are cached, read-only arrays of the first trajectories at the shared times `t`, where `clean` is the standardized states and `noisy` adds noise of standard deviation `noise_level` to each coordinate. `view.digest()` is a short hash of the content hash, the trajectory count, the noise level and seed, and the mean, the scale and the source of the standardization. Two runs train on the same data when their digests are equal.

`Standardization` is the bijection `(x - mean) / scale` with NumPy leaves and a static `source`, the hash of the states its statistics were computed from. `Standardization.compute(u)` builds it. The training script computes it from the unstandardized states of the training view and gives the same one to the validation view; `view.is_statistics_source` is true for the first only, and the script raises when it is false for the training view.

The noise is drawn by NumPy's default generator, seeded with the noise seed and the first 64 bits of the dataset's content hash, for the whole array of the file, and then cut to the trajectories of the view. Two files therefore get different noise under one seed, one file gets the same noise in every run, and the noise of the first `n` trajectories does not depend on `n`. The noise seed is a field of the data configuration and is not derived from the seed of the model.

The generation script runs the burn-in with the library's solve function, builds each dataset with `generate_ode_dataset`, which solves from states that are already on the attractor, and saves it with `to_hdf5`. The tests build their data with the same function. It estimates the period once, on the split named `train`, and uses it for every split. Its batch size is a setting, `batch_size: 0`, which the dataset record states.

## Consequences

- Validation data are noisy, which closes finding F6 for runs after the branch.
- The cache of the neighbor table is keyed by the digest of the view (ADR-0004).
- The loader takes the arrays `t` and `u` of a view, and knows nothing of views.
- The analysis scripts build the same two views as training, so they standardize and then add noise, which closes finding F14 for them.
- A stored file from before the branch has no content hash and does not load. The stored data are regenerated once, by Joon, after the merge.
- The content hash identifies a stored file and not the recipe that made it. The hash changes with the batch size of the solve, so no bit-for-bit regeneration is promised: three batch sizes gave three hashes for one seed in the planning session.
- The three splits of a regenerated dataset share one sampling interval.
- The single time axis of round 3 changed every content hash. No stored file carried a hash yet, so none was invalidated; after the regeneration the same change would rename every dataset.
- A frozen dataclass holds a module here, which rule R2 allows when the module's leaves are NumPy arrays.

## Alternatives rejected

- **Derive the noise seed from the seed of the model.** The data would then differ between the runs that a comparison averages over.
- **Standardize by the statistics of the noisy data.** The noise level would no longer be a fraction of the clean standard deviation.
- **One seed for every split.** A validation file of the shape of the training file then gets the same noise array, which unit 3 first did and Joon rejected.
- **Require regenerated data with a stored hash.** The hash is a function of the arrays, so a file without it loses nothing.
- **A dataset that knows its transforms, and two classes for a view.** *Superseded* on 2026-12-01: `TimeSeriesDataset` carried `coordinates`, `add_noise` and `standardize`, and `load_view` and `apply_view` returned a `DatasetView` and a `ViewedSplit`. One responsibility was split over three classes.
- **`Coordinates` beside `transforms.Standardize`.** *Superseded* on 2026-12-01: two classes held a mean and a scale.
- **Accept a file without a stored hash.** *Superseded* on 2026-12-01: the stored files are regenerated, so no file needs the fallback. The entry above that rejected requiring regenerated data is reversed by this one.
- **A period for each split.** *Superseded* on 2026-12-01: three estimates gave three sampling intervals.
- **A copy of the times for each trajectory.** *Superseded* on 2026-12-02: the file stored one axis, `to_hdf5` refused a dataset with any other times, and the copies only entered the hash. A dataset whose trajectories have different times cannot be represented, which Joon accepted.
- **Writable arrays, with read-only copies made by the view.** *Superseded* on 2026-12-02: a write to `dataset.u` left the content hash stale without an error.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the two layers, the explicit noise seed, the clean statistics and the noisy validation in design round 3, and the separate noise of each split in his review of unit 3.
- 2026-12-01, `contracts`, round 2: amended after Joon's review of round 1. The dataset became the file as loaded, `DatasetView` took over the transforms with `Standardization`, a file without a content hash raises, and the generation script fixes its batch size and estimates one period (plan of round 2, decisions 10.11 to 10.17).
- 2026-12-02, `contracts`, round 3: amended after Joon's review of round 2. The times became one shared axis, the dataset holds read-only views of its arrays, and `generate_ode_dataset` became the one function that turns solved trajectories into a dataset (Joon's decisions of 2026-12-02 in the session; change document, *Design*).
- 2026-12-03, `evaluation`: amended. The data file records the span, the step and the tolerances with which its Lyapunov spectrum was computed, as the attributes `lyapunov_t_max`, `lyapunov_dt`, `lyapunov_rtol` and `lyapunov_atol`, and `TimeSeriesDataset` holds them as `lyapunov_settings`. A file without them does not load (plan of `evaluation`, decision 10.4).
