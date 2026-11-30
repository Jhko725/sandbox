---
type: decision
status: accepted
updated: 2026-12-01
id: ADR-0003
sources:
  - "../plans/2026-12-01-contracts.md"
---

# ADR-0003: A clean dataset with a content hash, and a view

## Context

### Motivation

- A training set was made in the training script: load the file, standardize, add noise with a default seed. Nothing recorded which noise realization or which statistics a run had used, and two runs could not be shown to train on the same data.
- Validation data were loaded without noise, while Appendix C of the submission says that checkpoints were selected on noisy validation data (finding F6).
- The cache of neighbors was keyed by the dataset name only (finding F7). A cache needs an identity of the array it was computed on (rule R11).

### Forces

- The stored files predate the branch and carry no hash, and regenerating them is not required.
- A real dataset has one noise realization. The comparison of methods over model seeds must not vary it.
- The noise level must keep its meaning as a fraction of the standard deviation of the clean data.

## Decision

A training set is fixed by two layers.

- **The clean dataset.** `TimeSeriesDataset` is a frozen dataclass of NumPy arrays with the named fields `period`, `lyapunovs`, `content_hash` and `coordinates`. The content hash is the SHA-256 of `t` and `u` with their shapes and dtypes. `from_hdf5` compares it with the attribute stored in the file and raises when they differ; a file without the attribute gets its hash on load.
- **The view.** `DatasetView` names the content hash of the clean training file, the number of trajectories used, the noise level, the noise seed and the coordinates (the mean and the scale per coordinate, and the hash of the set they were computed from). `view.digest()` is a short hash of those fields, and two runs train on the same data when their digests are equal.

`load_view` standardizes the clean training set by its own statistics and then adds noise of standard deviation `noise_level` to each coordinate. `apply_view` puts another split into the coordinates of the view and returns it clean and noisy. The noise of a split is drawn with the noise seed joined with the content hash of the split's clean file, so two splits of one view get different noise and one split gets the same noise in every run. The noise seed is a field of the data configuration and is not derived from the seed of the model.

## Consequences

- Validation data are noisy, which closes finding F6 for runs after the branch.
- The cache of the neighbor table is keyed by the digest of the view (ADR-0004).
- `add_noise` takes an absolute standard deviation and a seed without a default, and `standardize` takes the coordinates to use.
- Test data come in both forms, so an evaluation can report against the clean or the noisy states.
- The analysis scripts still add noise before they standardize, which is the other order; they are replaced on the branch `runner`.

## Alternatives rejected

- **Derive the noise seed from the seed of the model.** The data would then differ between the runs that a comparison averages over.
- **Standardize by the statistics of the noisy data.** The noise level would no longer be a fraction of the clean standard deviation.
- **One seed for every split.** A validation file of the shape of the training file then gets the same noise array, which unit 3 first did and Joon rejected.
- **Require regenerated data with a stored hash.** The hash is a function of the arrays, so a file without it loses nothing.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the two layers, the explicit noise seed, the clean statistics and the noisy validation in design round 3, and the separate noise of each split in his review of unit 3.
