---
type: dataset
status: current
updated: 2026-12-02
sources:
  - "scripts/data_generation/generate_ode_data.py"
  - "scripts/data_generation/configs/config.yaml"
  - "scripts/data_generation/configs/system/lorenz63.yaml"
  - "configs/data/lorenz63.yaml"
  - "configs/data/base.yaml"
---

# Dataset record: Lorenz63

This record describes the Lorenz63 dataset that the training configuration reads by
default: three files of 50 trajectories each, written by
`scripts/data_generation/generate_ode_data.py` with the system configuration
`lorenz63`. The stored files are not in git, so everything below is read from the
code and the configurations, each with its path.

The stored files under `data/take3/` predate round 2 of the branch `contracts`, and the
code below is the code of that round. Joon regenerates the files after the branch is
merged (plan of round 2, decision 10.20), and this record is rewritten then, with the
commit, the command and the content hashes of the new files. Until then the stored
files do not load: they carry no content hash, and `TimeSeriesDataset.from_hdf5` raises
on such a file **[code]**.

## 1. Origin

The commit that generated the stored files under `data/take3/` is not recorded in the
repository, and neither is the command that was run. The configuration in the tree is
the following.

- Script: `scripts/data_generation/generate_ode_data.py` **[code]**, a Hydra script
  whose defaults are the system `lorenz63` and the launcher `slurm`
  (`scripts/data_generation/configs/config.yaml`) **[code]**.
- Command, for a local run of this configuration:
  `uv run python scripts/data_generation/generate_ode_data.py system=lorenz63 launcher=local`
  **[deduced]** from the Hydra defaults; no recipe of the `justfile` runs it **[code]**.
- Seed: `key: 0` (`scripts/data_generation/configs/config.yaml`) **[code]**.
  `generate_datasets` builds `jax.random.key(key)` and draws the initial states of the
  `i`-th split with `jax.random.fold_in(key, i)`, the splits in the order `train`,
  `validation`, `test` of `num_trajectories` (`generate_ode_data.py`) **[code]**.
- Batch size: `batch_size: 0`, one `vmap` over the trajectories of a split
  (`configs/config.yaml`) **[code]**. The content hash of a file depends on it, because
  a batched solve rounds differently from a single one, so the hash identifies a
  stored file and not the recipe (ADR-0003).
- Output: `{savedir}/lorenz63_{split}.hdf5` with `savedir: "./data/take3"` **[code]**.

## 2. System and noise

The system is `neighborwatch.continuous.Lorenz63` at its default parameters
`sigma = 10`, `beta = 8/3`, `rho = 28` (`src/neighborwatch/continuous/lorenz.py`)
**[code]**. The splits are generated as follows, by `generate_datasets` of
`generate_ode_data.py` with the settings of `scripts/data_generation/configs/system/lorenz63.yaml` and
`scripts/data_generation/configs/config.yaml` **[code]**:

- The initial states are standard normal draws times `init_std: 1.0` plus
  `init_mean: 0.0`, run for `burnin_time: 50.0` to reach the attractor.
- The period is estimated once, from the average power spectrum of the trajectories of
  the split `train` over `t_max: 50` at a step of `0.02`, with `smoothing: 10`, and is
  used for every split.
- The recorded trajectories span `num_periods: 10` periods at `pts_per_period: 100`
  points per period, so the sampling interval is the estimated period divided by 100,
  the same in the three files.
- The Lyapunov spectrum of a split is estimated over `t_max: 400.0` at a step of `0.2`
  and averaged over its trajectories, by `calculate_lyapunov`
  (`src/neighborwatch/analysis/lyapunov.py`).
- Every solve, that of the Lyapunov spectrum included, uses `rtol: 1e-8` and
  `atol: 1e-10` with no bound on the number of steps.

The files hold clean trajectories; noise is added at training time. Training reads
`noise_level: 0.0` and `noise_seed: 0` from
`configs/data/base.yaml` **[code]**. A `DatasetView` adds noise of
standard deviation `noise_level` to each standardized coordinate, for the
training file and for the validation file. The noise of a file is drawn with
`noise_seed` and the first 64 bits of the file's content hash, so the two files get
different noise (`src/neighborwatch/data/view.py`, `src/neighborwatch/experiment/run.py`)
**[code]**.

## 3. Files

| File | Split | Key settings | Used by |
|---|---|---|---|
| `data/take3/lorenz63_train.hdf5` | train | 50 trajectories, 10 periods at 100 points per period | `scripts/train.py` through `configs/data/lorenz63.yaml` **[code]**; no paper-record row or experiment report names it |
| `data/take3/lorenz63_validation.hdf5` | validation | 50 trajectories, as above | `scripts/train.py`, as above **[code]**; no paper-record row or experiment report names it |
| `data/take3/lorenz63_test.hdf5` | test | 50 trajectories, as above | unused: no script reads `files.test` **[code]** |

Each file stores the dataset variables `trajectories` (dimensions `traj`, `time`,
`dim`) and `lyapunovs` (`dim`), the coordinate `time`, and the attributes `period`,
`content_hash`, `lyapunov_t_max`, `lyapunov_dt`, `lyapunov_rtol` and `lyapunov_atol`
(`TimeSeriesDataset.to_hdf5` in `src/neighborwatch/data/dataset.py`) **[code]**. The
four `lyapunov_*` attributes record the span, the step and the tolerances with which the
spectrum was computed, and `from_hdf5` raises on a file without them. The stored files
were written by the script's former `to_xarray`; whether they carry `content_hash` is
not recorded, and they carry no `lyapunov_*` attribute until they are regenerated.

## 4. Preprocessing

`Experiment.from_config` computes a `Standardization` from the unstandardized states of
the training file: the mean and the standard deviation of each coordinate over every
trajectory and time, with the hash of those states as its `source`
(`src/neighborwatch/transforms/bijections.py`) **[code]**. The training view and the
validation view are `DatasetView` objects with that one standardization, and both use
every trajectory of their file (`num_trajectories=None`) **[code]**. A view
standardizes the states and then adds the noise (`src/neighborwatch/data/view.py`)
**[code]**. The script raises when the training view is not the source of its
statistics **[code]**. No other transform is applied before training **[code]**.

## 5. Known problems

- The stored files were generated when each split estimated its own period, so the
  three files may have different sampling intervals **[deduced]** from the script
  before round 2 of `contracts`. The intervals of the stored files are not recorded.
  The script now estimates one period **[code]**.
- The analysis scripts `scripts/analysis_lyapunov.py` and `scripts/analysis_sinkhorn.py`
  read other files, `./data/lorenz63_large.hdf5` and `./data/lorenz63_large_test.hdf5`
  (`scripts/configs_analysis/data/lorenz63.yaml`) **[code]**, whose origin is not
  recorded in the repository.
