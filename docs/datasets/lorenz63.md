---
type: dataset
status: current
updated: 2026-12-01
sources:
  - "scripts/data_generation/generate_ode_data.py"
  - "scripts/data_generation/configs/config.yaml"
  - "scripts/data_generation/configs/system/lorenz63.yaml"
  - "scripts/training/configs/data/lorenz63.yaml"
  - "scripts/training/configs/data/base.yaml"
---

# Dataset record: Lorenz63

This record describes the Lorenz63 dataset that the training configuration reads by
default: three files of 50 trajectories each, written by
`scripts/data_generation/generate_ode_data.py` with the system configuration
`lorenz63`. The stored files are not in git, so everything below is read from the
code and the configurations, each with its path.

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
- Seed: `key: 0` (`scripts/data_generation/configs/config.yaml`) **[code]**. The
  script builds `jax.random.key(cfg.key)` and draws the initial states of the `i`-th
  split with `jax.random.fold_in(key, i)`, the splits in the order `train`,
  `validation`, `test` of `num_trajectories` (`generate_ode_data.py`) **[code]**.
- Output: `{savedir}/lorenz63_{split}.hdf5` with `savedir: "./data/take3"` **[code]**.

## 2. System and noise

The system is `neighborwatch.continuous.Lorenz63` at its default parameters
`sigma = 10`, `beta = 8/3`, `rho = 28` (`src/neighborwatch/continuous/lorenz.py`)
**[code]**. Each split is generated as follows, by `generate_ode_data.py` with the
settings of `scripts/data_generation/configs/system/lorenz63.yaml` and
`scripts/data_generation/configs/config.yaml` **[code]**:

- The initial states are standard normal draws times `init_std: 1.0` plus
  `init_mean: 0.0`, run for `burnin_time: 50.0` to reach the attractor.
- The period is estimated from the average power spectrum of trajectories over
  `t_max: 50` at a step of `0.02`, with `smoothing: 10`.
- The recorded trajectories span `num_periods: 10` periods at `pts_per_period: 100`
  points per period, so the sampling interval is the estimated period divided by 100.
- The Lyapunov spectrum is estimated over `t_max: 400.0` at a step of `0.2` and
  averaged over the trajectories.
- Every solve uses `rtol: 1e-8` and `atol: 1e-10`.

The files hold clean trajectories; noise is added at training time. Training reads
`noise_std_relative: 0.0` and `noise_seed: 0` from
`scripts/training/configs/data/base.yaml` **[code]**. `load_view` adds noise of
standard deviation `noise_std_relative` to each standardized coordinate, and
`apply_view` adds noise of the same level to the validation file. The seed of a
split's noise is `noise_seed` joined with the content hash of the split's clean file
(`split_noise_seed`), so the two splits get different noise
(`src/neighborwatch/data/identity.py`, `train_baselines.py`) **[code]**.

## 3. Files

| File | Split | Key settings | Used by |
|---|---|---|---|
| `data/take3/lorenz63_train.hdf5` | train | 50 trajectories, 10 periods at 100 points per period | `scripts/training/train_baselines.py` through `scripts/training/configs/data/lorenz63.yaml` **[code]**; no paper-record row or experiment report names it |
| `data/take3/lorenz63_validation.hdf5` | validation | 50 trajectories, as above | `scripts/training/train_baselines.py`, as above **[code]**; no paper-record row or experiment report names it |
| `data/take3/lorenz63_test.hdf5` | test | 50 trajectories, as above | unused: no script reads `loadpath.test` **[code]** |

Each file stores the dataset variables `trajectories` (dimensions `traj`, `time`,
`dim`) and `lyapunovs` (`dim`), the coordinate `time`, and the attributes `period` and
`content_hash` (`to_xarray` in `generate_ode_data.py`) **[code]**. Whether the stored
files carry `content_hash` is not recorded; a file without it is accepted and its hash
is computed on load (`TimeSeriesDataset.from_hdf5` in
`src/neighborwatch/data/dataset.py`) **[code]**.

## 4. Preprocessing

`load_view` keeps the first `num_trajectories` trajectories of the training file
(all of them in `train_baselines.py`), standardizes each coordinate by the mean and the
standard deviation of those clean trajectories, and then adds the noise
(`src/neighborwatch/data/identity.py`) **[code]**. The statistics are recorded as the
`Coordinates` of the `DatasetView`, with the content hash of the set they were computed
from. The validation file is standardized with the same statistics before its noise is
added (`apply_view`) **[code]**. No other transform is applied before training
**[code]**.

## 5. Known problems

- Each split estimates its own period, and its sampling interval is that period
  divided by 100, so the three files may have different sampling intervals
  **[deduced]** from `generate_ode_data.py`, which runs the period estimation once per
  split. The intervals of the stored files are not recorded.
- The analysis scripts `scripts/analysis_lyapunov.py` and `scripts/analysis_sinkhorn.py`
  read other files, `./data/lorenz63_large.hdf5` and `./data/lorenz63_large_test.hdf5`
  (`scripts/configs_analysis/data/lorenz63.yaml`) **[code]**, whose origin is not
  recorded in the repository. They also add noise before standardizing, the other
  order from training **[code]**.
