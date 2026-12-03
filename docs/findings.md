---
type: findings
status: current
updated: 2026-12-03
sources:
  - "docs/findings.md of the branch docs-conventions at 5b78193, rows F1 to F4"
  - "plans/2026-11-30-conventions.md, unit 3, rows F5 to F10"
  - "plans/2026-12-01-contracts.md, section 8, rows F13 to F16"
  - "plans/2026-12-01-contracts-round-2.md, item 0.4, rows F11, F12 and F17"
  - "plans/2026-12-02-runner.md, section 8, row F18"
  - "plans/2026-12-03-evaluation.md, item 0.4, rows F20 to F22"
---

# Findings

The append-only ledger of anything discovered that bears on a reported result or
constrains a later branch. Each row names its evidence and the action taken; cleanup
goes in [`roadmap.md`](roadmap.md) instead. Rows F1 to F4 are carried with their
standing on the branch `docs-conventions` at `5b78193`, where the documents they name
were planned; those documents do not exist on this branch. Rows F5 to F10 were read at
`3b12b0d` by the planning session of 2026-11-30, and their paths and line numbers refer
to that commit. Rows F11 and F12 are two rows of the same plan's table that came from
the reviews of the submission; they were added on 2026-12-01, and
[`papers/watch-your-neighbors.md`](papers/watch-your-neighbors.md) holds them as D5 and
D6. Rows F13 to F17 come from the planning rounds of the branch `contracts`, and row
F18 from the planning of the branch `runner`. Row F19 comes from the review of that
branch. Rows F20 to F22 come from the planning of the branch `evaluation`.

| # | Date | Finding | Evidence | Affects | Action and state |
|---|---|---|---|---|---|
| F1 | 2026-10-21 | Lorenz96 (18D) runs from the NeurIPS round showed a low-noise win for the Neighborhood method that was not used in either submission. | Joon (stated); runs to be located on disk | the dimensionality question (reviewer Hd1Z); experiment 2.1 | Becomes the first result of `experiments/lorenz96-dimension.md`; run directories recorded there. |
| F2 | 2026-10-21 | The double-JVP identity used for the nested forward-mode AD (submission Eq. 7) is due to Nzoyem et al. 2025 and is not cited. | rebuttal drafts (NeurIPS round) | the paper's related-work and method sections | Citation added in the revised paper (Phase 3). |
| F3 | 2026-10-21 | JAX's GPU preallocation makes wandb system-memory metrics unreliable; peak memory must be read from `jax.local_devices()[0].memory_stats()["peak_bytes_in_use"]`. | Joon (stated); NeurIPS-round benchmarking | Table 9 (FLOPs and peak memory) and any cost claim in the rebuttal | Experiment 2.3 measures memory this way; `metrics.md` row M10. |
| F4 | 2026-10-21 | Evaluation metrics are defined per notebook (`notebooks/evaluation/*`) and the paper's tables were assembled by hand; no script regenerates them. | `architecture.md` [deduced]; `paper-map.md` | reproducibility of Tables 1, 4–8, 11 | Phase 1.3 (`evaluation/`), Phase 0.8 (`paper-map.md`); any discrepancy found when regenerating gets its own row here. |
| F5 | 2026-11-30 | The neighborhood loss is a V-statistic MMD, which averages the full kernel matrices with their diagonals. The paper's Eq. 8 writes the unbiased estimator. The implementation itself was ported from DySLIM's | `dynamical_systems/metrics/measure_distances.py:55` | Eq. 8; every neighborhood-loss result | open |
| F6 | 2026-11-30 | Validation data are loaded without noise. Appendix C says that checkpoint selection used noisy validation data. | `scripts/training/train_baselines.py:26-28` | Appendix C; the checkpoints behind every reported number | open |
| F7 | 2026-11-30 | The neighbor cache is keyed by dataset name only, the train and validation loaders are built from one partial, and nothing calls `save_loader_cache`. | `scripts/training/configs/method/efficient_neighborhood.yaml:26`; `train_baselines.py:30-32`; `neighborhood.py:157` | runs that read a cache file | open |
| F8 | 2026-11-30 | No Theiler window: points of the same trajectory beyond the inner radius count as neighbors. | `neighborhood.py:147-155` | the neighborhoods of every Neighborhood run | open |
| F9 | 2026-11-30 | The efficient loss integrates each neighbor twice, once in the Taylor system and once exactly. Appendix H counts the first only. | `neighborhood.py:465-472` | Appendix H; Tables 9 and 10 | open |
| F10 | 2026-11-30 | A batch has `batch_size // num_neighbors` centers with `num_neighbors - 1` neighbors each. The paper writes B = B′(K+1). | `neighborhood.py:108-111` | Section 4; Appendix H | open |
| F11 | 2026-11-30 | Appendix B.2 labels the Lorenz63 parameters (ρ, σ, β) = (10, 8/3, 28), which is the order (σ, β, ρ). | reviewer maHS, ICLR 2027 | Appendix B.2 | open; Joon decides it with the revised draft (paper record, D5) |
| F12 | 2026-11-30 | Eq. 15 squares the norm in a root-mean-square error. | reviewer maHS, ICLR 2027 | Eq. 15 | open; Joon decides it with the revised draft (paper record, D6) |
| F13 | 2026-12-01 | The DySLIM paper states an unbiased MMD estimator, while the authors' code and ours take a plain mean over all pairs of the kernel matrices. | `google-research/swirl-dynamics` at `2371d8f`, `measure_distances.py:93`, read by the planning session (plan, section 8); `src/neighborwatch/metrics/measure_distances.py:55` | how the DySLIM baseline and Eq. 8 are described | open; the estimator is kept (plan, decisions 10.14 and 10.18) |
| F14 | 2026-12-01 | The analysis scripts add noise and then standardize by the statistics of the noisy training set, while training standardizes by the clean statistics and then adds noise. | `scripts/analysis_lyapunov.py:23-31`; `scripts/analysis_sinkhorn.py:24-32`; `load_view` in `src/neighborwatch/data/identity.py` | the coordinates of every number that the analysis scripts produced | open; the scripts keep their order until the branch `evaluation` replaces them |
| F15 | 2026-12-01 | Three behaviors of the submitted losses are kept on purpose: the means over time include the initial step, where the prediction equals the data; the MMD is a V-statistic; its bandwidths are fixed at 0.2, 0.5, 0.9 and 1.3 in standardized coordinates. [unconfirmed] | `TrajectoryTerm` and `NeighborhoodTerm` in `src/neighborwatch/losses/terms.py`; the method files under `scripts/training/configs/method/`; plan, decision 10.14 | the scale of every loss value, and how the losses behave as the dimension grows | open; changing any of them is a method decision of stage 2. Joon expects to revise the bandwidths and the initial step (his review of 2026-12-01; roadmap, stage 2) |
| F16 | 2026-12-01 | From about 12 dimensions the nearest neighbor of a point lies at 30% to 60% of the distance between random points, on simulations at the repository's data shape. The submission's runs on the 18-dimensional data passed `r_max_init=6.0` on the command line (Joon's lab note, 2026-12-01); no configuration file records it. | the planning session's simulations (plan, section 8); not rerun on this branch | whether an annulus exists in high dimension; finding F1 | open; stage 1 of the experiments checks the stored 18-dimensional data |
| F17 | 2026-12-01 | On Lorenz63 at a step of 0.01 and a true noise level of 0.01, the second-order noise estimate reads 0.0105 and the third-order estimate 0.0098; the inner radius is 8 times the second-order estimate. | the fixture of `tests/test_neighbor_selection.py`, unit 4 of round 1 of `contracts` | the inner radius of every neighbor table | open; the second-order estimate is kept (plan of round 2, decision 10.19) |
| F18 | 2026-12-02 | The old training step closed over the loader, whose trajectories and eligibility array were NumPy fields, so the dataset and the neighbor table were constants inside the compiled program. | `src/neighborwatch/training/vanilla.py:66-70` and `src/neighborwatch/data/loaders.py:240-247` at `787ef77` | the compile time and the memory of every run of the old trainer; no reported number | closed by unit 4 of `runner`: `SegmentData` is an argument of the jitted draw and of the step ([ADR-0006](decisions/0006-trainer-run-experiment.md)) |
| F19 | 2026-12-03 | The efficient loss of the submission counted a center without enough eligible neighbors once for itself and once for each of its neighbor slots, which the batch fills with copies of the center. How often a center is not valid on the stored data has not been measured. | `EfficientNeighborhoodMSELoss` in `packages/dynamics_discovery/src/dynamics_discovery/neighborhood/neighborhood.py:481-488` at the tag `iclr2027-submission`, which averages over every center and every neighbor without the mask; `Batch.valid` in `src/neighborwatch/data/loaders.py` | the trajectory loss of every run of the efficient method in the submission | open for the paper; since Round 2 of `runner` the term leaves those neighbors out (ADR-0005). The run of row V1 of the verification document can count the invalid centers |
| F20 | 2026-12-03 | `valid_prediction_time` thresholds the error averaged over trajectories at 0.2, and returns the first time when no time crosses the threshold. The paper defines one time per trajectory at a threshold of 0.3, averaged over trajectories and given in Lyapunov times. [unconfirmed] | `src/neighborwatch/metrics/pointwise.py:57-64`; nothing in `src`, `scripts` or `tests` calls the function, and the notebook `notebooks/evaluation/valid_prediction_time.ipynb` holds a copy | every reported valid prediction time | open; item 3.5 of the plan of `evaluation` replaces the function |
| F21 | 2026-12-03 | `power_spectrum1d` subtracts `mean / std` from the signal and so does not standardize it. The stored period of every data file is estimated through this function. [unconfirmed] | `src/neighborwatch/metrics/statistical.py:36`; `src/neighborwatch/analysis/characteristic_time.py:22` | the period stored in every data file, and the spectral Hellinger distance | open; item 2.5 of the plan of `evaluation` corrects the line before Joon regenerates the data |
| F22 | 2026-12-03 | The analysis scripts started the model at noisy test states and compared its states with noisy targets. The paper's appendix says that every metric uses the clean test set. [unconfirmed] | `scripts/analysis_sinkhorn.py:52`; `scripts/analysis_lyapunov.py:42` | every number that the analysis scripts produced | open; `evaluate_run` of the branch `evaluation` uses the clean test view (plan, decision 10.2) |

2026-11-30, `prune-and-fold`: the evidence of F5 to F10 names paths and lines of `3b12b0d`. After the deletions and the fold the same lines are: F5 `src/neighborwatch/metrics/measure_distances.py:55`; F6 `scripts/training/train_baselines.py:28-30`; F7 `scripts/training/configs/method/efficient_neighborhood.yaml:25`, `scripts/training/train_baselines.py:32-34` and `src/neighborwatch/neighborhood/neighborhood.py:150`; F8 `src/neighborwatch/neighborhood/neighborhood.py:140-148`; F9 `src/neighborwatch/neighborhood/neighborhood.py:431-438`; F10 `src/neighborwatch/neighborhood/neighborhood.py:101-104`.

2026-12-01, `contracts`: the branch changes the code behind F6 to F10, so the evidence
lines above name files that no longer exist. For runs after the branch: validation data
are noised under the dataset view (F6; `scripts/training/train_baselines.py:28`); the
neighbor table is cached under a key of the view and the selection settings, with a
hash of the array (F7; `src/neighborwatch/neighborhood/cache.py`); neighbors of the
same trajectory within the Theiler window are excluded (F8;
`src/neighborwatch/neighborhood/selection.py`); the efficient method still solves each
neighbor twice under the second-order variational equations, and once under the exact
neighbor solve (F9; `rollout` in `src/neighborwatch/losses/prediction.py`); the
efficient method has 64 centers with 31 neighbors each, written in
`scripts/training/configs/method/efficient_neighborhood.yaml`, so that
B = B′(K+1) holds with B = 2048 (F10). The numbers of the submission were produced by
the old code, so each row stays open for the paper until Joon decides it.

2026-12-01, `contracts`, round 2: F14 is closed for the two analysis scripts, which now
build the same two dataset views as training and so standardize by the clean training
statistics before they add noise (`scripts/analysis_lyapunov.py`,
`scripts/analysis_sinkhorn.py`); the numbers that the scripts produced before stay in
the other order. For F7, the cache key of a neighbor table is now
`SelectionSettings.cache_key` in `src/neighborwatch/neighborhood/selection.py`, and
under the strategy `annulus` it also reads the PRNG key, so a run with another model
seed no longer reads the table that the first seed built.

2026-12-02, `runner`: for F15, Joon decided on 2026-12-02 that the means over time
leave out the initial step (unit 3 of `runner`; `src/neighborwatch/losses/terms.py`).
The V-statistic and the bandwidths stay open. The method files that F15 names are now
under `configs/method/`, and the script that F6 names is `scripts/train.py`, which
builds the views in `Experiment.from_config` (`src/neighborwatch/experiment/run.py`).

2026-12-03, `evaluation`: F21 is corrected by item 2.5 of the plan: `power_spectrum1d`
standardizes as `(x - mean(x)) / std(x)` (`src/neighborwatch/metrics/statistical.py`),
and the periods of the stored files stay as they were estimated until Joon regenerates
the data. For F20, item 3.5 replaces the function: `valid_prediction_time` returns one
time per trajectory against a threshold without a default
(`src/neighborwatch/metrics/pointwise.py`), and the metric `ValidPredictionTime`
averages it at 0.3 in Lyapunov times; the copy in the notebook is unchanged. For F22,
`evaluate_run` computes every metric against the clean test view and starts every
forecast from a clean test state (`src/neighborwatch/evaluation/evaluate.py`,
[ADR-0007](decisions/0007-evaluation.md)); the two analysis scripts are deleted, and
the numbers that they produced stay as they were. The three rows stay open for the
paper until Joon decides them.
