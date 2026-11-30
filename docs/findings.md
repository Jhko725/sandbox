---
type: findings
status: current
updated: 2026-11-30
sources:
  - "docs/findings.md of the branch docs-conventions at 5b78193, rows F1 to F4"
  - "plans/2026-11-30-conventions.md, unit 3, rows F5 to F10"
---

# Findings

The append-only ledger of anything discovered that bears on a reported result or
constrains a later branch. Each row names its evidence and the action taken; cleanup
goes in [`roadmap.md`](roadmap.md) instead. Rows F1 to F4 are carried with their
standing on the branch `docs-conventions` at `5b78193`, where the documents they name
were planned; those documents do not exist on this branch. Rows F5 to F10 were read at
`3b12b0d` by the planning session of 2026-11-30, and their paths and line numbers refer
to that commit.

| # | Date | Finding | Evidence | Affects | Action and state |
|---|---|---|---|---|---|
| F1 | 2026-10-21 | Lorenz96 (18D) runs from the NeurIPS round showed a low-noise win for the Neighborhood method that was not used in either submission. | Joon (stated); runs to be located on disk | the dimensionality question (reviewer Hd1Z); experiment 2.1 | Becomes the first result of `experiments/lorenz96-dimension.md`; run directories recorded there. |
| F2 | 2026-10-21 | The double-JVP identity used for the nested forward-mode AD (submission Eq. 7) is due to Nzoyem et al. 2025 and is not cited. | rebuttal drafts (NeurIPS round) | the paper's related-work and method sections | Citation added in the revised paper (Phase 3). |
| F3 | 2026-10-21 | JAX's GPU preallocation makes wandb system-memory metrics unreliable; peak memory must be read from `jax.local_devices()[0].memory_stats()["peak_bytes_in_use"]`. | Joon (stated); NeurIPS-round benchmarking | Table 9 (FLOPs and peak memory) and any cost claim in the rebuttal | Experiment 2.3 measures memory this way; `metrics.md` row M10. |
| F4 | 2026-10-21 | Evaluation metrics are defined per notebook (`notebooks/evaluation/*`) and the paper's tables were assembled by hand; no script regenerates them. | `architecture.md` [deduced]; `paper-map.md` | reproducibility of Tables 1, 4–8, 11 | Phase 1.3 (`evaluation/`), Phase 0.8 (`paper-map.md`); any discrepancy found when regenerating gets its own row here. |
| F5 | 2026-11-30 | The neighborhood loss is a V-statistic MMD, which averages the full kernel matrices with their diagonals. The paper's Eq. 8 writes the unbiased estimator. | `dynamical_systems/metrics/measure_distances.py:55` | Eq. 8; every neighborhood-loss result | open [unconfirmed] |
| F6 | 2026-11-30 | Validation data are loaded without noise. Appendix C says that checkpoint selection used noisy validation data. | `scripts/training/train_baselines.py:26-28` | Appendix C; the checkpoints behind every reported number | open [unconfirmed] |
| F7 | 2026-11-30 | The neighbor cache is keyed by dataset name only, the train and validation loaders are built from one partial, and nothing calls `save_loader_cache`. | `scripts/training/configs/method/efficient_neighborhood.yaml:26`; `train_baselines.py:30-32`; `neighborhood.py:157` | runs that read a cache file | open [unconfirmed] |
| F8 | 2026-11-30 | No Theiler window: points of the same trajectory beyond the inner radius count as neighbors. | `neighborhood.py:147-155` | the neighborhoods of every Neighborhood run | open [unconfirmed] |
| F9 | 2026-11-30 | The efficient loss integrates each neighbor twice, once in the Taylor system and once exactly. Appendix H counts the first only. | `neighborhood.py:465-472` | Appendix H; Tables 9 and 10 | open [unconfirmed] |
| F10 | 2026-11-30 | A batch has `batch_size // num_neighbors` centers with `num_neighbors - 1` neighbors each. The paper writes B = B′(K+1). | `neighborhood.py:108-111` | Section 4; Appendix H | open [unconfirmed] |

2026-11-30, `prune-and-fold`: the evidence of F5 to F10 names paths and lines of `3b12b0d`. After the deletions and the fold the same lines are: F5 `src/neighborwatch/metrics/measure_distances.py:55`; F6 `scripts/training/train_baselines.py:28-30`; F7 `scripts/training/configs/method/efficient_neighborhood.yaml:25`, `scripts/training/train_baselines.py:32-34` and `src/neighborwatch/neighborhood/neighborhood.py:150`; F8 `src/neighborwatch/neighborhood/neighborhood.py:140-148`; F9 `src/neighborwatch/neighborhood/neighborhood.py:431-438`; F10 `src/neighborwatch/neighborhood/neighborhood.py:101-104`.
