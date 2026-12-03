---
type: paper
status: current
updated: 2026-12-03
sources:
  - "Project file ICLR2027 submission.pdf"
  - "docs/paper-map.md of the branch docs-conventions at 5b78193"
  - "plans/2026-11-30-conventions.md, unit 3"
---

# Paper record: *Watch Your Neighbors*

This record ties the paper *Watch Your Neighbors: Training Statistically Accurate
Chaotic Systems with Local Phase Space Information* to the code. A difference between
the draft and the code is found by reading section 6, not by an audit.

## 1. Identity

The draft is the ICLR 2027 submission that was withdrawn on 2026-11-13, kept as
`ICLR2027 submission.pdf` in the Project. The code it reports is the tag
`iclr2027-submission` at `3b12b0d`, with the lock file `uv.lock` of that commit. The
next venue is not decided ([`roadmap.md`](../roadmap.md)).

## 2. Figures

The rows are the figures and tables of the submission, carried from `paper-map.md` at
`5b78193`. *Command* names what produced the item at that commit, and a `?` there means
that nobody has confirmed it. No item has a command that regenerates it yet, so every
row is `planned`.

| Figure | Panel | Command | Runs and datasets | Output file | State |
|---|---|---|---|---|---|
| Fig. 1 | — | drawn | — | — | planned |
| Fig. 2 | — | `notebooks/evaluation/<system>_eval.ipynb` ? | `data=*`, all methods; runs ? | — | planned |
| Fig. 3 | — | `notebooks/evaluation/long_term.ipynb` ? | ? | — | planned |
| Fig. 4 | — | `notebooks/evaluation/jacobian_error.ipynb` ?, `scripts/evaluate.py` with the metric `jacobian_error` ? | ? | — | planned |
| Fig. 5 | — | `notebooks/evaluation/lyapunov_exponents.ipynb`, `scripts/evaluate.py` with the metric `lyapunov_error` | `configs/evaluate.yaml`; runs ? | — | planned |
| Table 1 | — | `notebooks/evaluation/hyperchen05_eval.ipynb` ? | `data=hyperchen05`; runs ? | — | planned |
| Fig. 6 | — | `notebooks/evaluation/sweep.ipynb` ? | `method=dyslim` multirun; runs ? | — | planned |
| Fig. 7 | — | `notebooks/evaluation/hyperparameter_selection.ipynb` ? | `method=neighborhood` multirun over `num_neighbors` and `weight`; runs ? | — | planned |
| Fig. 8 | — | `notebooks/evaluation/metrics.ipynb` ?, `scripts/evaluate.py` with the `_baseline` details of the distribution metrics ? | ? | — | planned |
| Table 2 | — | ? | `method.loader_partial.r_min_kwargs.multiplier`; runs ? | — | planned |
| Table 3 | — | ? | `method.loader_partial.r_max_kwargs.target_neighborhood_rel_size`; runs ? | — | planned |
| Table 4 | — | ? | `method=jacobian_matching` ?, which has no file under `configs/method/`; runs ? | — | planned |
| Table 5 | — | ? | as Table 4 | — | planned |
| Table 6 | — | `notebooks/evaluation/jacobian_error.ipynb` ? | as Table 4 | — | planned |
| Table 7 | — | as Table 6 | as Table 4 | — | planned |
| Table 8 | — | `notebooks/analysis/tangent_evolution.ipynb` ? | — | — | planned |
| Table 9 | — | NeurIPS-round benchmark script ? | synthetic point clouds | — | planned |
| Table 10 | — | wandb | all runs ? | — | planned |
| Table 11 | — | `notebooks/evaluation/sinkhorn.ipynb`, `scripts/evaluate.py` with the metric `sinkhorn` | `configs/evaluate.yaml`; runs ? | — | planned |

## 3. Equations

No equation is tied to a code symbol yet; the rows come with the evaluation contract of
the later work in [`roadmap.md`](../roadmap.md).

## 4. Parameters

No parameter of the draft has been compared with a configuration key yet; the rows come
with the same contract.

## 5. Numerical claims

No number of the running text has a source row yet; each one gets a row when the
evaluation contract regenerates it.

## 6. Open differences

Rows D1 to D6 were found by the planning session of 2026-11-30, at `3b12b0d` for the
code and in the reviews of the submission for D5 and D6. Each number in parentheses is
the row of the plan's table of findings, and D1 to D4 also stand in
[`findings.md`](../findings.md) under that number. Joon decides each, before the draft
is revised for the next venue.

| # | Difference | Evidence | Decides | By when |
|---|---|---|---|---|
| D1 (F5) | The neighborhood loss is a V-statistic MMD, which averages the full kernel matrices with their diagonals. The paper's Eq. 8 writes the unbiased estimator. | `src/neighborwatch/metrics/measure_distances.py:55` | Joon | the revised draft |
| D2 (F6) | Validation data are loaded without noise. Appendix C says that checkpoint selection used noisy validation data. | `scripts/training/train_baselines.py:28-30` at `eda16b7`; since the branch `contracts` validation data are noised (`train_baselines.py:28`) | Joon | the revised draft |
| D3 (F9) | The efficient loss integrates each neighbor twice, once in the Taylor system and once exactly. Appendix H counts the first only. | `src/neighborwatch/neighborhood/neighborhood.py:431-438` at `eda16b7`; now `rollout` in `src/neighborwatch/losses/prediction.py` | Joon | the revised draft |
| D4 (F10) | A batch has `batch_size // num_neighbors` centers with `num_neighbors - 1` neighbors each. The paper writes B = B′(K+1). | `src/neighborwatch/neighborhood/neighborhood.py:101-104` at `eda16b7`; since the branch `contracts` the method file writes 64 centers and 31 neighbors (`scripts/training/configs/method/efficient_neighborhood.yaml`) | Joon | the revised draft |
| D5 (F11) | Appendix B.2 labels the Lorenz63 parameters (ρ, σ, β) = (10, 8/3, 28), which is the order (σ, β, ρ). | reviewer maHS, ICLR 2027 | Joon | the revised draft |
| D6 (F12) | Eq. 15 squares the norm in a root-mean-square error. | reviewer maHS, ICLR 2027 | Joon | the revised draft |
