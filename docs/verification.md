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

Row V1 holds the place of one run that has not been made. Rows V2 to V13 carry the
metrics of the branch `evaluation`, one row per oracle (decision 10.9 of the plan
[`plans/2026-12-03-evaluation.md`](plans/2026-12-03-evaluation.md)): each metric is
checked with the true system as the model, where its value is known, and where a closed
form exists on a linear system. The tests are in `tests/test_evaluation_metrics.py` and
`tests/test_metrics_distances.py`, and the tolerances are the named entries of `TOL` in
`tests/helpers.py`. The fast tier is `uv run just test`, and the slow tier is
`uv run just test-slow`. The root suite also holds `tests/test_imports.py`, which pins
no number, and `tests/test_metrics_statistical.py`, whose comparison of
`gaussian_filter1d` with SciPy's predates these conventions.

| # | Claim | Test | Oracle | Tolerance | Tier | State |
|---|---|---|---|---|---|---|
| V1 | `scripts/train.py` trains on the regenerated stored data: 100 steps of each of the three methods run to the end, and one neighbor table is built on the GPU. The row records the outcome of each method and the time to build the table. | none: a run on Joon's machine after the first implementation of the branch `evaluation` and before its exit check, as step 4 of that branch in the roadmap (Joon's decision of 2026-12-03, which supersedes decision 10.16 of the plan of `runner` and decision 10.23 of round 2 of `contracts`) | none | none | none | open: not yet run |
| V2 | The valid prediction time of a trajectory is the last time before its error first exceeds the threshold, measured from the first time, and a trajectory that never exceeds it gets the last time. | `tests/test_evaluation_metrics.py`, `test_valid_prediction_time_on_hand_built_arrays` | two trajectories of dimension 2 whose error is written out per time | exact | fast | green at `ddb9f2c` |
| V3 | With the true system as the model, the relative Jacobian error and the relative vector-field error are zero at every clean test state, no trajectory crosses the threshold of the valid prediction time, and the cosine similarity is 1. | `tests/test_evaluation_metrics.py`, `test_true_system_as_the_model` | the true Lorenz63 system as a `FieldModel` | 1e-10 | fast | green at `a900f08` |
| V4 | With the true system as the model, the relative flow-map Jacobian error is zero. | `tests/test_evaluation_metrics.py`, `test_true_system_as_the_model` | the same model, solved with its own solver | 1e-6 | fast | green at `a900f08` |
| V5 | For two linear fields `A` and `B`, the relative Jacobian error is `norm(A - B) / norm(B)` in the Frobenius norm, and the flow-map Jacobian error is the same expression of the two matrix exponentials over one sampling interval. | `tests/test_evaluation_metrics.py`, `test_linear_field_against_linear_field` | the expression written out in the test, with SciPy's `expm` | 1e-8 | fast | green at `a900f08` |
| V6 | The Jacobian of the reference system is in the training coordinates: at a standardized state it is `diag(1/s) @ J(v) @ diag(s)`, with `s` the scale of the standardization and `v` the state in the coordinates of the data file. | `tests/test_evaluation_metrics.py`, `test_reference_jacobian_is_in_the_training_coordinates` | the analytic Lorenz63 Jacobian of `tests/oracles.py` | 1e-10, relative | fast | green at `a900f08` |
| V7 | The KL divergence of the mixtures of two single points `a` and `b` is `sum((a - b)**2) / (2 * variance)`. | `tests/test_metrics_distances.py`, `test_kl_divergence_of_two_points_matches_the_closed_form` | the closed form, at 20,000 samples and a variance of 0.7 | four standard errors of the log ratios | fast | green at `e548078` |
| V8 | The KL divergence of a sample with itself is zero, and the floor gives the closed-form value for two points far apart. | `tests/test_metrics_distances.py`, `test_kl_divergence_of_a_sample_with_itself_is_zero` and `test_floor_bounds_the_divergence_of_samples_far_apart` | the identity of the two log densities; the closed-form expectation under the floor | 1e-12; four standard errors | fast | green at `e548078` |
| V9 | The samples of a long run are distinct states from the times after the discarded part, one seed gives one sample, and the baseline sample shares no state with it. | `tests/test_evaluation_metrics.py`, `test_long_run_samples` | the pooled array, searched with NumPy | exact | slow | green at `f10d45c` |
| V10 | With the true system as the model and the same seed, the MMD and the KL divergence of the long-run samples are zero. | `tests/test_evaluation_metrics.py`, `test_true_system_long_run_metrics` | the true system as the model, whose samples equal the true samples | 1e-8 | slow | green at `f10d45c` |
| V11 | With the true system as the model, the Sinkhorn divergence is zero up to the residual of the solver's convergence threshold, and far below its baseline; the spectral Hellinger distance is zero up to the square root of rounding. | `tests/test_evaluation_metrics.py`, `test_true_system_long_run_metrics` | the same model | 1e-6, and 1e-3 of the baseline for the Sinkhorn divergence; 1e-6 for the spectral Hellinger distance | slow | green at `f10d45c` |
| V12 | For a linear field with a diagonal matrix, the model's Lyapunov spectrum is the diagonal, sorted, and the Lyapunov error against a reference that stores it is zero. | `tests/test_evaluation_metrics.py`, `test_lyapunov_error_of_linear_field` | the eigenvalues of the matrix | 1e-8 | fast | green at `f10d45c` |
| V13 | The Lyapunov error passes the stored settings: with the true Lorenz63 system as the model, the error against a spectrum computed by the same call at `t_max=20` and `dt=0.2` is zero. The row does not check the accuracy of the spectrum. | `tests/test_evaluation_metrics.py`, `test_lyapunov_error_of_true_system` | `calculate_lyapunov` called with the same settings | 1e-10 | slow | green at `f10d45c` |
