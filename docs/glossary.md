---
type: glossary
status: current
updated: 2026-12-02
sources:
  - "Project file ICLR2027 submission.pdf, Section 4 and Appendices F and G.2"
  - "Project document claude/roadmap-and-glossary-contracts-2026-11-30.md, third revision"
  - "plans/2026-12-01-contracts-round-2.md, item 0.3"
  - "plans/2026-12-02-runner.md, item 3.6"
---

# Glossary

Every quantity of the Neighborhood method is named here once, and a name used in code, a
document or a figure label is the name in this table. *Symbol* is the symbol of the ICLR
submission, *Code name* is the identifier under `src/neighborwatch/` on the branch
`runner`, and *Avoid* lists the names that are not used for the quantity. Joon chose
or confirmed every term on 2026-11-30 and 2026-12-01; the definitions are Claude's
wording.

| Term | Symbol | Code name | Definition | Avoid |
|---|---|---|---|---|
| center | $u_j^i$ | `centers` of `Batch` (`data/loaders.py`); `center0` of `evolve_neighborhood` (`losses/evolution.py`) | A data point around which a neighborhood is built; its trajectory is evolved with the Neural ODE itself. | "center point", "sample point", "anchor" |
| neighbor | $u_{j_k}^{i_k}$ | `neighbors` of `Batch`; `neighbors0` of `evolve_neighborhood` | A data point inside the annulus of a center, drawn at random from the points that the neighbor table lists for it. | "nearest neighbor", "neighboring point" |
| displacement | $\omega^k$ | `displacements` in `VariationalEquations.vector_field` (`continuous/variational.py`) | The vector from a center to one of its neighbors, which the second-order variational equations evolve in time. | "perturbation", "separation", "to-neighbor displacement" |
| annulus | — | the strategy `"annulus"` of `SelectionSettings` (`neighborhood/selection.py`) | The set of points whose distance from a center lies between the inner radius and the outer radius. | "ball", "shell" |
| inner radius | $r_{\min}$ | `inner_radius` of `NeighborTable`; `inner_multiplier` of `SelectionSettings` | The smaller radius of the annulus, a multiple of the noise standard deviation estimated from the data. | "minimum radius", "cutoff" |
| outer radius | $r_{\max}$ | `outer_radius` of `NeighborTable`; `find_outer_radius` in `neighborhood/selection.py` | The larger radius of the annulus, chosen so that an annulus holds a set fraction of the points on average. | "maximum radius" |
| neighborhood | $U_{(i,j)}$ | the row of a center in `NeighborTable.indices` | A center together with the neighbors in its annulus. | "cover set", "local covering set" |
| second-order variational equations | — | `VariationalEquations` at `order=2` (`continuous/variational.py`); the method `"second_order"` of `evolve_neighborhood` | The system of the paper's Eq. 7: the model's vector field for the center, together with its Taylor expansion to second order for each displacement. Solving it evolves a neighborhood with one solve per center. The order is the `order` of `VariationalEquations`. | "propagator", which in the chaos literature is the tangent linear propagator; "Taylor flow", "neighborhood flow", "jet transport" |
| exact neighbor solve | — | `exact_neighbor_solve` in `losses/evolution.py`; the method `"exact"` of `evolve_neighborhood` | The evolution of a neighborhood by solving the Neural ODE once for the center and once for each neighbor, with no expansion. | "propagator", "full solve", "brute force" |
| neighborhood discrepancy | $\ell$ | `AbstractNeighborhoodDiscrepancy` in `losses/discrepancies.py` | The mismatch between the predicted and the observed evolved neighbors of one center at one time. It has kinds: the MMD discrepancy and the paired displacement discrepancy. | "discrepancy" alone, "distance", "divergence", "neighborhood error" |
| trajectory loss | $\mathcal L_{\mathrm{traj}}$ | `TrajectoryTerm` in `losses/terms.py` | The mean squared error between the predicted and the observed trajectories of the centers. | "MSE loss", "vanilla loss" |
| neighborhood loss | $\mathcal L_{\mathrm{neigh}}$ | `NeighborhoodTerm` in `losses/terms.py` | The term that is added to the trajectory loss: the neighborhood discrepancy averaged over the times of a rollout and over the centers of a batch that have enough neighbors. | "neighbor loss", "neighborhood MSE loss" |
| MMD discrepancy | — | `MMDDiscrepancy` in `losses/discrepancies.py`, which calls `maximum_mean_discrepancy` of `metrics/measure_distances.py` | The neighborhood discrepancy that compares the predicted and the observed neighbors as two distributions, by the squared maximum mean discrepancy. The submission used it. | "MMD loss", "distributional loss" |
| paired displacement discrepancy | — | `PairedDisplacementDiscrepancy` in `losses/discrepancies.py`, with squared error only | The neighborhood discrepancy that compares each predicted displacement with the observed displacement of the same neighbor, by squared error, by a Huber penalty, or after averaging over groups of neighbors. | "neighbor displacement loss", "paired MSE" |
| variational equations at first order | — | `VariationalEquations` at `order=1`; the method `"first_order"` of `evolve_neighborhood` | The second-order variational equations with the expansion cut after its first term: each displacement evolves by the model's Jacobian along the trajectory of its center. | "propagator", "tangent flow" |
| neighborhood evolution | — | `evolve_neighborhood` in `losses/evolution.py`; `evolution` of `Loss` | The way the center and its neighbors are advanced over the neighbor rollout: by the second-order variational equations, by the variational equations at first order, or by the exact neighbor solve. | "propagation", "propagator", "neighbor solve" |
| Theiler window | — | `theiler_window` of `SelectionSettings` | The number of time steps around a center within which points of the same trajectory are not taken as its neighbors. | "temporal exclusion", "time window" |
| number of neighbors per center | $K$ | `num_neighbors` of `SegmentData` (`data/loaders.py`); `method.num_neighbors` of the configuration | How many neighbors are drawn for each center in a batch. | "group size", "neighborhood size" |
| context | — | `context` and `context_length` of `AbstractDynamicsModel` (`models/abstract.py`) | The observed points that a model reads before it predicts. A Neural ODE has a context of one point, and JacobianODE of 15. | "warm-up", "history", "initial window" |
| free-running prediction | — | `predict` of `AbstractDynamicsModel` | Prediction in which each step starts from the model's own previous prediction, with no observed state mixed in after the context. | "autonomous prediction", "open-loop prediction", "unforced rollout" |
| neighbor table | — | `NeighborTable` in `neighborhood/table.py` | The stored neighbors of every center: a fixed number of indices per center and the count of those that are valid. The neighbors of a batch are drawn from it. | "adjacency matrix", "neighbor list", "neighbor cache" |
| dataset view | — | `DatasetView` in `data/view.py` | A dataset together with the number of trajectories used, the standardization, the noise level and the noise seed. Two runs train on the same data when their views are equal. | "noisy dataset", "data configuration" |
| run seed | — | `seed` of `configs/train.yaml`; `RunKeys.from_seed` in `experiment/seeds.py` | The one seed of a training run, from which the initialization of the model, the keys of the neighbor tables, the order of the batches and the draws of neighbors are derived. The noise seed is not derived from it. | "key", "random seed" alone |
| rollout length | — | `rollout_steps` of `SegmentData` (`data/loaders.py`); `training.rollout_steps` of the configuration | [unconfirmed] The number of time steps that a prediction is advanced from its context in the trajectory loss. A segment has one point more. | "segment length", "horizon" |
| neighbor rollout length | — | `neighbor_rollout_steps` of `Loss` and of `SegmentData` | The number of time steps over which the neighbors of a center are evolved and compared. It is at most the rollout length of the trajectory loss. A neighbor's segment has one point more. | "neighbor trajectory length", "neighbor horizon" |
| unconditional regularization | — | `UnconditionalRegularization` in `losses/terms.py` | DySLIM's first term: the MMD between the observed states of a batch and the model's predictions from them. Its weight is $\lambda_1$. The name is the DySLIM paper's. | "invariant measure loss", "mmd 1" |
| conditional regularization | — | `ConditionalRegularization` in `losses/terms.py` | DySLIM's second term: the MMD between the observed and the predicted states of a batch at the same time. Its weight is $\lambda_2$. The name is the DySLIM paper's. | "mmd 2" |
