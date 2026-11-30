---
type: glossary
status: current
updated: 2026-12-01
sources:
  - "Project file ICLR2027 submission.pdf, Section 4 and Appendices F and G.2"
  - "Project document claude/roadmap-and-glossary-contracts-2026-11-30.md, third revision"
---

# Glossary

Every quantity of the Neighborhood method is named here once, and a name used in code, a
document or a figure label is the name in this table. *Symbol* is the symbol of the ICLR
submission, *Code name* is the identifier in
`src/neighborwatch/neighborhood/neighborhood.py` on the branch `prune-and-fold` unless the cell names
another module, and *Avoid* lists the names that are not used for the
quantity. Every row is Claude's reading of the submission and the code, and Joon has not
confirmed any of them.

| Term | Symbol | Code name | Definition | Avoid |
|---|---|---|---|---|
| center | $u_j^i$ | `u0` in `NeighborhoodMSELoss.propagate_neighborhood` (`:303`) | A data point around which a neighborhood is built; its trajectory is evolved with the Neural ODE itself. | "center point", "sample point", "anchor" |
| neighbor | $u_{j_k}^{i_k}$ | `u_neigh0`; `u_nn_data` in a batch (`:343`) | A data point inside the annulus of a center, drawn at random from the points that the adjacency matrix lists for it. | "nearest neighbor", "neighboring point" |
| displacement | $\omega^k$ | `du0` (`:327`) | The vector from a center to one of its neighbors, which the second-order variational equations evolve in time. | "perturbation", "separation", "to-neighbor displacement" |
| annulus | — | `within_range` in `NeighborhoodSegmentLoader._build_adjacency_matrix` (`:147`) | The set of points whose distance from a center lies between the inner radius and the outer radius. | "ball", "shell" |
| inner radius | $r_{\min}$ | `r_min`; `find_r_min` in `radius_selection.py:35` | The smaller radius of the annulus, a multiple of the noise standard deviation estimated from the data. | "minimum radius", "cutoff" |
| outer radius | $r_{\max}$ | `r_max`; `find_r_max` in `radius_selection.py:59` | The larger radius of the annulus, chosen so that an annulus holds a set fraction of the points on average. | "maximum radius" |
| neighborhood | $U_{(i,j)}$ | the row of a center in `AdjacencyMatrix` | A center together with the neighbors in its annulus. | "cover set", "local covering set" |
| second-order variational equations | — | `NeuralNeighborhoodFlow` (`:207`); the branch of `NeighborhoodMSELoss.propagate_neighborhood` that an integer `taylor_order` selects (`:325`) | The system of the paper's Eq. 7: the model's vector field for the center, together with its Taylor expansion to second order for each displacement. Solving it evolves a neighborhood with one solve per center. The order is `taylor_order`, which is 2 by default. | "propagator", which in the chaos literature is the tangent linear propagator; "Taylor flow", "neighborhood flow", "jet transport" |
| exact neighbor solve | — | the branch of `NeighborhoodMSELoss.propagate_neighborhood` that `taylor_order=None` selects (`:314`) | The evolution of a neighborhood by solving the Neural ODE once for the center and once for each neighbor, with no expansion. | "propagator", "full solve", "brute force" |
| neighborhood discrepancy | $\ell$ | the call of `maximum_mean_discrepancy` inside `neighborhood_loss` (`:380`) | The mismatch between the predicted and the observed evolved neighbors of one center at one time. It has kinds: the MMD discrepancy and the paired displacement discrepancy. | "discrepancy" alone, "distance", "divergence", "neighborhood error" |
| trajectory loss | $\mathcal L_{\mathrm{traj}}$ | `loss_traj` (`:371`) | The mean squared error between the predicted and the observed trajectories of the centers. | "MSE loss", "vanilla loss" |
| neighborhood loss | $\mathcal L_{\mathrm{neigh}}$ | `loss_neigh` (`:385`), computed by the inner function `neighborhood_loss` (`:375`) | The term that is added to the trajectory loss: the neighborhood discrepancy averaged over the times of a rollout and over the centers of a batch that have enough neighbors. | "neighbor loss", "neighborhood MSE loss" |
| MMD discrepancy | — | `maximum_mean_discrepancy` in `metrics/measure_distances.py` | The neighborhood discrepancy that compares the predicted and the observed neighbors as two distributions, by the squared maximum mean discrepancy. The submission used it. | "MMD loss", "distributional loss" |
| paired displacement discrepancy | — | none yet | The neighborhood discrepancy that compares each predicted displacement with the observed displacement of the same neighbor, by squared error, by a Huber penalty, or after averaging over groups of neighbors. | "neighbor displacement loss", "paired MSE" |
| variational equations at first order | — | `NeuralNeighborhoodFlow` with `taylor_order=1` (`:326`) | The second-order variational equations with the expansion cut after its first term: each displacement evolves by the model's Jacobian along the trajectory of its center. | "propagator", "tangent flow" |
| Theiler window | — | none yet | The number of time steps around a center within which points of the same trajectory are not taken as its neighbors. | "temporal exclusion", "time window" |
| number of neighbors per center | $K$ | `num_neighbors` of `NeighborhoodSegmentLoader` (`:84`), which is the configured value minus one when a batch is split among centers (`:102-108`) | How many neighbors are drawn for each center in a batch. | "group size", "neighborhood size" |
| context | — | none yet | The observed points that a model reads before it predicts. A Neural ODE has a context of one point, and JacobianODE of 15. | "warm-up", "history", "initial window" |
| free-running prediction | — | none yet | Prediction in which each step starts from the model's own previous prediction, with no observed state mixed in after the context. | "autonomous prediction", "open-loop prediction", "unforced rollout" |
| neighbor table | — | `AdjacencyMatrix` (`:32`) until unit 4 | The stored neighbors of every center: a fixed number of indices per center and the count of those that are valid. The neighbors of a batch are drawn from it. | "adjacency matrix", "neighbor list", "neighbor cache" |
| dataset view | — | none yet | A clean dataset together with the number of trajectories used, the noise level, the noise seed and the coordinates. Two runs train on the same data when their views are equal. | "noisy dataset", "data configuration" |
| run seed | — | `key` of the model configuration and `random_seed` of the batching, which are separate at `eda16b7` | The one seed of a training run, from which the initialization of the model, the order of the batches and the draws of neighbors are derived. The noise seed is not derived from it. | "key", "random seed" alone |
| neighbor rollout length | — | `neighbor_traj_length` of `NeighborhoodMSELoss` (`:299`) | The number of time steps over which the neighbors of a center are evolved and compared. It is at most the rollout length of the trajectory loss. | "neighbor trajectory length", "neighbor horizon" |
| unconditional regularization | — | `mmd1` in `loss_functions.py` (`:125-130`) | DySLIM's first term: the MMD between the observed states of a batch and the model's predictions from them. Its weight is $\lambda_1$. The name is the DySLIM paper's. | "invariant measure loss", "mmd 1" |
| conditional regularization | — | `mmd2` in `loss_functions.py` (`:132-137`) | DySLIM's second term: the MMD between the observed and the predicted states of a batch at the same time. Its weight is $\lambda_2$. The name is the DySLIM paper's. | "mmd 2" |
