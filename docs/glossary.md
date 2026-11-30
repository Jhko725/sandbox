---
type: glossary
status: current
updated: 2026-11-30
sources:
  - "Project file ICLR2027 submission.pdf, Section 4 and Appendices F and G.2"
---

# Glossary

Every quantity of the Neighborhood method is named here once, and a name used in code, a
document or a figure label is the name in this table. *Symbol* is the symbol of the ICLR
submission, *Code name* is the identifier in
`dynamics_discovery/neighborhood/neighborhood.py` at `02e1bb9` unless the cell names
another module, and *Avoid* lists the names that are not used for the
quantity. Every row is Claude's reading of the submission and the code, and Joon has not
confirmed any of them.

| Term | Symbol | Code name | Definition | Avoid |
|---|---|---|---|---|
| center | $u_j^i$ | `u0` in `NeighborhoodMSELoss.propagate_neighborhood` (`:317`) | A data point around which a neighborhood is built; its trajectory is evolved with the Neural ODE itself. [unconfirmed] | "center point", "sample point", "anchor" |
| neighbor | $u_{j_k}^{i_k}$ | `u_neigh0`; `u_nn_data` in a batch (`:362`) | A data point inside the annulus of a center, drawn at random from the points that the adjacency matrix lists for it. [unconfirmed] | "nearest neighbor", "neighboring point" |
| displacement | $\omega^k$ | `du0` (`:343`) | The vector from a center to one of its neighbors, which the propagator evolves in time. [unconfirmed] | "perturbation", "separation", "to-neighbor displacement" |
| annulus | — | `within_range` in `NeighborhoodSegmentLoader._build_adjacency_matrix` (`:147`) | The set of points whose distance from a center lies between the inner radius and the outer radius. [unconfirmed] | "ball", "shell" |
| inner radius | $r_{\min}$ | `r_min`; `find_r_min` in `radius_selection.py:35` | The smaller radius of the annulus, a multiple of the noise standard deviation estimated from the data. [unconfirmed] | "minimum radius", "cutoff" |
| outer radius | $r_{\max}$ | `r_max`; `find_r_max` in `radius_selection.py:59` | The larger radius of the annulus, chosen so that an annulus holds a set fraction of the points on average. [unconfirmed] | "maximum radius" |
| neighborhood | $U_{(i,j)}$ | the row of a center in `AdjacencyMatrix` | A center together with the neighbors in its annulus. [unconfirmed] | "cover set", "local covering set" |
| propagator | — | `NeighborhoodMSELoss.propagate_neighborhood` (`:317`); `NeuralNeighborhoodFlow` (`:207`) | The rule that evolves a neighborhood under the model: the second-order Taylor system of the paper's Eq. 7, or one exact solve per neighbor. [unconfirmed] | "Taylor flow", "neighborhood flow" |
| discrepancy | $\ell$ | `maximum_mean_discrepancy` in `dynamical_systems/metrics/measure_distances.py:8` | The squared maximum mean discrepancy between the predicted and the observed evolved neighbors of one center at one time. [unconfirmed] | "distance", "divergence", "neighborhood error" |
| trajectory term | $\mathcal L_{\mathrm{traj}}$ | `loss_traj` (`:387`) | The mean squared error between the predicted and the observed trajectories of the centers. [unconfirmed] | "MSE loss", "vanilla loss" |
