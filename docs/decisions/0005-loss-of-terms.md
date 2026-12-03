---
type: decision
status: amended
updated: 2026-12-03
id: ADR-0005
sources:
  - "../plans/2026-12-01-contracts.md"
  - "../plans/2026-12-01-contracts-round-2.md"
  - "../plans/2026-12-02-runner.md"
---

# ADR-0005: A loss is named weighted terms over one shared prediction

## Context

### Motivation

- Each method had its own loss class: `MSELoss`, `DySLIMLoss`, `JacobianMatchingMSE`, `NeighborhoodMSELoss` and `EfficientNeighborhoodMSELoss`. The trajectory loss was written four times.
- `NeighborhoodMSELoss` tied the way a neighborhood is evolved to the MMD discrepancy through one argument, `taylor_order`. The experiments of stage 2 compare kinds of discrepancy and ways to evolve a neighborhood independently.
- The efficient class solved each neighbor twice when the neighbors were evolved exactly (finding F9).
- The trainer of the branch `runner` passes loss weights from a schedule, so a weight cannot be a constant inside a class.

### Forces

- Every method must compute what its old class computed. A transition check on one fixed batch compared each old class with its configuration before the old classes were deleted, to a relative 1e-10.
- A method that needs neighbors, or a model with a Jacobian, must fail before training and not inside a traced step.
- The method core is Joon's (rule R1), so the rearrangement moves his code and adds as little as possible.

## Decision

A loss is `Loss(terms, default_weights, evolution, neighbor_rollout_steps)`, and a method is a configuration of it.

- **One prediction per batch.** `rollout` builds a `Prediction` once: the centers, the neighbors evolved by the chosen method of neighborhood evolution, the neighbors solved exactly when a term asks for them, and the model's Jacobians at the first states when a term asks for them. Under the exact neighbor solve, the two neighbor arrays are one array.
- **Terms.** A term is a pure function of the prediction and the batch that returns a scalar. `AbstractTerm` gives the needs of a term on the predicted centers: no neighbors, no exactly solved neighbors, no Jacobians, and any model. A term overrides only what differs. `num_averaged(batch)` returns the number of items that the term's mean runs over, which `Evaluator` uses as the weight of a batch. The terms are `TrajectoryTerm`, `NeighborhoodTerm`, `UnconditionalRegularization`, `ConditionalRegularization` and `JacobianMatchingTerm(system)`, which takes the true system and computes its target by `analysis.jacobian.jacobian`.
- **The trajectory term with neighbors.** `TrajectoryTerm(include_neighbors=True)` averages each one's own mean squared error over the centers and the neighbors of the valid centers. The neighbors of a center that is not valid are copies of the center, which a batch holds to keep its shape, and they do not count.
- **Rollouts in steps.** A rollout is counted in steps forward in time. `neighbor_rollout_steps` is the number of steps over which neighbors are evolved, so a neighbor's segment has one point more, and `Loss` raises when it is below 1.
- **Means over time.** Every mean over time leaves out the initial step, where the prediction equals the data: in `TrajectoryTerm`, with and without neighbors, in `NeighborhoodTerm`, and in the two DySLIM terms. `JacobianMatchingTerm` has no time axis.
- **Weights.** `loss(model, batch, weights=None)` returns the total, which is the sum of weight times value over the terms, and the values by term name. The weights default to `default_weights` and can be passed at the call.
- **Neighborhood evolution.** `evolve_neighborhood(model, ts, center0, neighbors0, *, method)` advances a center and its neighbors over the neighbor rollout. It dispatches in its body on the method name: `"second_order"` and `"first_order"` solve the variational equations (ADR-0002), and `"exact"` is the exact neighbor solve. Another name raises. `evolution_required_model_type(method)` gives the model class that a method needs, and both `evolve_neighborhood` and `Loss.check` read it, so that class is stated once. The method is chosen on the loss and not inside a discrepancy.
- **Discrepancies.** `NeighborhoodTerm` takes a neighborhood discrepancy, which receives the predicted and the observed neighbors and centers at one time. The kinds are `MMDDiscrepancy` and `PairedDisplacementDiscrepancy`.
- **The check.** `Loss.check(model, data)` takes a `SegmentData` and raises, naming the term, when the data hold no neighbors that a term needs, or when the model lacks a rung that a term or the evolution method needs. The evolution method's need is reported once for the loss. `Experiment.from_config` calls it for the training and the validation data before training.

## Consequences

- The method files target `Loss` with the key `evolution`, and the five old classes are deleted with `loss_functions.py` and `neighborhood/neighborhood.py`.
- The logged names are the term names: `trajectory`, `neighborhood`, `unconditional`, `conditional` and `jacobian_matching`, where the old classes logged `mse`, `loss_neighbors`, `mmd_1`, `mmd_2` and `jac_loss`.
- Any discrepancy combines with any method of neighborhood evolution, which stage 2 of the experiments needs.
- The exact neighbors are solved once, which closes finding F9 for the method `exact`.
- The centers of a prediction with neighbors come out of the joint solve of the neighborhood for the neighbor rollout and are continued from its last state, as in the old classes. A center-only solve would differ at the solver's tolerance.
- A Jacobian matching term whose targets are estimated from neighbors has no interface yet. It gets one when it is built.
- The value of the efficient method's trajectory term differs from the submission's on a batch with a center that is not valid, and equals it otherwise.
- Leaving out the initial step multiplies each time-averaged term by the number of points over the number of steps. The method file `neighborhood.yaml`, which Round 2 of `runner` deleted, had the only rollouts of two lengths: for the `neighborhood` method the trajectory term has 10 steps and the neighborhood term 4, so the factors are 11/10 and 5/4, and the neighborhood term gains about 14% against the trajectory term at the same weight. For the other three methods every term is scaled alike. Joon accepted the shift on 2026-12-02, and the weights are unchanged.
- The method core is `neighborhood/`, `losses/` and `continuous/variational.py` (rule R1).

## Alternatives rejected

- **One class per method.** Each new combination of a discrepancy and a way to evolve a neighborhood would be a new class with a copy of the trajectory loss.
- **Terms that call the model.** Each term would solve the centers again, and two terms could disagree on the prediction.
- **Weights as fields only.** A schedule would have to rebuild the loss at every change.
- **The evolution of the neighborhood inside the discrepancy.** The comparison of stage 2 would need one class per pair.
- **Keep goldens of the old losses.** They would pin behavior that the next branch changes; the transition check was reported once and not kept.
- **Means over time that include the initial step.** *Superseded* on 2026-12-02: the submitted losses averaged over every time of a segment, which added a zero to every mean (finding F15).
- **Rollouts counted in points.** *Superseded* on 2026-12-02: `neighbor_rollout_length` counted the times of a neighbor's segment, while the glossary and the paper count steps.
- **Three named functions and a registry of them.** *Superseded* on 2026-12-01: `second_order`, `first_order` and `exact` were three wrappers around one solve, looked up through `PROPAGATIONS`. The word "propagation" was the first plan's and was never agreed; the glossary's term is neighborhood evolution.
- **A target provider for the Jacobian matching term.** *Superseded* on 2026-12-01: `true_system_targets` was a helper with one use.
- **A base class for terms on the centers.** *Superseded* on 2026-12-01: such a term is the usual form of a loss, so its needs are the defaults of `AbstractTerm`.
- **A trajectory term that counts the neighbors of every center.** *Superseded* on 2026-12-03: the submission averaged over the copies of an invalid center too, so such a center counted once for each copy.
- **A test of the term's class in the evaluator.** Two terms average over something other than the centers, and each test would restate a term's mean outside it.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the terms, the shared prediction, the weights at the call and the separate evolution of the neighborhood in design rounds 5 to 7 (plan, decisions 10.11 to 10.13).
- 2026-12-01, `contracts`, round 2: amended after Joon's review of round 1. The evolution of a neighborhood became one function that dispatches on a name, `AbstractTerm` gained concrete defaults, and `JacobianMatchingTerm` takes the true system (plan of round 2, decisions 10.7 to 10.9).
- 2026-12-02, `contracts`, round 3: amended after Joon's review of round 2. `_model_requirement` became the public `required_model_class`, and `evolve_neighborhood` checks its model against it. Joon considered a strategy class for each method and left it until a fourth method asks for one.
- 2026-12-02, `runner`: amended on Joon's decisions of 2026-12-02. The rollout is counted in steps, with `neighbor_rollout_steps` in place of `neighbor_rollout_length`; every mean over time leaves out the initial step; `Loss.check` takes a `SegmentData` (plan of `runner`, decisions 10.14 and 10.17).
- 2026-12-03, `runner`, round 2: amended on Joon's decisions of 2026-12-03. The trajectory term with neighbors leaves out the neighbors of invalid centers; `AbstractTerm.num_averaged` states the size of a term's mean; `Loss.check` reports the evolution method's model class once; `required_model_class` became `evolution_required_model_type`; the method file `neighborhood.yaml` is deleted ([`changes/2026-12-02-runner.md`](../changes/2026-12-02-runner.md), *Design*, Round 2).
