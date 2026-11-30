---
type: decision
status: accepted
updated: 2026-12-01
id: ADR-0005
sources:
  - "../plans/2026-12-01-contracts.md"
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

A loss is `Loss(terms, default_weights, propagation, neighbor_rollout_length)`, and a method is a configuration of it.

- **One prediction per batch.** `rollout` builds a `Prediction` once: the centers, the neighbors evolved by the chosen propagation, the neighbors solved exactly when a term asks for them, and the model's Jacobians at the first states when a term asks for them. When the propagation is the exact neighbor solve, the two neighbor arrays are one array.
- **Terms.** A term is a pure function of the prediction and the batch that returns a scalar. It declares whether it needs neighbors, exactly solved neighbors or Jacobians, and which model rung it needs. The terms are `TrajectoryTerm`, `NeighborhoodTerm`, `UnconditionalRegularization`, `ConditionalRegularization` and `JacobianMatchingTerm`.
- **Weights.** `loss(model, batch, weights=None)` returns the total, which is the sum of weight times value over the terms, and the values by term name. The weights default to `default_weights` and can be passed at the call.
- **Propagation.** The way to evolve a neighborhood is one of three named functions with one signature: `second_order`, `first_order` and `exact`. It is chosen on the loss and not inside a discrepancy.
- **Discrepancies.** `NeighborhoodTerm` takes a neighborhood discrepancy, which receives the predicted and the observed neighbors and centers at one time. The kinds are `MMDDiscrepancy` and `PairedDisplacementDiscrepancy`.
- **The check.** `Loss.check(model, loader)` raises, naming the term, when the loader yields no neighbors that a term needs, or when the model lacks a rung that a term or the propagation needs. The training script calls it before training.

## Consequences

- The four method files target `Loss`, and the five old classes are deleted with `loss_functions.py` and `neighborhood/neighborhood.py`.
- The logged names are the term names: `trajectory`, `neighborhood`, `unconditional`, `conditional` and `jacobian_matching`, where the old classes logged `mse`, `loss_neighbors`, `mmd_1`, `mmd_2` and `jac_loss`.
- Any discrepancy combines with any propagation, which stage 2 of the experiments needs.
- The exact neighbors are solved once, which closes finding F9 for the exact propagation.
- The centers of a prediction with neighbors come out of the joint solve of the propagation for the neighbor rollout and are continued from its last state, as in the old classes. A center-only solve would differ at the solver's tolerance.
- The method core is `neighborhood/` and `losses/` (rule R1).

## Alternatives rejected

- **One class per method.** Each new combination of a discrepancy and a propagation would be a new class with a copy of the trajectory loss.
- **Terms that call the model.** Each term would solve the centers again, and two terms could disagree on the prediction.
- **Weights as fields only.** A schedule would have to rebuild the loss at every change.
- **The propagation inside the discrepancy.** The comparison of stage 2 would need one class per pair.
- **Keep goldens of the old losses.** They would pin behavior that the next branch changes; the transition check was reported once and not kept.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the terms, the shared prediction, the weights at the call and the separate propagation in design rounds 5 to 7 (plan, decisions 10.11 to 10.13).
