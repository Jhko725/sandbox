---
type: decision
status: accepted
updated: 2026-12-01
id: ADR-0002
sources:
  - "../plans/2026-12-01-contracts.md"
---

# ADR-0002: Three model rungs over one vector-field base class

## Context

### Motivation

- A model was one class, `AbstractDynamicsModel`, with `step` and a scanned `solve`, and `NeuralODE` overrode both. The losses called `model.solve` with solver arguments of their own, so one model was solved with three different step bounds (plan, items 2.1 and 2.5).
- The baseline planned for the branch `baselines`, JacobianODE, outputs a Jacobian and reads 15 context points, while a Neural ODE has a vector field and reads one point. A single interface built around a vector field would not admit it (plan, decision 10.1).
- True systems had `rhs(t, u, args)` and, for five of six, a hand-written `jacobian`. `analysis.jacobian.jacobian` chose between the hand-written method and automatic differentiation with a `hasattr` test, so a Jacobian had two routes (plan, item 1.5).

### Forces

- The submitted method must compute what it computed: unit 1 compared `solve_ode`, the Lyapunov exponents, the model solve and one Jacobian between the old and the new code.
- The trainer stays as it is until the branch `runner`, so the training script must run after every unit.
- No checkpoint written before the branch needs to load (Joon, 2026-11-30).

## Decision

A model is one of three rungs, and each rung adds one capability.

- `AbstractDynamicsModel` has `dim`, `context_length` and `predict(ts_context, context, ts_target)`, which returns the states at the target times.
- `AbstractJacobianModel` adds `jacobian(u)`.
- `AbstractVectorFieldModel` adds `vector_field(u)` and a `solver: SolverConfig`. It implements `jacobian` by differentiating the vector field, and `predict` by one `solve_ode` from the last context point.

True systems and vector-field models share the base class `AbstractVectorField`, with `dim` and an autonomous `vector_field(u)`. The Jacobian of a vector field comes from `analysis.jacobian.jacobian(field, u)`, which differentiates `vector_field` by `jax.jacfwd`; no class carries a hand-written Jacobian (rule R10). `SolverConfig` is one static record of the solver, the step size, the tolerances, the step bound and `throw`. `solve_ode(field, ts, u0, config)` is the one solve route. A network is built outside the model and passed in: `build_mlp` and `build_neural_ode` in `models/build.py` take a PRNG key without a default (rule R12).

There is no rung for discrete-time models.

## Consequences

- Every prediction of a model uses the model's own `SolverConfig`. The explicit step bounds of the old loss classes are gone, and the bound of `neuralode.yaml` is 8192 (Joon, 2026-12-01).
- The hand-written Jacobians are oracles in `tests/oracles.py`, and a test compares each with the differentiated one.
- A term of a loss declares the rung it needs, and `Loss.check` raises before training when the model lacks it (ADR-0005).
- `TangentODE` evolves a tuple state, so it is a plain module with a `vector_field(u)` and not an `AbstractVectorField`.
- `dim` of a system with a fixed dimension is a static field with a default, because ty rejects a class variable that overrides an abstract field.
- Checkpoints written before the branch do not load: the constructor of `NeuralODE` takes a network and a `SolverConfig`.

## Alternatives rejected

- **One interface with an optional vector field.** Every loss would test for the capability at run time, which is the `hasattr` branch that the decision removes.
- **`predict(ts, u0)` from one initial state.** A model with a context of 15 points would need a second signature, and the target times would differ between models.
- **A rung for discrete-time models.** Nothing planned needs it; the recurrent models were deleted on the branch `prune-and-fold`.
- **Keep the hand-written Jacobians in the classes.** Two routes to one derivative can disagree without a test noticing.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the rungs, the three-argument `predict`, the single route to a Jacobian and the static `SolverConfig` in design rounds 2 and 3, and the key type of the builders and the step bound in his review of unit 3.
