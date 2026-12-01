---
type: decision
status: amended
updated: 2026-12-01
id: ADR-0002
sources:
  - "../plans/2026-12-01-contracts.md"
  - "../plans/2026-12-01-contracts-round-2.md"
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
- `AbstractVectorFieldModel` adds `vector_field(u)` and a `solver: SolverConfig`. It implements `jacobian` by differentiating the vector field, and `predict` by one `solve_ode` from the last context point. Its `context_length` is fixed at 1 and is not an argument of a constructor, because a vector-field model reads one point by construction.

True systems and vector-field models share the base class `AbstractVectorField`, with `dim` and an autonomous `vector_field(u)`. The state of a true system or a model is one array of shape `[dim]`. A field may take a pytree of arrays as its state instead, and then documents what its `dim` counts. The Jacobian of a vector field comes from `analysis.jacobian.jacobian(field, u)`, which differentiates `vector_field` by `jax.jacfwd`; no class carries a hand-written Jacobian (rule R10).

The module `continuous/solve.py` holds every solve. `SolverConfig` is one static record of the solver, the step size, the tolerances, the step bound and `throw`. `solve_ode(field, ts, u0, config)` is the one solve route and the only caller of diffrax. `solve_ode_batch(field, ts, u0s, config, *, batch_size)` maps it over initial states with `jax.lax.map`, and every batched solve of the package uses that function or `jax.lax.map` itself.

The variational equations are one vector field, `VariationalEquations(field, order)` in `continuous/variational.py`, at order 1 or 2. Its state is the pair `(center, displacements)` with one displacement per row, and its `dim` is the `dim` of the inner field. The losses solve it to evolve a neighborhood (ADR-0005), and the Lyapunov functions solve it at order 1 with identity displacements. The file is method core (rule R1).

A network is built outside the model and passed in: `build_mlp` and `build_neural_ode` in `models/build.py` take a PRNG key without a default (rule R12).

There is no rung for discrete-time models.

## Consequences

- Every prediction of a model uses the model's own `SolverConfig`. The explicit step bounds of the old loss classes are gone, and the bound of `neuralode.yaml` is 8192 (Joon, 2026-12-01).
- A solver setting or a diffrax argument is changed in one function. A solve with other needs, such as a tuple state or a batch, passes through `solve_ode` and does not call diffrax.
- The batch size of a batched solve changes its result in the last bits, since a vmapped solve and a single solve round differently. A caller that needs reproducible bits fixes the batch size (ADR-0003).
- The Lyapunov functions take a `SolverConfig`. Their results moved at rounding when `TangentODE` was replaced, and the chaotic dynamics amplify that difference over a long span: on Lorenz63 the exponents of `lyapunov_gr` agree with the old code to 1.3e-14 over a span of 5 and to 2.0e-09 over a span of 20.
- The hand-written Jacobians are oracles in `tests/oracles.py`, and a test compares each with the differentiated one.
- A term of a loss declares the rung it needs, and `Loss.check` raises before training when the model lacks it (ADR-0005).
- `dim` of a system with a fixed dimension is a static field with a default, because ty rejects a class variable that overrides an abstract field.
- Checkpoints written before the branch do not load: the constructor of `NeuralODE` takes a network and a `SolverConfig`.

## Alternatives rejected

- **One interface with an optional vector field.** Every loss would test for the capability at run time, which is the `hasattr` branch that the decision removes.
- **`predict(ts, u0)` from one initial state.** A model with a context of 15 points would need a second signature, and the target times would differ between models.
- **A rung for discrete-time models.** Nothing planned needs it; the recurrent models were deleted on the branch `prune-and-fold`.
- **Keep the hand-written Jacobians in the classes.** Two routes to one derivative can disagree without a test noticing.
- **`TangentODE` as a plain module with its own diffrax call.** *Superseded* on 2026-12-01: it was the variational equations at order 1, written a second time beside the losses' copy.
- **A flat state for the variational equations.** *Superseded* on 2026-12-01, within round 2: every caller packed the state before a solve and unpacked it after.
- **A `batched_vmap` of the project's own, or ott's.** `jax.lax.map` takes a batch size.

## History

- 2026-12-01, `contracts`: accepted. Joon settled the rungs, the three-argument `predict`, the single route to a Jacobian and the static `SolverConfig` in design rounds 2 and 3, and the key type of the builders and the step bound in his review of unit 3.
- 2026-12-01, `contracts`, round 2: amended after Joon's review of round 1. The solve functions moved to `continuous/solve.py` with `solve_ode_batch`, `context_length` was fixed on the vector-field rung, and `VariationalEquations` replaced `TangentODE` and the losses' private class (plan of round 2, decisions 10.1 and 10.3 to 10.6). Joon chose the pair state in the implementing session.
