---
type: index
status: current
updated: 2026-12-03
---

# Documentation index

Start here and read only what the task needs. Every document under `docs/` is listed
below with its status, one section per document type. The form of each type, the
frontmatter every document opens with and what its status means are in
[`document-conventions.md`](document-conventions.md).

## Read first

| Document | Type | Status | What it answers |
|---|---|---|---|
| [`architecture.md`](architecture.md) | architecture | current | the module map, the method core and the data flow of a training run and of an evaluation |
| [`roadmap.md`](roadmap.md) | roadmap | current | the single current plan, branch by branch, with the Done ledger |
| [`glossary.md`](glossary.md) | glossary | current | the one name, symbol and code name of every quantity of the method |
| [`coding-standards.md`](coding-standards.md) | reference | current | the tiers, the scope, rules R1 to R12, the containers, the checks, and the deliberate exceptions |
| [`document-conventions.md`](document-conventions.md) | reference | current | what each type of document is for, the form it takes, and the checks |
| [`references.md`](references.md) | reference | current | the bibliography, generated from `references.bib` |

## Findings and verification

| Document | Type | Status | What it answers |
|---|---|---|---|
| [`findings.md`](findings.md) | findings | current | what was discovered that bears on a reported result |
| [`verification.md`](verification.md) | verification | current | which test and oracle carry each numerical claim |

## Design documents (`design/`)

| Document | Kind | Status | What it answers |
|---|---|---|---|
| [`design/kl-divergence.md`](design/kl-divergence.md) | method | tentative | how the KL divergence of dysts between two samples of states is estimated in JAX, with a key and log-domain densities |

## Decision records (`decisions/`)

### In force

| ADR | Status | Decision |
|---|---|---|
| [`0001`](decisions/0001-package-layout.md) | accepted | one package, `neighborwatch`, under `src/`; the subpackage names of the three workspace packages are kept |
| [`0002`](decisions/0002-model-contract.md) | amended | three model rungs over one vector-field base class; prediction from a context; one route to a Jacobian; one solve module with a static `SolverConfig`; the variational equations as a vector field |
| [`0003`](decisions/0003-dataset-identity.md) | amended | the dataset as the file with a content hash, and a view that owns the trajectory count, the standardization and the noise; the file records the settings of its Lyapunov spectrum |
| [`0004`](decisions/0004-neighbor-table.md) | amended | neighbor selection into a fixed-shape table that saves and loads itself, cached under a key of its inputs and, under `annulus`, of the PRNG key; one loader and one batch record |
| [`0005`](decisions/0005-loss-of-terms.md) | amended | a loss is named weighted terms over one shared prediction; the neighborhood evolution is chosen apart from the discrepancy; rollouts in steps, and means over time without the initial step |
| [`0006`](decisions/0006-trainer-run-experiment.md) | amended | the trainer, the run directory and the experiment layer of `deep_isochron`; the data as an argument of the step; validation on fixed segments; one run seed; the cost record of a run |
| [`0007`](decisions/0007-evaluation.md) | accepted | ten metrics under one contract over shared rollouts, against the clean test view in the training coordinates; a metric that a model cannot supply is skipped; one `evaluation.nc` per run |

### Superseded

None yet.

## Guides (`guides/`)

None yet.

## Change documents (`changes/`)

| Branch | Document | Status |
|---|---|---|
| `conventions` | [`2026-11-30-conventions.md`](changes/2026-11-30-conventions.md) | merged |
| `prune-and-fold` | [`2026-11-30-prune-and-fold.md`](changes/2026-11-30-prune-and-fold.md) | merged |
| `contracts` | [`2026-12-01-contracts.md`](changes/2026-12-01-contracts.md) | merged |
| `runner` | [`2026-12-02-runner.md`](changes/2026-12-02-runner.md) | merged |
| `evaluation` | [`2026-12-03-evaluation.md`](changes/2026-12-03-evaluation.md) | landed |

## Plans (`plans/`)

| Branch | Document | Status | What it plans |
|---|---|---|---|
| `conventions`, `prune-and-fold` | [`2026-11-30-conventions.md`](plans/2026-11-30-conventions.md) | executed | the conventions of UniversalForceReconstruction, then the deletions and the fold into `neighborwatch` |
| `contracts` | [`2026-12-01-contracts.md`](plans/2026-12-01-contracts.md) | executed | one model interface, one dataset identity, one neighbor table and one way to compose a loss |
| `contracts`, round 2 | [`2026-12-01-contracts-round-2.md`](plans/2026-12-01-contracts-round-2.md) | executed | Joon's review of round 1: one solve route, the variational equations as a vector field, the dataset as the raw file with a view, a simpler neighbor selection and loss interface |
| `runner` | [`2026-12-02-runner.md`](plans/2026-12-02-runner.md) | executed | the trainer, the run object and the experiment layer of `deep_isochron`, a loader that hands batches to the trainer, the rollout counted in steps, and `scripts/train.py` |
| `evaluation` | [`2026-12-03-evaluation.md`](plans/2026-12-03-evaluation.md) | executed | ten metrics under one contract, one evaluation file per run, one table over runs and seeds, and the cost record of a run |

## Paper records (`papers/`)

| Document | Status | What it answers |
|---|---|---|
| [`papers/watch-your-neighbors.md`](papers/watch-your-neighbors.md) | current | what produces each figure of *Watch Your Neighbors*, and where the draft and the code disagree |

## Experiment reports (`experiments/`)

None yet.

## Dataset records (`datasets/`)

| Document | Status | What it answers |
|---|---|---|
| [`datasets/lorenz63.md`](datasets/lorenz63.md) | current | how the Lorenz63 files of the training configuration were generated, and how training standardizes and noises them |
