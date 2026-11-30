---
type: plan
status: executed
updated: 2026-11-30
sources:
  - "Project document claude/conventions-and-fold-handoff-2026-11-30.md"
---

# Handoff: `conventions`, then `prune-and-fold`

## 1. Header

**Goal.** Give the repository behind *Watch Your Neighbors* the working conventions of UniversalForceReconstruction, then delete the code that the paper no longer needs and fold the three packages into one package, `neighborwatch`, without changing what the remaining code computes.

Implement with `orchestrate-implementation`.

- **Date:** 2026-11-30. First revision.
- **Design settled by:** Joon, in the planning chat of 2026-11-30 in the Project "Local neighborhood-based method for training neural ordinary differential equations on chaotic time series data". Section 2 lists what the writer assumed without his decision.
- **Repository:** `Jhko725/sandbox`. Joon renames it to `neighborwatch` on GitHub; the old address keeps redirecting.
- **Branches:** `conventions`, created from `master` at `3b12b0d`. Then `prune-and-fold`, created from `master` after Joon has merged `conventions`.
- **Line numbers** refer to `3b12b0d`. Confirm each by grep before editing.
- **Reference repository,** read-only: `Jhko725/UniversalForceReconstruction` at `b80a341`, called "the reference" below. Every path given as `reference:<path>` is a path in it.
- **Second source,** read-only: the unmerged branch `origin/docs-conventions` at `5b78193`. Its formats are superseded. Its content is carried over where a unit says so.
- **The run is attended at one point.** It stops after the documents of `conventions`, and continues with `prune-and-fold` only after Joon's merge (section 9).
- A reason that this document does not give is a gap in this document. Do not fill it silently; follow section 9.

## 2. Out of scope and assumptions

### Out of scope

- The contracts for neighbor selection and caching, for loss terms, and for evaluation. They get their own design round and a second handoff.
- Merging `NeighborhoodMSELoss` and `EfficientNeighborhoodMSELoss`, and any change to what a loss, a loader or a trainer computes.
- Regression goldens from the submission checkpoints. Joon decided against them on 2026-11-30: they would pin behavior that the next branches change on purpose, and retraining is cheap.
- Every notebook's content. Two notebooks move (unit 1); no cell is edited, no output is cleared, and `nbstripout` is not added (assumption A1).
- `misc.py`, `scripts/analysis_lyapunov.py` and `scripts/analysis_sinkhorn.py` beyond the import renames of unit 7. The evaluation contract replaces them.
- `preprocessing.py`, `continuous/fitzhugh.py`, `Chen99` and `notebooks/isochrons/`. Nothing decided their fate; unit 8 names them in *Open issues*.
- New experiments, new systems, new losses, and the paper's text.
- Documents of the types experiment, dataset and design. The conventions define them; their first documents belong to later branches.

### Assumptions

Joon decided the items marked *decided*. The rest are the writer's, and each is recorded with an `[unconfirmed]` marker where the documents state it.

- **A1. Notebooks are not updated to the new package name.** *Not confirmed.* After unit 7, 31 notebooks import names that no longer exist. The tag `iclr2027-submission` keeps the state in which they ran. A notebook is updated when its evaluation is rebuilt, or when Joon asks.
- **A2. The rules are renumbered for this repository** (section 5). *Not confirmed.* The reference's R1, R5 and R9 concern units and dimensions, which this repository does not have.
- **A3. Four adaptations of the document conventions.** *Not confirmed.* The type `format` is dropped. A dataset record's headings are `1. Origin`, `2. System and noise`, `3. Files`, `4. Preprocessing`, `5. Known problems`. The glossary has no *Dimension* column. A design document has no **Units** line.
- **A4. The package layout after the fold** is the mapping of unit 7. *Not confirmed.* It keeps every subpackage name, so that the fold is a move and not a redesign.
- **A5. Three functions of `io.py` are deleted with the agreed list:** `save_model`, `save_model_eqx`, `load_model_eqx`. *Not confirmed.* No Python file and no notebook reads them at `3b12b0d`.
- **A6. The clean scope starts as `tests`, `scripts/checks` and `scripts/docs`.** *Not confirmed.* No existing module of the package is in it. A module joins in the branch that rewrites it.
- **A7. The implementing session regenerates and commits `uv.lock`** in each unit that changes a dependency.
- **A8. Delete by default, with no `legacy/` directory.** *Decided.* Code outside the clean scope is deleted or rewritten by a later branch, never archived in the tree.
- **A9. The change document and the diff enforce the method-core boundary.** *Decided.* No hook blocks an edit of the method core.
- **A10. `docs-conventions` is dropped unmerged** once unit 3 has carried its content over. *Decided.* Joon deletes the branch.

## 3. What the implementing session does

| # | Unit | Branch | Who |
|---|---|---|---|
| 0 | Create the branch, push the tag, commit this handoff, confirm section 4 | `conventions` | Orchestrator, inline |
| 1 | Hygiene: remove the empty package, make CUDA optional, move two notebooks | `conventions` | Subagent, `sonnet` |
| 2 | Task runner, hooks, check scripts, test configuration, CI | `conventions` | Subagent, `opus` |
| 3 | Claude configuration and the `docs/` tree | `conventions` | Subagent, `opus` |
| 4 | Documents of `conventions`; stop for Joon | `conventions` | Orchestrator |
| 5 | Record the loss histories before any deletion | `prune-and-fold` | Orchestrator, inline |
| 6 | Delete the agreed code | `prune-and-fold` | Subagent, `opus` |
| 7 | Fold the three packages into `neighborwatch` | `prune-and-fold` | Subagent, `sonnet` |
| 8 | Documents of `prune-and-fold`; stop for Joon | `prune-and-fold` | Orchestrator |

Units 1 to 3 run before `.claude/agents/implementer.md` exists here. Their briefs carry the boundary and the stop rule of `reference:.claude/agents/implementer.md` directly.

## 4. Before anything

- **Push access.** Attach `Jhko725/sandbox` with push access. The planning session was granted it on 2026-11-30 and did not push.
- **Save this handoff to disk** from the Project copy `claude/conventions-and-fold-handoff-2026-11-30.md`. Unit 0 commits it verbatim as `docs/plans/2026-11-30-conventions.md`, under a frontmatter block with `type: plan`, `status: planned` and a `sources` item naming the Project path.
- **Clone both repositories.** Clone the reference at `b80a341`. In `sandbox`, fetch `master` and `docs-conventions`.
- **Environment of a cloud session.** Two cores and 7 GB of memory. Set `JAX_PLATFORMS=cpu`. `uv` is present; `just` is absent until unit 2 adds it to the `dev` group.
- **`uv sync` gives no CPU environment until unit 1.** `jax[cuda12]` is a hard dependency at `pyproject.toml:22`, `packages/dynamical_systems/pyproject.toml:14` and `packages/dynamics_discovery/pyproject.toml:12`.
- **Skills for subagents:** `code-conventions` and `clear-prose`.
- **At `3b12b0d` the repository has** no `CLAUDE.md`, no `docs/`, no `justfile`, no `tests/` directory at the root, and an empty `README.md`. Its one test is `packages/dynamical_systems/tests/test_metrics_statistical.py`.
- **The method core** is `dynamics_discovery/neighborhood/`, `dynamics_discovery/loss_functions.py` and `dynamics_discovery/pushforward.py`. Joon writes it. This handoff asks for four kinds of edit there, each agreed with him: the lint repairs of unit 2 item 9, and the deletions of unit 6 items 1, 2, 3 and 6. Any other change to these files is a stop.

## 5. Rule text

These rules are not yet written in this repository. Briefs carry them verbatim. The source of each is `reference:docs/coding-standards.md` § Rules, with the reference's number in parentheses.

- **R1. The method core is Joon's.** Claude writes infrastructure: packaging and tooling, tests, data generation and loading, evaluation and analysis scripts, figures from recorded results, and documents. Joon writes `neighborhood/`, `loss_functions.py` and `pushforward.py`, and every claim of the paper. Claude reviews the method core, and refactors it only after Joon has a working prototype, in a branch that Joon reviews file by file. A commit by Claude that touches the method core says so in the change document's *Design*. Conclusions in `docs/findings.md` and in experiment reports are Joon's, or are marked `[unconfirmed]`. (From `CLAUDE.md` at `5b78193`, § AI use.)
- **R2. Containers.** A value that a JAX transform sees is an `eqx.Module`. A value that stays out of tracing is a frozen `@dataclass` holding NumPy or Python values, never a `jax.Array`. A static field never holds an array. (R2)
- **R3. Nothing JAX-related runs at import or at construction.** (R3)
- **R4. float64 throughout.** Library drivers raise when `jax_enable_x64` is off; notebooks and scripts enable it at the top. (R4)
- **R5. Copied files name their source.** A file copied from a reference repository opens with one comment line giving the repository, the path, and the commit. (R6)
- **R6. The strict checks apply to listed clean paths.** The list is `clean` under `[tool.neighborwatch]` of `pyproject.toml`. A module joins the list in the branch that rewrites it and never leaves. There is no `legacy/` directory: code outside the list is deleted or rewritten by a later branch. (R7, with decision A8)
- **R7. American English** in code, identifiers, docstrings, and documents. (R8)
- **R8. A check reads; a test executes.** A check script reads text or syntax and never imports the package. A test executes the package. (R10)
- **R9. A test pins a property of our code that could be wrong.** It never pins the behavior of JAX, diffrax, or NumPy. A formula is not tested against a second copy of the same formula. (R11)

## 6. Units

### Unit 0 — Branch, tag, plan

**Who.** Orchestrator, inline.

1. Create `conventions` from `master` at `3b12b0d`.
2. Create the tag `iclr2027-submission` at `3b12b0d` and push it. `git ls-remote --tags origin` printed nothing on 2026-11-30.
3. Commit this handoff as `docs/plans/2026-11-30-conventions.md` (section 4).

**Evidence.** `git ls-remote --tags origin` prints one line ending in `refs/tags/iclr2027-submission`.

### Unit 1 — Hygiene

**Goal.** Make `uv sync` give a CPU environment and remove what is empty, with no change to any module that computes.

**Model.** `sonnet`.

**May change.** `pyproject.toml`, `packages/*/pyproject.toml`, `packages/lyapunov/**` (delete), `packages/dynamics_discovery/src/dynamics_discovery/__init__.py`, `packages/matplotlib_utils/src/matplotlib_utils/__init__.py`, `uv.lock`, and the two notebooks of item 4 by `git mv` only. **Must not change:** any other file under `packages/*/src/`, any notebook's content.

**Items.**

1. Delete `packages/lyapunov/`. Remove `"lyapunov"` from the dependencies (`pyproject.toml:24`) and from `[tool.uv.sources]` (`pyproject.toml:43`). No Python file and no notebook imports it.
2. Change `jax[cuda12]` to `jax` at the three places of section 4. Add `[project.optional-dependencies] cuda = ["jax[cuda12]>=0.7"]` to the root `pyproject.toml`.
3. Delete the `[project.scripts]` table of `packages/dynamics_discovery/pyproject.toml:15-16` and the function `main` that it names (`dynamics_discovery/__init__.py`). Delete `hello` from `matplotlib_utils/__init__.py`. Both files become empty.
4. Move `prototype.ipynb` and `neuralode_lyapunov.ipynb` from the root to `notebooks/prototyping/` with `git mv`.
5. Regenerate `uv.lock`.

**Evidence.**

- `JAX_PLATFORMS=cpu uv sync` exits 0, and `uv run python -c "import dynamical_systems, dynamics_discovery, matplotlib_utils"` prints nothing.
- `grep -rn "cuda12" pyproject.toml packages` prints one line, the optional extra.
- `ls *.ipynb` fails with "No such file".
- `git diff --stat -M 3b12b0d -- '*.ipynb'` shows two renames with no changed line.

**Decisions.** A7. `nbstripout` is not added (A1): the notebook outputs are the only rendering of several of the paper's tables.

### Unit 2 — Task runner, hooks, checks, test configuration, CI

**Goal.** Make `just check` and `just test` exist and pass on the repository as it stands after unit 1.

**Model.** `opus`. The copies are mechanical; adapting each check's scope needs judgment.

**May change.** `justfile`, `prek.toml`, `scripts/checks/**`, `scripts/docs/**`, `pyproject.toml` (tool sections and the `dev` group), `uv.lock`, `tests/**`, `.github/workflows/ci.yml`, `.gitignore`, and the files named in item 9. **Must not change:** any other file under `packages/`.

**Items.**

1. `justfile`, copied from `reference:justfile` under R5. The `clean` expression (`reference:justfile:9`) reads `["tool"]["neighborwatch"]["clean"]`.
2. `prek.toml`, copied from `reference:prek.toml`. The top-level `exclude` becomes `"^(notebooks/|data/|results/|figures/)"`. The hook `check-archive` (`reference:prek.toml:48`) is not carried over. The `files` pattern of `check-docs` (`:46`) names `src/` and `packages/`.
3. Copy into `scripts/checks/`, each under R5: `check_changes.py`, `check_containers.py`, `check_dependencies.py`, `check_docs.py`, `check_docstrings.py`, `check_md_math.py`, `check_references.py`, `check_spelling.py`, `markdown.py`. Copy `scripts/docs/generate_references.py`. Do not copy `check_archive.py`.
4. Adapt the copies at these places, and at no other:
   - `check_dependencies.py:34` (`PACKAGE`) and `:37` (`UNIT_LIBRARIES`): the package is `neighborwatch`; delete rule 2, the unit-library rule, with its constant and its message at `:152`. Until unit 7 the declared-package rule also reads `packages/*/pyproject.toml` and `packages/*/src`.
   - `check_containers.py:41` and `:51`: read `[tool.neighborwatch]`; delete the `NamedTuple` rule with `NAMED_TUPLE_BANNED` and its message at `:134`.
   - `check_docstrings.py:47` and `tests/conftest.py:45`: read `[tool.neighborwatch]`.
   - `check_references.py:67`: the package path is `src/neighborwatch`; a path that does not exist is skipped.
   - `check_docs.py:63` (`PACKAGE`): `src/neighborwatch`. The rule that every package directory appears in `docs/architecture.md` passes while that directory does not exist. `STATUSES` (`:64`) and `REQUIRED_HEADINGS` (`:83`) follow assumption A3: no `format` type, the dataset headings of A3.
   - `check_spelling.py:81`: delete the `dissertation` entry.
   - `generate_references.py:54`: the page names `neighborwatch`.
5. `pyproject.toml` tool sections from `reference:pyproject.toml:38-125`: `[tool.neighborwatch] clean = ["tests", "scripts/checks", "scripts/docs"]` (A6); the ruff `select` and the banned `dataclasses.replace`; `extend-exclude = ["notebooks"]`; the per-file-ignores pattern exempts everything outside the clean scope from `D` and from `C901`; the pytest, `ty` and `codespell` sections, with the `codespell` skip list naming `docs/changes`, `docs/plans`, `notebooks` and `data`. `testpaths = ["tests"]`.
6. `dev` group as `reference:pyproject.toml:127-140`, without `pint`.
7. `tests/conftest.py` from `reference:tests/conftest.py`. `tests/helpers.py` with an empty `TOL` table and its header comment; it imports nothing from the package. `tests/test_imports.py` imports every module of `dynamical_systems`, `dynamics_discovery` and `matplotlib_utils`; unit 7 rewrites it for one package.
8. `.github/workflows/ci.yml` from `reference:.github/workflows/ci.yml`. `.gitignore` gains `.hypothesis/` and `.ruff_cache/`.
9. Make ruff pass on the existing code. `uvx ruff@0.16.9 check` with the `select` of item 5 printed these 11 findings at `3b12b0d`, and `ruff format --check` printed "71 files already formatted". Each repair changes no behavior:
   - `dynamics_discovery/neighborhood/neighborhood.py:21-30`: four names are imported twice (F811). Keep the relative imports of lines 28 to 33, add `IntScalarLike` to line 28, and delete lines 21 to 26.
   - `neighborhood.py:455`, `loss_functions.py:223` and `:272`, `scripts/analysis_sinkhorn.py:33`: an assigned variable is never used (F841). Delete the assignment; none has a side effect.
   - `dynamics_discovery/io.py:58` and `scripts/training/train_baselines.py:19`: a line is too long (E501). Wrap it.
   - `dynamical_systems/metrics/__init__.py:9`: `root_mean_square_error` is imported under another name (F401). Add `# noqa: F401` with the reason that notebooks import the alias.

**Evidence.**

- `uv run just check` exits 0. No document exists yet, so the document checks pass on an empty set; unit 3 exercises them.
- `uv run just test dev` ends in `1 passed`.
- For each check script, plant one violation in a scratch copy, run the check the way `prek` runs it, confirm that it fails, and restore the copy. Report each planted violation and the tail of the failure.
- `grep -rn "universalforcereconstruction\|dissertation\|unxt\|astropy" justfile prek.toml scripts tests pyproject.toml` prints only the R5 source lines.

**Decisions.** A6, R5, R6. `C901` is limited to the clean scope because `matplotlib_utils/plots/_scatterplot.py:8` scores 11, and rewriting a plotting function is not this branch's work. Item 9 touches two method-core files; unit 4 records each line in *Design* (R1). This unit copies about 2,800 lines; review them as a diff against the sources.

### Unit 3 — Claude configuration and the `docs/` tree

**Goal.** Give a session in this repository its protocol, its agent, its guards, and the documents that the checks expect.

**Model.** `opus`.

**May change.** `CLAUDE.md`, `.claude/**`, `docs/**`, `README.md`, `tests/test_docs.py`. **Must not change:** `packages/`, `scripts/`.

**Items.**

1. `CLAUDE.md`, under 100 lines, modeled on `reference:CLAUDE.md`: the start-of-session reads, the duties during and at the end of a session, the one rule of the code, and the repository facts. The one rule is R1. The repository facts come from section 4 and from `CLAUDE.md` at `5b78193` § Repository facts, without its lines on regression goldens, on `nbstripout` and on refused pushes.
2. `.claude/rules/working-rules.md` and `.claude/rules/python.md`, copied from the reference with this repository's names. `.claude/rules/notebooks.md`, scoped to `notebooks/**`: the notebooks are Joon's records; Claude does not restructure them and never clears an output; assumption A1 stands until Joon lifts it.
3. `.claude/agents/implementer.md` from the reference. Its boundary names no archive; it forbids editing a notebook, and it forbids editing the method core unless the brief names the lines.
4. `.claude/hooks/block_history_rewrite.py` and `block_push.py`, copied under R5. `.claude/settings.json` registers the first for `Bash`. No hook blocks a path (A9).
5. `docs/document-conventions.md`: the text of `reference:docs/document-conventions.md` with this repository's names and the four adaptations of A3. The table *What goes where* loses the row `formats/`.
6. `docs/coding-standards.md`, modeled on the reference's: the tiers, the scope of A6, rules R1 to R9 of section 5, the container rule without the `system/` clause, the check table as unit 2 left it, and *Deliberate exceptions* (the notebooks; `docs/changes/` and `docs/plans/`).
7. `docs/architecture.md`: the module map of `docs/architecture.md` at `5b78193`, corrected for unit 1, with the method core marked.
8. `docs/roadmap.md`: the branches `conventions` and `prune-and-fold` with their units, then the later work in this order: the contracts (a design round, then a second handoff); loss and propagator ablations, with strong Vanilla baselines; the validity map over dimension and dataset size; the JacobianODE comparison; applications of the Jacobian; the venue decision between ICML and *Chaos*. Each later item is one line and carries `[unconfirmed]`.
9. `docs/findings.md`: rows F1 to F4 of `docs/findings.md` at `5b78193`, then the rows of the table below, each `[unconfirmed]` and open.
10. `docs/papers/watch-your-neighbors.md`: *Identity* (the ICLR 2027 submission, withdrawn on 2026-11-13; tag `iclr2027-submission`); *Figures* from the rows of `docs/paper-map.md` at `5b78193`, each in state `planned`; *Open differences* with the six rows of the table below marked "paper"; one sentence in each remaining section.
11. `docs/index.md`, `docs/glossary.md`, `docs/verification.md`, `docs/references.bib` and the generated `docs/references.md`. The glossary has a row for each of: center, neighbor, displacement, annulus, inner radius, outer radius, neighborhood, propagator, discrepancy, trajectory term. Each row carries `[unconfirmed]`. `references.bib` holds the works that the other documents cite.
12. `docs/changes/2026-11-30-conventions.md`, status `in-progress`, with round 1 of *Review notes* covering units 1 to 3. Its `sources` names the plan.
13. `tests/test_docs.py` from the reference, without the glossary-dimension test.
14. `README.md`: what the repository is, `uv sync`, `uv run just --list`, `uv run just setup`.

**Findings and differences that items 9 and 10 record.** The planning session read each at `3b12b0d`.

| # | Statement | Evidence | Goes to |
|---|---|---|---|
| F5 | The neighborhood loss is a V-statistic MMD, which averages the full kernel matrices with their diagonals. The paper's Eq. 8 writes the unbiased estimator. | `dynamical_systems/metrics/measure_distances.py:55` | findings; paper |
| F6 | Validation data are loaded without noise. Appendix C says that checkpoint selection used noisy validation data. | `scripts/training/train_baselines.py:26-28` | findings; paper |
| F7 | The neighbor cache is keyed by dataset name only, the train and validation loaders are built from one partial, and nothing calls `save_loader_cache`. | `scripts/training/configs/method/efficient_neighborhood.yaml:26`; `train_baselines.py:30-32`; `neighborhood.py:157` | findings |
| F8 | No Theiler window: points of the same trajectory beyond the inner radius count as neighbors. | `neighborhood.py:147-155` | findings |
| F9 | The efficient loss integrates each neighbor twice, once in the Taylor system and once exactly. Appendix H counts the first only. | `neighborhood.py:465-472` | findings; paper |
| F10 | A batch has `batch_size // num_neighbors` centers with `num_neighbors - 1` neighbors each. The paper writes B = B′(K+1). | `neighborhood.py:108-111` | paper |
| F11 | Appendix B.2 labels the Lorenz63 parameters (ρ, σ, β) = (10, 8/3, 28), which is the order (σ, β, ρ). | reviewer maHS, ICLR 2027 | paper |
| F12 | Eq. 15 squares the norm in a root-mean-square error. | reviewer maHS, ICLR 2027 | paper |

**Evidence.**

- `uv run just check` exits 0, with the document checks now finding documents.
- `uv run just test dev tests/test_docs.py` passes. With one heading removed from a scratch copy of the conventions it fails.
- `uv run just pending` prints the markers of items 8, 9 and 11 and of assumptions A1 to A6, and nothing else.
- With the hook active, an attempted `git commit --amend` on a pushed commit is blocked. Report the refusal.
- `wc -l CLAUDE.md` prints fewer than 100.

**Decisions.** A1, A2, A3, A9, A10, R1. The paper record replaces `paper-map.md`, and `verification.md` replaces `metrics.md`, because Joon chose the reference's forms on 2026-11-30. ADR-0001 of `5b78193` (test tiers and goldens) is not carried over. ADR-0002 (experiments are documents) is not carried over as an ADR, because `docs/document-conventions.md` now states it.

### Unit 4 — Documents of `conventions`

Section 8. Then stop (section 9).

### Unit 5 — Loss histories before any deletion

**Who.** Orchestrator, inline, on `prune-and-fold` at its first commit.

1. Generate a small Lorenz63 dataset on CPU with `scripts/data_generation/generate_ode_data.py`, with `launcher=local`, eight trajectories per split, a short Lyapunov estimate, and an absolute `savedir` outside the repository.
2. For each of `method=vanilla`, `method=dyslim` and `method=efficient_neighborhood`, run `scripts/training/train_baselines.py` for 20 steps with `launcher=local`, `training.max_epochs=20`, `training.wandb_mode=disabled`, `data.noise_std_relative=0.05`, absolute dataset paths and `savedir`, and `method.loader_partial.loader_cache_path=null` for the third. Keep the 20 printed losses of each run (`training/base.py:93`).
3. Run each command twice and confirm that the two histories are identical. If they are not, stop: the comparison of units 6 and 7 has no meaning.

**Evidence.** Three files of 20 losses outside the repository, and the exact commands, which unit 8 writes into *Tests*. Nothing is committed. The planning session did not run these commands, because no CPU environment exists at `3b12b0d`; use absolute paths, since the scripts pass `version_base=None` to Hydra 1.3.2.

### Unit 6 — Delete the agreed code

**Goal.** Remove the code that Joon agreed to delete on 2026-11-30, with every reader of it, and change no number.

**Model.** `opus`. Items 3 and 6 edit branches inside losses that stay.

**May change.** The files named in the items, the `__init__.py` files that export a deleted name, and `uv.lock` if a dependency leaves. **Must not change:** any notebook; `misc.py`; `preprocessing.py`.

**Items.** Paths are under `packages/dynamics_discovery/src/dynamics_discovery/` unless they start with `scripts/` or `packages/`.

1. Delete `pushforward.py`. Its only reader is `PushforwardMatchingMSE`.
2. In `loss_functions.py`, delete `tangent_evolution_matrix` (`:110`), `TangentEvolutionMatchingMSE` (`:148`) and `PushforwardMatchingMSE` (`:208`), and the imports that only they use.
3. Delete `training/multiterm.py`, its export (`training/__init__.py:2`) and `scripts/training/configs/training/multiterm.yaml`. Delete the `multiterm` field, argument and branch at `loss_functions.py:62,69,74,99` and at `neighborhood/neighborhood.py:322,410,422,430,437,505`. Each loss then returns the weighted sum, which is the branch that `multiterm=False` took.
4. Delete `models/latent_rnn.py`, `nn/`, and `AbstractLatentDynamicsModel` (`models/abstract.py:81` to the end of the file). Remove the export at `models/__init__.py:1`. Delete `scripts/training/configs/model/latent_rnn.yaml` and `latent_lstm.yaml`. Keep `utils/array.py`: `AbstractDynamicsModel` reads `append_to_front` at `models/abstract.py:78`.
5. Delete `models/ode_model.py` and its export (`models/__init__.py:3`).
6. Delete the `jet` path: the import at `neighborhood/neighborhood.py:18`; `use_taylor_mode` at `:217,223,227,321,348,421,429,436`; the branch at `:266-272`, keeping the body of its `else`. Delete line 8 of `scripts/training/configs/method/neighborhood.yaml` and of `efficient_neighborhood.yaml`.
7. Delete `scripts/training/configs/model/neuralode_fixed.yaml`.
8. Delete `packages/dynamical_systems/src/dynamical_systems/utils.py`, which nothing reads, and `save_model`, `save_model_eqx` and `load_model_eqx` from `io.py` (A5).

**Evidence.**

- `grep -rnE "multiterm|use_taylor_mode|jet\b|pushforward|TangentEvolution|LatentRNN|LatentLSTM|ODEModel|InvertibleLinear|save_model\b|_eqx\b" packages scripts --include=*.py --include=*.yaml` prints nothing.
- `uv run just test dev tests/test_imports.py` ends in `1 passed`, and `uv run just check` exits 0.
- The three commands of unit 5 print the same 20 losses as before, digit for digit.

**Decisions.** A5, A8, R1. Joon agreed the list on 2026-11-30; the recurrent models can return under the new contracts. Rössler stays as a benchmark. `calculate_lyapunov` in `misc.py` stays, because `scripts/analysis_lyapunov.py:8` reads it and the evaluation contract replaces both.

### Unit 7 — Fold into `neighborwatch`

**Goal.** One package `neighborwatch` under `src/`, one `pyproject.toml`, tests at the root, and no change to any number.

**Model.** `sonnet`. The mapping and the readers are enumerated below.

**May change.** Everything under `packages/` (moved or deleted), `src/**`, `pyproject.toml`, `uv.lock`, `tests/**`, the import lines of `scripts/**/*.py`, the `_target_` lines of `scripts/**/configs/**`, and `scripts/checks/check_dependencies.py` (item 6). **Must not change:** any notebook; the body of any moved module beyond its import lines.

**Items.**

1. Move with `git mv`, keeping every file name:

   | From | To |
   |---|---|
   | `packages/dynamical_systems/src/dynamical_systems/{continuous,analysis,transforms,metrics}/` and `linalg.py` | `src/neighborwatch/` under the same names |
   | `packages/dynamics_discovery/src/dynamics_discovery/{data,models,neighborhood,training,utils}/`, `loss_functions.py`, `io.py`, `misc.py`, `custom_types.py`, `preprocessing.py` | `src/neighborwatch/` under the same names |
   | `packages/dynamics_discovery/src/dynamics_discovery/metrics/error.py` | `src/neighborwatch/metrics/error.py` |
   | `packages/matplotlib_utils/src/matplotlib_utils/` | `src/neighborwatch/plotting/` |
   | `packages/dynamical_systems/tests/test_metrics_statistical.py` | `tests/test_metrics_statistical.py` |

2. Delete what remains of `packages/`.
3. Rewrite the imports. In `src/`, `scripts/` and `tests/`, `dynamical_systems.` and `dynamics_discovery.` become `neighborwatch.`. At `3b12b0d` these are 18 and 22 import lines in 12 and 10 Python files. No Python file imports `matplotlib_utils`.
4. Rewrite every `_target_` under `scripts/training/configs/` and `scripts/data_generation/configs/` the same way.
5. One `pyproject.toml`: name `neighborwatch`, the union of the four dependency lists, `hatchling`, the `cuda` extra, no `[tool.uv.workspace]` and no `[tool.uv.sources]`. Regenerate `uv.lock`.
6. `tests/test_imports.py` imports every module of `neighborwatch`. `check_dependencies.py` drops the `packages/` paths that unit 2 gave it.

**Evidence.**

- `grep -rnE "dynamical_systems|dynamics_discovery|matplotlib_utils" src scripts tests pyproject.toml` prints nothing.
- `ls packages` fails with "No such file".
- `uv run just test dev` passes, with `test_imports.py` and `test_metrics_statistical.py` among the tests.
- `uv run just check` exits 0.
- The three commands of unit 5, with the module paths of this unit, print the same 20 losses as before, digit for digit.
- `git diff -M --stat` against the commit before this unit shows renames for every moved module.

**Decisions.** A1, A4. One package was Joon's decision on 2026-11-30: the monorepo across projects is given up, and a shared package is created when a second project needs it. Subpackage names are kept so that the review reads as a move.

### Unit 8 — Documents of `prune-and-fold`

Section 8. Then stop.

## 7. Baseline

- No test runs at `3b12b0d` from the root: `testpaths` names `tests`, which does not exist (`pyproject.toml:64`).
- `python -m compileall packages scripts` passes at `3b12b0d`.
- `uvx ruff@0.16.9 check` with the `select` of unit 2 item 5 prints 12 findings at `3b12b0d`: the 11 of unit 2 item 9, and `C901` on `matplotlib_utils/plots/_scatterplot.py:8`.
- The greps of units 1, 2 and 6 were run at `3b12b0d`. The recipes and the tests could not be run there, because their files do not exist yet.
- The planning session did not create an environment or train a model.

## 8. The documents unit

The handoff has two documents units, one per branch. The orchestrator writes each after one full run of `just check` and `just test default`. Every document follows `docs/document-conventions.md`.

**Unit 4, on `conventions`.**

- **Change document** `docs/changes/2026-11-30-conventions.md`, status `landed`: *Summary*; *Design* (assumptions A1 to A10 with their standing; the method-core lines of unit 2 item 9, by file and line; each adaptation of a copied check); *Bugs fixed*; *Tests* with exact counts; *Open issues*; *Review notes*.
- **`docs/roadmap.md`:** units 1 to 3 appended to the *Done* ledger.
- **`docs/index.md`** lists every document.
- **The plan** `docs/plans/2026-11-30-conventions.md` stays `planned` until unit 8.

**Unit 8, on `prune-and-fold`.**

- **Change document** `docs/changes/<date>-prune-and-fold.md`, status `landed`, with the same sections. *Design* lists the method-core deletions of unit 6 by file and line (R1). *Tests* carries the commands of unit 5 and the statement that the three histories were identical after units 6 and 7. *Open issues* names `preprocessing.py`, `continuous/fitzhugh.py`, `Chen99`, `notebooks/isochrons/`, `misc.py`, and the notebooks that no longer import (A1).
- **`docs/architecture.md`:** the module map of `src/neighborwatch/`.
- **`docs/papers/watch-your-neighbors.md`:** every code path in it follows the fold.
- **`docs/findings.md`:** the paths in the evidence of F5 to F10 are not rewritten, because the ledger is append-only; one dated line gives the new paths.
- **`docs/roadmap.md`:** units 5 to 7 appended to the *Done* ledger. **`docs/index.md`** updated.
- **The plan's** status becomes `executed`.
- **ADR-0001, the package layout,** status `accepted`, from section 10.

## 9. Gates

- **Stop after unit 4.** Push `conventions`, report the output of `just pending`, and wait. Joon reviews and merges. `prune-and-fold` is created from `master` after his merge.
- **Stop after unit 8.** Push, report `just pending`, and wait.
- **A loss history that differs** after unit 6 or 7 stops the run. Do not look for a tolerance. Report the first step that differs and the diff of the unit.
- **A subagent's stop.** The orchestrator decides only if this document settles the question. Otherwise it stops and asks, because Joon is available during this run.
- **Never:** amend or rebase a pushed commit; edit a notebook; edit the method core beyond the lines that section 6 names.

## 10. Decisions and where they are recorded

| Decision | Reason | Recorded in | ADR test |
|---|---|---|---|
| Port the conventions of UniversalForceReconstruction in full; drop `docs-conventions` | Its formats are older versions of the same conventions; one set across Joon's repositories | `docs/coding-standards.md`, `docs/document-conventions.md`; change document *Design* | Not a design decision of the package |
| Delete by default; no `legacy/`; clean-scope list only (A8) | The agreed deletions leave little old code, and an archive in the tree would keep two ways alive | `docs/coding-standards.md` R6 | No |
| No hook on the method core (A9) | The rounds check fails on any changed file without a row, so the change document and the diff show every such edit | `CLAUDE.md`; change document *Design* | No |
| No goldens; a transient comparison of loss histories for this handoff | Goldens would pin behavior that the contracts change; the fold must change no number, and 20 steps on CPU show that | Change document *Tests* of `prune-and-fold` | No |
| One package `neighborwatch`, `src/` and `tests/` at the root | The monorepo across projects is given up; the reference's recipes and checks then apply unchanged | ADR-0001 | Meets it: new ADR |
| Subpackage names kept in the fold (A4) | The fold reviews as a move; the contracts redesign `neighborhood/` and the losses afterward | ADR-0001 if Joon has confirmed A4 before unit 8; otherwise the change document's *Design*, marked `[unconfirmed]`, because an accepted ADR may not carry the marker | With the row above |
| The reference's ledgers: paper record, `verification.md`, experiment reports | Joon's choice of 2026-11-30 | `docs/document-conventions.md` | No |
| Deletion list of unit 6; Rössler kept; recurrent models to return later | Joon's decisions of 2026-11-30 | Change document *Design* of `prune-and-fold` | No |
| `efficient_neighborhood` is the default method | Equal points per step against Vanilla and DySLIM | `docs/roadmap.md`; the contracts handoff | No, until the contracts |
| Repository and project renamed `neighborwatch` | Joon's decision of 2026-11-30 | ADR-0001; `README.md` | With the package row |
| Notebooks untouched (A1); rule numbering (A2); convention adaptations (A3); `io.py` deletions (A5); first clean scope (A6) | Section 2 | Change document *Design*, each `[unconfirmed]` | No |
