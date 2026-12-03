# From UniversalForceReconstruction justfile at b80a341.
# The project's commands, one recipe each; `uv run just --list` prints them. CI calls
# these recipes too, so each command list is written once.

set shell := ["bash", "-euo", "pipefail", "-c"]

# The clean scope of rule R6, from `clean` in pyproject.toml; a path that does not exist
# yet is skipped.
clean := `uv run python -c 'import os, tomllib; print(*(p for p in tomllib.load(open("pyproject.toml", "rb"))["tool"]["neighborwatch"]["clean"] if os.path.exists(p)))'`

# Show the recipes
default:
    @just --list

# Sync the environment and install the git hooks
setup:
    uv sync
    uv run prek install

# Every hook of prek.toml on every tracked file; the hook `types` runs the recipe below.

# Lint, format, spelling, Markdown, document, docstring, import and type checks
check:
    uv run prek run --all-files

# `types` ends with a grep because ty honors ignore comments, so a clean run does not
# prove there are none. ty and the grep cover the clean scope of rule R6 only, read from
# pyproject.toml. The hook `types` of prek.toml calls this recipe with the locked ty,
# at every commit and in `check`. CI calls it once more with ty="uvx ty@latest".

# ty on the clean scope, and no `ty: ignore` comment there
types ty="uv run ty":
    {{ty}} check {{clean}}
    ! grep -rn 'ty: ignore' {{clean}}

# The quick tier: `just test` (dev profile), `just test ci`, `just test dev tests/test_x.py`,
# `just test dev tests/test_x.py -k "a or b"`. Positional arguments, so that a quoted
# `-k` expression reaches pytest as one argument.
[positional-arguments]
test profile="dev" *paths="tests":
    uv run pytest "${@:2}" -n auto -m "not slow" --hypothesis-profile="$1"

# The slow tier
test-slow profile="dev":
    uv run pytest -n auto -m slow --hypothesis-profile={{profile}}

# Write docs/references.md from docs/references.bib
references:
    uv run python scripts/docs/generate_references.py

# Every [unconfirmed] marker under docs/ with its file and line. The conventions
# document is left out: it defines the marker rather than using it.
pending:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -d docs ] || exit 0
    grep -rnF --include='*.md' --exclude=document-conventions.md --exclude-dir=plans '[unconfirmed]' docs || true
