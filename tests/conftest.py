# From UniversalForceReconstruction tests/conftest.py at b80a341.
"""Test configuration: float64/CPU, Hypothesis profiles, runtime shape checks.

Helper functions and the named tolerances are in ``tests/helpers.py``. This file only
holds test configurations.

Hypothesis profiles (select with ``--hypothesis-profile=<name>``):
  dev      10 examples   pre-commit / quick local runs
  default  50 examples   plain ``pytest``
  ci       100 examples  derandomized, for CI

Rationale for the settings (mirrors tensorflow_probability's ``tfp_hp_settings``):
  * deadline=None + too_slow suppressed: the first example of every test pays the
    XLA compile, which Hypothesis would otherwise report as a flaky slow example.
  * print_blob=True: always print the ``@reproduce_failure`` blob.
  * ci is derandomized so CI failures are reproducible; local runs stay random so
    they keep exploring.
"""

import os
import tomllib
from pathlib import Path

import jax
import jaxtyping
from hypothesis import HealthCheck, settings


jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
# JAX's persistent compilation cache, so that the XLA compile that the first example of
# every jitted law pays is paid once per machine. Set here rather than in the justfile
# so that every launcher of the tests gets it; CI caches the directory.
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "jax")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

# Run runtime shape checks during testing, on the clean modules and subpackages of rule
# R6 only: the annotations of the modules outside the clean scope were never checked and
# are not held to them. The scope is read from pyproject.toml, where it is held once.
_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
_CLEAN = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["neighborwatch"][
    "clean"
]
jaxtyping.install_import_hook(
    [
        entry.removeprefix("src/").removesuffix(".py").replace("/", ".")
        for entry in _CLEAN
        if entry.startswith("src/")
    ],
    "beartype.beartype",
)
# ----------------------------------------------------------------- profiles --------
# deadline=None and too_slow suppressed: the first example of every test pays the
# XLA compile, which Hypothesis would otherwise flag as a flaky/slow example.

_common = settings(
    deadline=None, suppress_health_check=[HealthCheck.too_slow], print_blob=True
)
settings.register_profile("default", _common, max_examples=50)
settings.register_profile("dev", _common, max_examples=10)
settings.register_profile("ci", _common, max_examples=100, derandomize=True)
settings.load_profile("default")
