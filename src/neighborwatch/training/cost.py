"""The peak device memory of the process, for the cost record of a run.

`Trainer.train` logs it at each evaluation as ``memory/peak_bytes``, and
`Experiment.train` records it after the neighbor tables and at the end of a call. The
peak is of the whole process since it started, so it cannot isolate one training step
(decision 10.15 of the plan of `evaluation`). JAX's preallocation on a GPU makes the
memory that the system reports unreliable, so the value is the device's own statistic
(finding F3 of ``docs/findings.md``).
"""

from __future__ import annotations

import jax


def peak_memory_bytes() -> int | None:
    """The peak bytes in use on the first local device, or ``None`` when the device
    reports no memory statistics, as the CPU does.

    **Returns:**

    ``jax.local_devices()[0].memory_stats()["peak_bytes_in_use"]`` as an integer, or
    ``None``."""
    stats = jax.local_devices()[0].memory_stats()
    if stats is None or "peak_bytes_in_use" not in stats:
        return None
    return int(stats["peak_bytes_in_use"])
