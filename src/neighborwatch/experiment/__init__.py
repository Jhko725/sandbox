"""The experiment layer: from a composed configuration to a training run.

``instantiate`` calls the ``_target_`` of a configuration with its lists made tuples,
``RunKeys.from_seed`` derives the keys of a run from its one seed, ``build_logger``
builds the run's logger, ``Run`` is the run directory with its configuration, its
metadata and its checkpoints, ``run_metadata`` gathers what a run was computed from,
and ``Experiment`` builds and trains a run.

The package imports no submodule, so that importing it loads no Orbax, wandb or Hydra.
"""
