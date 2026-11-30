# neighborwatch

The code behind the paper *Watch Your Neighbors*, which trains Neural ODEs on chaotic
time series so that the learned vector field reproduces both the long-term statistics
and the Jacobian of the true dynamics. The Neighborhood method adds to the trajectory
loss a loss on how phase-space neighborhoods deform under the model. The repository
holds the systems that generate the data, the method and its baselines, the training
scripts and the evaluation notebooks.

## Getting started

```bash
uv sync               # CPU environment with the dev group; add --extra cuda for CUDA
uv run just --list    # every command of the repository
uv run just setup     # sync the environment and install the git hooks
```

Start reading at [`docs/index.md`](docs/index.md); [`CLAUDE.md`](CLAUDE.md) holds the
conventions for working in this repository.
