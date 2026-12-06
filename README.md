[![Paper](https://img.shields.io/badge/Paper-English-b31b1b.svg)](./paper/aitnode.pdf)
[![Website](https://img.shields.io/badge/Project-Website-blue)](https://ait.lucasgrasso.com.ar/)

<div align="center">

# Adaptive Integration Time for Neural ODEs

</div>
<p align="center">Jax Implementation of the Adaptive Integration Time (AIT) algorithm for Neural ODEs.</p>

## Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/) for dependency management
- Optional: an NVIDIA GPU with CUDA 13 for the `cuda` extra

## Installation

With [uv](https://docs.astral.sh/uv/) (recommended). CPU-only:

```bash
uv sync
```

With CUDA 13 GPU support:

```bash
uv sync --extra cuda
```

This creates a virtual environment in `.venv/` and installs the locked
dependencies from `uv.lock`. Run commands with `uv run`, e.g.:

```bash
uv run python -m scripts.plot_experiments annuli2d
```

The Makefile and experiment scripts use `uv run --no-sync`, so they respect
whichever extras you synced with (a plain `uv run` would re-sync without the
`cuda` extra and uninstall the GPU wheels).

Alternatively, install into an existing environment with pip:

```bash
pip install -e .
```

## Reproduce the experiments:

Set up the environment once (add `CUDA=1` for GPU support), then train the
NODE baseline and the AIT-NODE lambda sweep and draw the plots:

```bash
make setup
make reproduce      # default experiments: g1 g2
make reproduce g2   # a single experiment: g<dim>, for dim 1-9
```

The other experiments of the paper take the same commands:

- `make reproduce mnist`: MNIST (Table 2).
- `make reproduce cifar`: CIFAR-10 (Table 3).
- `make reproduce chartraj`: CharacterTrajectories (Tables 4-5, Fig. 5). Download
  [the data](https://www.timeseriesclassification.com/aeon-toolkit/CharacterTrajectories.zip)
  and unzip it into `.data/chartraj/raw/` first.

`make train` and `make plot` run each step on its own and take the same
experiment names. This overwrites the matching files in `results/`, `models/`
and `plots/`. `make arxiv` builds the paper and an arXiv upload in `build/arxiv.zip`.

## Citation

If you found this useful, please cite as:

```bibtex
@misc{grassoramos2026ait,
  title  = {Adaptive Integration Time for Neural ODEs},
  author = {Grasso Ramos, Lucas},
  year   = {2026},
  month  = aug,
  url    = {https://github.com/LucasGrasso/AIT}
}
```
