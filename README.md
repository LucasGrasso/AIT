[![Paper](https://img.shields.io/badge/Paper-English-b31b1b.svg)](./paper/aitnode.pdf)
[![Website](https://img.shields.io/badge/Project-Website-blue)](https://ait.lucasgrasso.com.ar/)

<div align="center">

# Adaptive Integration Time for Neural Differential Equations: Halting and Its Limits

</div>
<p align="center">Jax implementation of Adaptive Integration Time (AIT) and Stochastic AIT (SAIT) for Neural Differential Equations, and the code to reproduce the experiments of the paper.</p>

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
make reproduce          # default experiments: g1 g2 reveal
make reproduce g2       # a single experiment: g<dim>, for dim 1-9, or reveal
```

For `g1`, `make train` also runs the AIT ablation (endpoint readout, with and
without time as an input) and SAIT (Stochastic AIT), and `make plot` also draws
the mechanism figure and prints the ablation table and the time-rescaling
measurement of the paper. `make train` and `make plot` run each step on its own
and take the same experiment names. This overwrites the matching files in
`results/`, `models/` and `plots/`. The plots drawn for each experiment are
listed in `experiments/resolve_experiment.sh`.

`reveal` is the neural CDE experiment on a synthetic time-series task in which
the class of each series appears at a known time (`experiments/reveal`). Its
training takes several hours on a CPU (`experiments/run_reveal.sh train`);
`make plot reveal` evaluates the models, runs the diagnostics, draws
`plots/reveal.png` and prints the paper's tables. The committed models were
trained with JAX 0.10.2 on a CPU (SAIT) or on a GPU (the other models), so a
rerun matches them closely but not to the last digit.

Run the tests with `make test`, and build the paper with `make paper`.

## Citation

If you found this useful, please cite as:

```bibtex
@misc{grassoramos2026ait,
  title  = {Adaptive Integration Time for Neural Differential Equations: Halting and Its Limits},
  author = {Grasso Ramos, Lucas},
  year   = {2026},
  month  = aug,
  url    = {https://github.com/LucasGrasso/AIT}
}
```
