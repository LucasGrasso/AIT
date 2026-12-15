"""Train neural CDE classifiers on CharacterTrajectories with the recipe of
Kidger et al. (2020), over several seeds: the options, tags and outputs of
experiments.reveal.reveal, on this dataset (checkpoints in models/chartraj/,
results in results/chartraj/).

    python -m experiments.chartraj.chartraj --model ait --lam 0.1
    python -m experiments.chartraj.chartraj --model sait --prior-rate 8 --beta 0.1
"""

from ..reveal import reveal
from . import data

if __name__ == "__main__":
    reveal.main(data)
