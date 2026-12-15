"""Accuracy, fraction of each character read and solver steps of every trained
model on CharacterTrajectories, on the validation and test sets: the
evaluation of experiments.reveal.evaluate (the threshold, the oracle, SAIT
swept over q, the threshold matched to each learned rule), where a character
ends at its own last sample, so `read` is min(T, t_end) / t_end.

    python -m experiments.chartraj.evaluate
"""

from ..reveal import evaluate
from . import data

if __name__ == "__main__":
    evaluate.main(data)
