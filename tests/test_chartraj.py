"""The CharacterTrajectories experiment shares the reveal experiment's trainer
and evaluation, parameterised by the dataset module."""

import os

import numpy as np
import pytest

from experiments.chartraj import data as chartraj
from experiments.reveal import data as reveal
from experiments.reveal import reveal as train

needs_data = pytest.mark.skipif(
    not os.path.exists(chartraj.CACHE), reason="CharacterTrajectories not downloaded"
)


def args(*extra):
    return train.parser().parse_args(["--model", "ait", *extra])


def test_each_dataset_has_its_own_directories():
    assert train.paths(reveal) == (os.path.join("results", "reveal"), os.path.join("models", "reveal"))
    assert train.paths(chartraj) == (os.path.join("results", "chartraj"), os.path.join("models", "chartraj"))
    assert (train.RESULTS, train.MODELS_DIR) == train.paths(reveal)


def test_reveal_hyperparameters_are_unchanged():
    hp = train.hyperparams(args(), reveal)
    assert (hp["length"], hp["channels"], hp["n_classes"]) == (reveal.LENGTH, 3, 4)
    assert train.hyperparams(args()) == hp  # the default dataset


@needs_data
def test_chartraj_hyperparameters_and_end_times():
    hp = train.hyperparams(args(), chartraj)
    assert (hp["channels"], hp["n_classes"]) == (4, 20)
    d = chartraj.build()
    assert hp["length"] == int(d["length"])
    for split in ("train", "val", "test"):
        t_end = chartraj.split_end_times(d, split)
        assert len(t_end) == len(d[f"y_{split}"])
        assert (t_end > 0).all() and (t_end <= 1).all()
    assert np.isclose(chartraj.split_end_times(d, "train").max(), 1.0)  # the longest character
