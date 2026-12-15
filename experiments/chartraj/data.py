"""CharacterTrajectories (UEA archive, version 3): 2858 handwritten characters,
pen-tip velocity in x and y plus pen force, 20 classes, 60-182 samples at
200 Hz.

The series are read in absolute time, t = k / (L_max - 1) for sample k, so
t = 1 is the end of the longest character. Time is appended as a channel, as
in Kidger et al. (2020). After a character ends, every channel, time included,
holds its last value: the path is constant, so the hidden state stops changing
(up to the first padded interval, where the spline still eases out). Solving
to t = 1 is then the same as reading each series to its own last
observation, as Kidger et al. do (`final_index` in their code), and waiting
past the end reads nothing new.

As in Kidger et al. (2020, Sec. 4.1), 30% of the observations of every series
are dropped, uniformly at random, independently per series and across all data
channels, with a fixed seed: the same data for every model and run. Dropped
values are NaN and interpolated over; time stays observed.

Split as in Kidger et al. (2020): the official train and test sets are merged
(2858 series) and re-split 70 / 15 / 15 into train / val / test, here
stratified by class with a fixed seed.

The path is interpolated with Hermite cubics with backward differences
(Morrill et al. 2021, "Neural CDEs for online prediction"): between two
observations it uses both, so a decision at time t sees ahead at most to the
next observation (one sample, 5 ms, without dropped data; across a gap left
by dropped samples, to the end of the gap).

Download into .data/chartraj/raw/ (13 MB):
  https://www.timeseriesclassification.com/aeon-toolkit/CharacterTrajectories.zip
"""

import os

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

NAME = "chartraj"
RAW = os.path.join(".data", "chartraj", "raw")
DROP = 0.3
# The UEA README lists 21 letters for 20 classes; drawing one test series per
# class shows the classes are these, in order ('t' is not in the data).
LETTERS = list("abcdeghlmnopqrsuvwyz")
DROP_SEED = 1
CACHE = os.path.join(".data", "chartraj", f"processed_701515_drop{DROP:g}_frozen.npz")
N_CLASSES = 20
CHANNELS = 4  # t, vx, vy, force
FRACTIONS = dict(train=0.70, val=0.15, test=0.15)
SPLIT_SEED = 0


def read_ts(path):
    """Parse a .ts file: one series per line, channels separated by ':',
    values by ',', the label last. Returns a list of (L, 3) arrays and labels."""
    series, labels = [], []
    data = False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "@data":
                data = True
                continue
            if not data or line.startswith("@"):
                continue
            *channels, label = line.split(":")
            arr = np.stack([np.array(c.split(","), dtype=np.float64) for c in channels], 1)
            series.append(arr)
            labels.append(int(label) - 1)
    return series, np.array(labels)


def drop_masks(series):
    """Which observations are kept, for every series of all_series()."""
    rng = np.random.default_rng(DROP_SEED)
    return [rng.random(len(s)) >= DROP for s in series]


def pad(series, masks, length):
    """(n, length, 3): dropped observations are NaN, and each series is padded
    with its last kept observation."""
    out = np.full((len(series), length, series[0].shape[1]), np.nan)
    for i, (s, keep) in enumerate(zip(series, masks)):
        out[i, : len(s)][keep] = s[keep]
        out[i, len(s) :] = s[keep][-1]
    return out


def times(length):
    return np.linspace(0.0, 1.0, length)


def end_times(lengths, length):
    """The time of each series' last sample."""
    return times(length)[np.asarray(lengths) - 1]


def coefficients(x, lengths, length):
    """Backward Hermite coefficients of the path (time channel first, held at
    the series' end): (n, length - 1, 4 * CHANNELS), the four coefficient
    arrays concatenated."""
    ts = jnp.asarray(times(length))
    t_channel = np.minimum(times(length)[None, :], end_times(lengths, length)[:, None])
    path = np.concatenate([t_channel[..., None], x], -1)
    # before the first kept observation, hold it (X(0) is the first observation)
    first = np.array([p[np.flatnonzero(~np.isnan(p[:, 1]))[0]] for p in path])
    coeffs = jax.vmap(
        lambda y, y0: dfx.backward_hermite_coefficients(ts, y, replace_nans_at_start=y0)
    )(jnp.asarray(path), jnp.asarray(first))
    return np.concatenate([np.asarray(c) for c in coeffs], -1)


def all_series():
    """The official train and test sets merged: (list of (L, 3) arrays, labels)."""
    tr, y_tr = read_ts(os.path.join(RAW, "CharacterTrajectories_TRAIN.ts"))
    te, y_te = read_ts(os.path.join(RAW, "CharacterTrajectories_TEST.ts"))
    return tr + te, np.concatenate([y_tr, y_te])


def split_indices(y):
    """{split: indices into all_series()}, 70 / 15 / 15 within every class."""
    rng = np.random.default_rng(SPLIT_SEED)
    out = {k: [] for k in FRACTIONS}
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr = round(FRACTIONS["train"] * len(idx))
        n_val = round(FRACTIONS["val"] * len(idx))
        out["train"].append(idx[:n_tr])
        out["val"].append(idx[n_tr : n_tr + n_val])
        out["test"].append(idx[n_tr + n_val :])
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def build():
    """Coefficients and labels for train / val / test, cached in CACHE."""
    if os.path.exists(CACHE):
        return dict(np.load(CACHE))
    series, labels = all_series()
    masks = drop_masks(series)
    length = max(len(s) for s in series)
    out = dict(length=np.array(length))
    for split, idx in split_indices(labels).items():
        xs, ys = [series[i] for i in idx], labels[idx]
        x = pad(xs, [masks[i] for i in idx], length)
        lengths = [len(s) for s in xs]
        out[f"coeffs_{split}"] = coefficients(x, lengths, length).astype(np.float32)
        out[f"y_{split}"] = ys
        out[f"len_{split}"] = np.array([len(s) for s in xs])
        out[f"idx_{split}"] = idx
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **out)
    return out


def get_loaders(batch_size, seed=0):
    """(train, val, test) loaders of (coefficients, label); training is
    shuffled with `seed` and drops the last incomplete batch."""
    d = build()

    def ds(split):
        return TensorDataset(torch.from_numpy(d[f"coeffs_{split}"]), torch.from_numpy(d[f"y_{split}"]))

    g = torch.Generator().manual_seed(seed)
    return (DataLoader(ds("train"), batch_size, shuffle=True, drop_last=True, generator=g),
            DataLoader(ds("val"), 256, shuffle=False),
            DataLoader(ds("test"), 256, shuffle=False))


def length():
    return int(build()["length"])


def split_end_times(d, split):
    """The time at which each series of the split ends (its last sample)."""
    return end_times(d[f"len_{split}"], int(d["length"]))
