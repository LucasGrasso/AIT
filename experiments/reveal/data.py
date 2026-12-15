"""Delayed reveal: synthetic series whose class appears at a known time tau
that differs between series, so the ideal stopping time of every input is
known by construction.

Each series has two data channels on t in [0, 1] (LENGTH = 100 samples, plus
time as a channel):

    x(t) = SIGMA * W(t) + SPEED * max(t - tau, 0) * u_k

where W is a 2-d Brownian motion (independent per series) and u_k the unit
vector at angle 2 pi k / K for class k, and tau ~ U[TAU_MIN, TAU_MAX]
independently per series. Before tau the series is noise with no information
about the class; after tau it drifts in the class direction. Classifying by
the direction of x(tau + d) - x(tau), which knows tau, is 89% accurate at
d = 0.05, 98% at d = 0.1 and 100% at d = 0.2 (and on the whole series).

The series are stored as backward Hermite coefficients of the path (time
channel first; Morrill et al. 2021), so that a neural CDE reading up to t sees
ahead at most to the next sample. The split is 70 / 15 / 15, stratified by
class. The data are a fixed function of the constants below, cached in
.data/reveal/.
"""

import os

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

NAME = "reveal"
LENGTH = 100
N_SERIES = 3000
N_CLASSES = 4
CHANNELS = 3  # t, x1, x2
SIGMA = 0.3
SPEED = 3.0
TAU_MIN, TAU_MAX = 0.1, 0.8
SEED = 0
FRACTIONS = dict(train=0.70, val=0.15, test=0.15)
SPLIT_SEED = 0
CACHE = os.path.join(
    ".data", "reveal",
    f"reveal_n{N_SERIES}_L{LENGTH}_k{N_CLASSES}_s{SIGMA:g}_v{SPEED:g}"
    f"_tau{TAU_MIN:g}-{TAU_MAX:g}_seed{SEED}.npz",
)


def length():
    return LENGTH


def split_end_times(d, split):
    """Every series ends at t = 1."""
    return np.ones(len(d[f"y_{split}"]))


def times(length=LENGTH):
    return np.linspace(0.0, 1.0, length)


def generate():
    """(x (n, LENGTH, 2), labels (n,), tau (n,))."""
    rng = np.random.default_rng(SEED)
    t = times()
    y = rng.integers(0, N_CLASSES, N_SERIES)
    tau = rng.uniform(TAU_MIN, TAU_MAX, N_SERIES)
    dw = rng.normal(size=(N_SERIES, LENGTH - 1, 2)) * np.sqrt(np.diff(t))[None, :, None]
    w = np.concatenate([np.zeros((N_SERIES, 1, 2)), np.cumsum(dw, 1)], 1)
    angle = 2 * np.pi * y / N_CLASSES
    u = np.stack([np.cos(angle), np.sin(angle)], -1)  # (n, 2)
    drift = SPEED * np.maximum(t[None, :] - tau[:, None], 0.0)  # (n, LENGTH)
    return SIGMA * w + drift[..., None] * u[:, None, :], y, tau


def coefficients(x):
    """Backward Hermite coefficients of the paths with time as the first
    channel: (n, LENGTH - 1, 4 CHANNELS), the four coefficient arrays
    concatenated."""
    ts = jnp.asarray(times())
    t_channel = np.broadcast_to(times()[None, :, None], x.shape[:2] + (1,))
    path = np.concatenate([t_channel, x], -1)
    coeffs = jax.vmap(
        lambda p: dfx.backward_hermite_coefficients(ts, p, replace_nans_at_start=p[0])
    )(jnp.asarray(path))
    return np.concatenate([np.asarray(c) for c in coeffs], -1)


def split_indices(y):
    """{split: indices}, 70 / 15 / 15 within every class."""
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
    """coeffs_{split} (float32), y_{split}, tau_{split} for train / val / test,
    cached in CACHE."""
    if os.path.exists(CACHE):
        return dict(np.load(CACHE))
    x, y, tau = generate()
    out = dict(length=np.array(LENGTH))
    for split, idx in split_indices(y).items():
        out[f"coeffs_{split}"] = coefficients(x[idx]).astype(np.float32)
        out[f"y_{split}"] = y[idx]
        out[f"tau_{split}"] = tau[idx]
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
