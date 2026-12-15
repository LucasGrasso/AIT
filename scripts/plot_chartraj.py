"""CharacterTrajectories figures.

    plots/chartraj.png:          test accuracy against the fraction of each
                                 character read and against solver steps
    plots/chartraj_strokes.png:  characters drawn from the pen velocity, with
                                 the point where AIT stopped reading
    plots/chartraj_by_class.png: AIT's halting time by character

    python -m scripts.plot_chartraj [--lam 0.1]
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from experiments.chartraj.data import LETTERS, all_series, build
from scripts.curves import accuracy_curves

RESULTS = os.path.join("results", "chartraj")
# (method in eval.csv, label, marker); the SAIT models are swept over the quantile q
STYLES = [
    ("fixed", "fixed prefix", "s"),
    ("threshold", "confidence threshold", "^"),
    ("ait", "AIT", "o"),
    ("oracle", "oracle (prefix model)", "*"),
    ("sait-r4-b0.1", r"SAIT ($r=4$, $\beta=0.1$)", "D"),
    ("sait-r16-b0.01", r"SAIT ($r=16$, $\beta=0.01$)", "P"),
]


def strokes(ax_grid, halting, lam, run):
    T = halting[f"ait_{lam:g}_run{run}"]
    y, lengths = halting["y"], halting["len"]
    everything, _ = all_series()
    series = [everything[i] for i in build()["idx_test"]]
    L_max = max(len(s) for s in everything)
    for ax, k in zip(ax_grid.flat, range(len(LETTERS))):
        i = int(np.flatnonzero(y == k)[0])
        pos = np.cumsum(series[i][:, :2], 0)
        stop = min(int(round(T[i] * (L_max - 1))), lengths[i] - 1)
        ax.plot(pos[:, 0], pos[:, 1], color="0.75", lw=1.5)
        ax.plot(pos[: stop + 1, 0], pos[: stop + 1, 1], color="C0", lw=1.5)
        ax.plot(*pos[stop], "o", color="C3", ms=4)
        ax.set_title(f"'{LETTERS[k]}': read {stop + 1}/{lengths[i]}", fontsize=8)
        ax.set_aspect("equal")
        ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lam", type=float, default=0.1, help="AIT model for the strokes")
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--outdir", default="plots")
    args = p.parse_args()
    sns.set_style("whitegrid")
    os.makedirs(args.outdir, exist_ok=True)
    ev = pd.read_csv(os.path.join(RESULTS, "eval.csv"))
    ev = ev[ev.split == "test"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    accuracy_curves(axes[0], ev, STYLES, "read_mean")
    axes[0].set_xlabel("mean fraction of each character read")
    accuracy_curves(axes[1], ev, STYLES, "steps_mean")
    axes[1].set_xlabel("mean solver steps")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "chartraj.png"), dpi=200)

    halting = np.load(os.path.join(RESULTS, "halting.npz"))
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    strokes(axes, halting, args.lam, args.run)
    fig.suptitle(rf"where AIT stops reading ($\lambda={args.lam:g}$): blue read, grey unread")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "chartraj_strokes.png"), dpi=200)

    T = halting[f"ait_{args.lam:g}_run{args.run}"]
    frac = np.minimum(1.0, T * (max(halting["len"]) - 1) / (halting["len"] - 1))  # of each character
    df = pd.DataFrame(dict(letter=[LETTERS[k] for k in halting["y"]], T=T, frac=frac))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    order = df.groupby("letter")["frac"].median().sort_values().index
    sns.boxplot(df, x="letter", y="frac", order=order, ax=ax, fliersize=1)
    ax.set_xlabel("character (sorted by median)")
    ax.set_ylabel("fraction of the character read")
    ax.set_title(rf"AIT halting by character ($\lambda={args.lam:g}$, test set)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "chartraj_by_class.png"), dpi=200)
    print(f"saved figures to {args.outdir}/")


if __name__ == "__main__":
    main()
