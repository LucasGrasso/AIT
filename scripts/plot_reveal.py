"""Figure for the delayed-reveal set: test accuracy against the mean fraction of
each series read, for the fixed prefixes, the confidence threshold, AIT, the
oracle and three SAIT models (each swept over the quantile q at which it stops).
Bold: the mean over runs; faint: each run.

    python -m scripts.plot_reveal      (after experiments.reveal.evaluate)
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from scripts.curves import accuracy_curves

RESULTS = os.path.join("results", "reveal")
# (method in eval.csv, label, marker); the colours match plot_chartraj
STYLES = [
    ("fixed", "fixed prefix", "s"),
    ("threshold", "confidence threshold", "^"),
    ("ait", "AIT", "o"),
    ("oracle", "oracle (prefix model)", "*"),
    ("sait-r8-b0.1", "SAIT", "D"),
    ("sait-frozen-r16-b0.01-conf", "SAIT, frozen classifier", "P"),
    ("sait-frozen-err-r8-b0.1-conf", "SAIT, frozen, 0-1 error", "X"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--outdir", default="plots")
    args = p.parse_args()
    sns.set_style("whitegrid")
    ev = pd.read_csv(os.path.join(RESULTS, "eval.csv"))
    ev = ev[ev.split == "test"]
    fig, ax = plt.subplots(figsize=(8, 4))
    accuracy_curves(ax, ev, STYLES, "read_mean")
    ax.set_xlabel("mean fraction of each series read")
    ax.set_xlim(0.5, 1.02)
    ax.set_ylim(0.9, 1.0)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "reveal.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
