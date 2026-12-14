"""Figures for the delayed-reveal set.

    plots/reveal.png  left: test accuracy against the mean fraction of each
                      series read, for the fixed prefixes, the confidence
                      threshold, the oracle, AIT, and three SAIT models (each
                      swept over the quantile q at which it stops);
                      right: per model, the median over test series of
                      (stopping time - tau) where its own head is first
                      reliably right (ready), where it stops (actual), and the
                      optimum its SAIT objective implies (p*)

    python -m scripts.plot_reveal
    (after experiments.reveal.evaluate and experiments.reveal.diagnose)
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RESULTS = os.path.join("results", "reveal")
# (method in eval.csv, label, marker); SAIT models are swept over q
CURVES = [
    ("fixed", "fixed prefix", "s"),
    ("threshold", "confidence threshold", "^"),
    ("ait", "AIT", "o"),
    ("sait-r8-b0.1", "SAIT", "D"),
    ("sait-frozen-r16-b0.01-conf", "SAIT, frozen classifier", "P"),
    ("sait-frozen-err-r8-b0.1-conf", "SAIT, frozen, 0-1 error", "X"),
]
DIAGNOSED = [
    ("ait_0.7", "AIT"),
    ("sait-r8-b0.1", "SAIT"),
    ("sait-frozen-r16-b0.01-conf", "SAIT, frozen"),
    ("sait-frozen-err-r8-b0.1-conf", "SAIT, frozen, 0-1"),
]


def accuracy_panel(ax, ev):
    palette = sns.color_palette("colorblind")
    for i, (method, label, marker) in enumerate(CURVES):
        d = ev[ev.method == method].groupby("setting")[["acc", "read_mean"]].mean()
        if d.empty:
            continue
        d = d.sort_values("read_mean")
        ax.plot(d.read_mean, d.acc, marker=marker, color=palette[i], label=label, ms=5)
    o = ev[ev.method == "oracle"][["acc", "read_mean"]].mean()
    ax.plot(o.read_mean, o.acc, "*", color="black", ms=12, label="oracle")
    ax.set_xlabel("mean fraction of each series read")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.9, 1.0)
    ax.legend(fontsize=8, loc="lower right")


def stops_panel(ax, stops):
    names = [label for _, label in DIAGNOSED]
    kinds = [("ready_minus_tau", "head reliably right", "o"),
             ("actual_minus_tau", "stops", "s"),
             ("pstar_minus_tau", "optimum $p^*$", "D")]
    palette = sns.color_palette("colorblind")
    for j, (col, label, marker) in enumerate(kinds):
        for i, (tag, _) in enumerate(DIAGNOSED):
            v = stops[stops.tag == tag][col].mean() if col in stops else float("nan")
            ax.plot(v, i + (j - 1) * 0.18, marker, color=palette[j], ms=7,
                    label=label if i == 0 else None)
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(r"median stopping time $-\ \tau$")
    ax.legend(fontsize=8, loc="upper center")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--outdir", default="plots")
    args = p.parse_args()
    sns.set_style("whitegrid")
    ev = pd.read_csv(os.path.join(RESULTS, "eval.csv"))
    ev = ev[ev.split == "test"]
    stops = pd.read_csv(os.path.join(RESULTS, "diagnostics", "stops.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    accuracy_panel(axes[0], ev)
    stops_panel(axes[1], stops)
    fig.tight_layout()
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "reveal.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
