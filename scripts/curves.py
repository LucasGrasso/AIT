"""The accuracy curves of the figures of the two neural CDE experiments."""

import seaborn as sns


def accuracy_curves(ax, ev, styles, x):
    """Test accuracy against the column `x` of the evaluation table `ev`, one
    curve per (method in eval.csv, label, marker) of `styles`. Bold: the mean
    over runs of each setting; faint: every run. The colour is the position in
    `styles`, so a method has the same colour in both figures."""
    palette = sns.color_palette("colorblind")
    for i, (method, label, marker) in enumerate(styles):
        d = ev[ev.method == method]
        if d.empty:
            continue
        color = palette[i % len(palette)]
        for _, run in d.groupby("run"):
            run = run.sort_values(x)
            ax.plot(run[x], run.acc, color=color, alpha=0.25, lw=0.8, marker=marker, ms=3,
                    ls="-" if len(run) > 1 else "none")
        mean = d.groupby("setting").agg(acc=("acc", "mean"), x=(x, "mean")).sort_values("x")
        ax.plot(mean.x, mean.acc, color=color, lw=2, ms=6, marker=marker, label=label)
    ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8)
