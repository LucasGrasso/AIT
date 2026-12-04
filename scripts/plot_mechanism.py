"""How AIT halts, compared with a fixed-time NODE, on trained 1D checkpoints.

Both panels show state against time over the learned vector field. NODE
trajectories all end at T; AIT trajectories end at their own T*, coloured by the
accumulator A. Dots are accepted solver steps, diamonds the
value the classifier reads and the vertical line its decision point.

    uv run --no-sync python -m scripts.plot_mechanism annuli1d --lam 0.01
"""

import argparse
import os

import diffrax as dfx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optimistix as optx
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

import experiments  # noqa: F401  (enables 64-bit, as in training)
from ait import AITNeuralODE
from experiments.annuli.data import gd
from experiments.annuli.model import VecODEModel
from experiments.training import load_model

# one colour per class; inner is ||x|| <= 0.5, outer is 1 <= ||x|| <= 1.5
INNER, OUTER = "#d1495b", "#30638e"

# drawn at its printed size (about half the text width), so fonts are true points
FIGSIZE = (2.9, 3.0)
STYLE = {
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
}


def load(path):
    model, hp = load_model(
        path, lambda **hp: VecODEModel(jax.random.PRNGKey(0), **hp)
    )
    if hp["dim"] != 1:
        raise SystemExit(f"state-time plot needs dim=1 models, got dim={hp['dim']}")
    return model


def solve(ode, x0, saveat):
    """The library's solve for one input, with our own `saveat`."""
    x0 = jnp.array([x0])
    if isinstance(ode, AITNeuralODE):
        t1, y0 = ode.t_max, (x0, jnp.zeros(()), jnp.zeros_like(x0))
        event = (
            dfx.Event(ode._cond, optx.Newton(rtol=ode.tol, atol=ode.tol))
            if ode.terminate
            else None
        )
    else:
        t1, y0, event = ode.T, x0, None
    sol = dfx.diffeqsolve(
        dfx.ODETerm(ode._vector_field),
        ode.solver,
        t0=0.0,
        t1=t1,
        dt0=ode.dt0,
        y0=y0,
        event=event,
        saveat=saveat,
        stepsize_controller=ode.stepsize_controller,
        max_steps=ode.max_steps,
    )
    ts = np.asarray(sol.ts)
    keep = np.isfinite(ts)  # unused slots are padded with inf
    return ts[keep], jax.tree_util.tree_map(lambda a: np.asarray(a)[keep], sol.ys)


def trajectory(ode, x0, n=200):
    """(fine solution, accepted steps) of one input, each as (ts, ys)."""
    steps = solve(ode, x0, dfx.SaveAt(t0=True, steps=True))
    end = steps[0][-1]
    fine = solve(ode, x0, dfx.SaveAt(ts=jnp.linspace(0.0, end, n)))
    return fine, steps


def check_against_library(model, x0s, trajs):
    """The plotted end points must be what the model itself returns."""
    out, T, _ = model.ode(jnp.asarray(x0s)[:, None])
    T = np.broadcast_to(np.asarray(T), (len(x0s),))
    for i, (_, (ts, ys)) in enumerate(trajs):
        if isinstance(model.ode, AITNeuralODE):
            end = ys[2] if model.ode.readout.value == "meanfield" else ys[0]
        else:
            end = ys
        np.testing.assert_allclose(ts[-1], T[i], atol=1e-6)
        np.testing.assert_allclose(end[-1], np.asarray(out)[i], atol=1e-6)


def draw_field(ax, ode, xlim, t_end):
    xs, ts = np.linspace(*xlim, 10), np.linspace(0.04, t_end - 0.04, 12)
    X, S = np.meshgrid(xs, ts)
    f = jax.vmap(lambda t, x: ode.f(t, jnp.reshape(x, (1,)))[0])
    dx = np.asarray(f(jnp.asarray(S.ravel()), jnp.asarray(X.ravel()))).reshape(X.shape)
    # arrows show direction only, measured in axes units so they follow the curves
    u, v = dx / (xlim[1] - xlim[0]), np.ones_like(dx) / t_end
    length = 0.065 / np.hypot(u, v)  # as a fraction of the axes
    ax.quiver(
        X,
        S,
        u * length * (xlim[1] - xlim[0]),
        v * length * t_end,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="0.75",
        width=0.006,
        pivot="middle",
        zorder=1,
    )


def draw_cut(ax, head, xlim, t_end):
    """The linear classifier's decision point, with each side tinted by class."""
    w, b = float(head.weight[0, 0]), float(head.bias[0])
    cut = -b / w
    # a positive output means the outer class
    left, right = (OUTER, INNER) if w < 0 else (INNER, OUTER)
    names = {INNER: "inner", OUTER: "outer"}
    ax.axvspan(xlim[0], cut, color=left, alpha=0.06, lw=0, zorder=0)
    ax.axvspan(cut, xlim[1], color=right, alpha=0.06, lw=0, zorder=0)
    ax.axvline(cut, color="black", lw=0.7, zorder=3.5)
    gap = 0.025 * (xlim[1] - xlim[0])
    for x, ha, colour, text in (
        (cut - gap, "right", left, f"← {names[left]}"),
        (cut + gap, "left", right, f"{names[right]} →"),
    ):
        ax.text(x, 1.09 * t_end, text, ha=ha, va="center", color=colour, fontsize=7)


def main():
    p = argparse.ArgumentParser(description="state-time picture of AIT vs NODE")
    p.add_argument("experiment", nargs="?", default="annuli1d")
    p.add_argument("--lam", type=float, default=0.01)
    p.add_argument("--ait", default=None, help="AIT checkpoint, overrides --lam")
    p.add_argument("--node", default=None, help="NODE checkpoint")
    p.add_argument(
        "--inputs",
        type=float,
        nargs="+",
        default=[-1.4, -1.15, -0.35, 0.0, 0.35, 1.15, 1.4],
    )
    p.add_argument("--models-dir", default="models")
    p.add_argument("--outdir", default="plots")
    args = p.parse_args()

    ait_path = args.ait or os.path.join(
        args.models_dir, f"ait_{args.experiment}_{args.lam:g}.eqx"
    )
    node_path = args.node or os.path.join(
        args.models_dir, f"node_{args.experiment}_0.eqx"
    )
    models = [load(node_path), load(ait_path)]

    # sign accuracy on fresh samples, so a failed checkpoint cannot pass unnoticed
    x, y = gd(1000, 2000, d=1, rng=12345)
    scores = [
        float(np.mean(np.sign(np.asarray(m(jnp.asarray(x))[0])) == y)) for m in models
    ]

    trajs = [[trajectory(m.ode, x0) for x0 in args.inputs] for m in models]
    for m, tr in zip(models, trajs):
        check_against_library(m, args.inputs, tr)

    states = np.concatenate(
        [
            (ys[0] if isinstance(ys, tuple) else ys)[:, 0]
            for tr in trajs
            for (_, ys), _ in tr
        ]
    )
    pad = 0.08 * np.ptp(states)
    # extra room on the right for the label beside the decision cut
    xlim = (states.min() - pad, states.max() + 3.2 * pad)
    t_end = models[0].ode.T

    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(
        1, 2, figsize=FIGSIZE, sharex=True, sharey=True, layout="constrained"
    )
    # one hue, light to dark, distinct from the two class colours
    cmap = ListedColormap(plt.get_cmap("Purples")(np.linspace(0.25, 1.0, 256)))
    for ax, m, tr, name in zip(axes, models, trajs, ["NODE", "AIT-NODE"]):
        draw_field(ax, m.ode, xlim, t_end)
        halting = isinstance(m.ode, AITNeuralODE)
        for x0, ((ts, ys), (sts, sys)) in zip(args.inputs, tr):
            inner = abs(x0) <= 0.5
            colour = INNER if inner else OUTER
            # NODE end points of both classes coincide: nest them, inner on top.
            # AIT ones do not, so they share one size
            size, order = (3.2, 7) if inner else (5, 6)
            if halting:
                size = 4
            xs = (ys[0] if halting else ys)[:, 0]
            sx = (sys[0] if halting else sys)[:, 0]
            if halting:
                pts = np.stack([xs, ts], axis=1)
                lc = LineCollection(
                    np.stack([pts[:-1], pts[1:]], axis=1),
                    cmap=cmap,
                    norm=plt.Normalize(0, 1),
                    linewidths=1.3,
                    zorder=2,
                )
                lc.set_array(ys[1][:-1])
                ax.add_collection(lc)
            else:
                ax.plot(xs, ts, color=colour, lw=0.8, zorder=2)
            ax.plot(sx, sts, ".", color="black", ms=1.5, zorder=3)
            ax.plot(x0, 0, "s", color=colour, ms=3.5, clip_on=False, zorder=4)
            # the diamond is what the classifier reads; with a mean-field
            # readout that is not the end state, which is then drawn faintly
            if halting and m.ode.readout.value == "meanfield":
                read = ys[2][-1, 0]
                ax.plot(
                    xs[-1], ts[-1], "o", color=colour, ms=2.5, alpha=0.45, zorder=4
                )
                ax.plot(
                    [read, xs[-1]],
                    [ts[-1], ts[-1]],
                    ":",
                    color=colour,
                    lw=0.5,
                    alpha=0.45,
                    zorder=3,
                )
            else:
                read = xs[-1]
            ax.plot(
                read,
                ts[-1],
                "D",
                color=colour,
                mec="white",
                mew=0.4,
                ms=size,
                clip_on=False,
                zorder=order,
            )
        draw_cut(ax, m.head, xlim, t_end)
        ax.axhline(t_end, color="0.4", ls="--", lw=0.6)
        ax.set_title(name)
        ax.set_xlabel("state $x(t)$")
    axes[0].set_ylabel("time $t$")
    axes[0].set_xlim(xlim)
    axes[0].set_ylim(0, 1.14 * t_end)
    axes[0].set_xticks([-10, -5, 0])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap),
        ax=axes,
        label="accumulator $A(t)$ (AIT)",
        location="bottom",
        shrink=0.8,
        aspect=30,
    )

    os.makedirs(args.outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(ait_path))[0]
    out = os.path.join(args.outdir, f"mechanism-{stem}.png")
    fig.savefig(out, dpi=400)
    print(f"saved {out}")
    print(f"accuracy: NODE {scores[0]:.4f}, AIT {scores[1]:.4f}")
    for x0, ((ts, _), (sts, _)), (_, (nsts, _)) in zip(
        args.inputs, trajs[1], trajs[0]
    ):
        print(
            f"x0={x0:+.2f}  T*={ts[-1]:.3f}  "
            f"steps AIT={len(sts) - 1} NODE={len(nsts) - 1}"
        )


if __name__ == "__main__":
    main()
