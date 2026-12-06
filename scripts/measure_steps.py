"""Solver steps of trained image models at several tolerances, with diffrax
choosing the first step (dt0=None), plus T, test accuracy and the RMS speed of
the field along the trajectory. Steps at the training tolerance (1e-3) sit near
the solver's minimum on these tasks, so tighter tolerances show the complexity
of the learned dynamics (Tables 2 and 3 of the paper).

Each spec is name:model:lam[:t_max[:cap]], for the checkpoint
results/checkpoints/{name}_{dataset}_{lam}.pkl.run{run}.eqx.

    python -m scripts.measure_steps --dataset cifar --arch anode --augment 10 \
        node-anode-aug10:node:0 ait-anode-aug10-cap1.3:ait:0.1:1:1.3

Writes results/steps_{dataset}.csv.
"""

import argparse
import csv
import os

import jax

jax.config.update("jax_enable_x64", False)

import diffrax as dfx  # noqa: E402
import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from ait import AITNeuralODE, NeuralODE  # noqa: E402
from experiments.images.cifar.data import get_loaders as cifar_loaders  # noqa: E402
from experiments.images.img_ode_classifier import ImgODEClassifier  # noqa: E402
from experiments.images.mnist.data import get_loaders as mnist_loaders  # noqa: E402

jax.config.update("jax_enable_x64", False)  # importing experiments turns it on

DATA = {"mnist": (mnist_loaders, 1, 28), "cifar": (cifar_loaders, 3, 32)}
TOLS = (1e-3, 1e-4, 1e-5, 1e-6)


def resolve(ode, tol):
    """The same model with another tolerance and an automatic first step
    (the kinetic-energy state, if any, is dropped)."""
    kw = dict(
        tol=tol,
        dt0=None,
        max_steps=512,
        solver=ode.solver,
        stepsize_controller=dfx.PIDController(rtol=tol, atol=tol),
    )
    if isinstance(ode, AITNeuralODE):
        return AITNeuralODE(ode.f, ode.h, t_max=ode.t_max, readout=ode.readout, **kw)
    return NeuralODE(ode.f, T=ode.T, **kw)


def speeds(m, x0, ts):
    """Mean RMS speed of the field at the times ts, over the images x0."""
    t1 = float(ts[-1])
    ts = jnp.asarray(ts)

    def one(x):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(lambda t, y, a: m.ode.f(t, y)),
            dfx.Dopri5(),
            0.0,
            t1,
            None,
            x,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=dfx.PIDController(rtol=1e-5, atol=1e-5),
            max_steps=1024,
        )
        v = jax.vmap(m.ode.f)(ts, sol.ys)
        return jnp.sqrt(jnp.mean(v**2, axis=(1, 2, 3)))

    return np.asarray(jax.jit(jax.vmap(one))(x0)).mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATA), required=True)
    p.add_argument("--arch", default="anode")
    p.add_argument("--augment", type=int, default=0)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--n", type=int, default=2000, help="test images")
    p.add_argument(
        "--speed-times",
        type=float,
        nargs="*",
        default=None,
        help="times of the speed profile (default: 5 points in [0, T])",
    )
    p.add_argument("specs", nargs="+", help="name:model:lam[:t_max[:cap]]")
    args = p.parse_args()

    loaders, channels, hw = DATA[args.dataset]
    _, test = loaders(500)
    xs, ys = [], []
    for xb, yb in test:
        xs.append(jnp.asarray(xb.numpy()))
        ys.append(np.asarray(yb.numpy()))
        if 500 * len(xs) >= args.n:
            break
    y = np.concatenate(ys)
    run = eqx.filter_jit(lambda q, x: q(x)[:3])

    rows = []
    print(f"{len(y)} test images, run {args.run}")
    print(f"{'model':<36}" + "".join(f"{t:>8g}" for t in TOLS) + "      T     acc  speed")
    for spec in args.specs:
        name, model, lam, *rest = spec.split(":")
        t_max = float(rest[0]) if rest else 1.0
        cap = float(rest[1]) if len(rest) > 1 else None
        lam_s = f"{float(lam):.10f}".rstrip("0").rstrip(".")
        path = f"results/checkpoints/{name}_{args.dataset}_{lam_s}.pkl.run{args.run}.eqx"
        m = ImgODEClassifier(
            jax.random.PRNGKey(0),
            model=model,
            channels=channels,
            hw=hw,
            arch=args.arch,
            augment=args.augment,
            t_max=t_max,
            cap=cap,
        )
        m = eqx.tree_deserialise_leaves(path, m)
        steps = []
        for tol in TOLS:
            mm = eqx.tree_at(lambda q: q.ode, m, resolve(m.ode, tol))
            outs = [run(mm, x) for x in xs]
            steps.append(np.mean(np.concatenate([np.asarray(o[2]) for o in outs])))
            if tol == 1e-3:
                T = np.mean(np.concatenate(
                    [np.broadcast_to(np.asarray(o[1]), len(x)) for o, x in zip(outs, xs)]))
                pred = np.concatenate([np.asarray(o[0]).argmax(-1) for o in outs])
                acc = np.mean(pred == y)
        x0 = xs[0][:64]
        if args.augment:
            x0 = jnp.concatenate([x0, jnp.zeros((64, args.augment, hw, hw))], 1)
        ts = args.speed_times or list(np.linspace(0.0, float(T), 5))
        s = speeds(m, x0, ts)
        label = f"{name} {lam_s}"
        print(f"{label:<36}" + "".join(f"{v:>8.2f}" for v in steps)
              + f"  {T:.3f}  {acc:.4f}  " + " ".join(f"{v:.2f}" for v in s))
        rows.append(dict(name=name, model=model, lam=float(lam), t_max=t_max, cap=cap,
                         T=T, acc=acc,
                         **{f"steps_{t:g}": v for t, v in zip(TOLS, steps)},
                         **{f"speed_t{t:g}": v for t, v in zip(ts, s)}))

    out = os.path.join("results", f"steps_{args.dataset}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
