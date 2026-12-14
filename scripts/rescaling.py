"""The time-rescaling argument on trained annuli models: speeding up the vector
field (and AIT's halting rate) by c, f_c(x, s) = c f(x, c s), integrates the
same trajectory in 1/c of the time. The outputs and the adaptive solver's
steps should not change, while the integration time shrinks by 1/c and the
field's speed grows by c.

    uv run --no-sync python -m scripts.rescaling [annuli1d] [--lam 0.01] [--models-dir models]
        [--out results/rescaling_annuli1d.csv]

Prints a table and writes it as CSV.
"""

import argparse
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import experiments  # noqa: F401  (enables 64-bit, as in training)
from ait import AITNeuralODE, NeuralODE, ODEFn
from experiments.annuli.data import gd
from experiments.annuli.model import VecODEModel
from experiments.training import load_model, save_csv
from experiments.logger import get_logger

SPEEDUPS = (1.0, 2.0, 4.0, 10.0)


class Rescaled(ODEFn):
    """c g(c t, x): g run c times faster."""

    g: ODEFn
    c: float = eqx.field(static=True)

    def __call__(self, t, x, args=None):
        return self.c * self.g(self.c * t, x, args)


def rescale(model, c):
    """The same model with its field (and halting rate) c times faster; the
    first solver step shrinks by c too, as time does."""
    ode = model.ode
    same = dict(tol=ode.tol, dt0=ode.dt0 / c, max_steps=ode.max_steps, solver=ode.solver,
                stepsize_controller=ode.stepsize_controller)
    if isinstance(ode, AITNeuralODE):
        faster = AITNeuralODE(Rescaled(ode.f, c), Rescaled(ode.h, c), t_max=ode.t_max,
                              readout=ode.readout, **same)
    else:
        faster = NeuralODE(Rescaled(ode.f, c), T=ode.T / c, **same)
    return eqx.tree_at(lambda m: m.ode, model, faster)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("experiment", nargs="?", default="annuli1d", choices=["annuli1d"],
                   help="the 1D annuli models (the only ones it uses)")
    p.add_argument("--lam", type=float, default=0.01, help="the AIT model")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--out", default=os.path.join("results", "rescaling_annuli1d.csv"))
    args = p.parse_args()
    x, _ = gd(1000, 2000, d=1, rng=12345)
    x = jnp.asarray(x)
    build = lambda **hp: VecODEModel(jax.random.PRNGKey(0), **hp)
    rows = []
    for name, file in (("node", "node_annuli1d_0.eqx"),
                       (f"ait_{args.lam:g}", f"ait_annuli1d_{args.lam:g}.eqx")):
        path = os.path.join(args.models_dir, file)
        model, _ = load_model(path, build)
        base = None
        for c in SPEEDUPS:
            m = rescale(model, c)
            out, T, steps = m(x)
            speed = jnp.sqrt(jnp.mean(jax.vmap(lambda z: m.ode.f(0.0, z) ** 2)(x)))
            out = np.asarray(out)
            T = np.broadcast_to(np.asarray(T), (len(x),))
            base = out if base is None else base
            rows.append(dict(model=name, c=c, T_mean=float(T.mean()),
                             steps_mean=float(np.asarray(steps).mean()),
                             rms_speed_t0=float(speed),
                             max_output_change=float(np.abs(out - base).max())))
    for r in rows:
        print(f"{r['model']:10s} c={r['c']:4g}  T {r['T_mean']:.4f}  steps {r['steps_mean']:.2f}  "
              f"speed(t=0) {r['rms_speed_t0']:.3f}  max |output change| {r['max_output_change']:.1e}")
    save_csv(rows, args.out, get_logger("rescaling"))


if __name__ == "__main__":
    main()
