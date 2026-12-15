"""Does AIT's input-dependent halting time matter? Controls on the trained
AIT models of CharacterTrajectories (test set, endpoint readout), at inference,
by replacing every series' halting time T* and reading the state there:

    real      the model's own T* (self-check: reproduces its accuracy to within
              2 test series; the model is read with the same solver steps)
    mean      every series stops at the mean T* of the model
    shuffle   every series gets the T* of another series (a random permutation,
              so the distribution of stopping times is kept and its link to the
              input is broken); averaged over --perms permutations

If accuracy and reading are the same under `mean` and `shuffle`, the
input-dependent part of T* contributes nothing: AIT has found a fixed time.
Also reported, per model: the spread of T*, and its rank correlation with the
time each character ends (a T* that only follows the length of the character
reads each one to its end, or a fixed fraction of it).

Writes results/chartraj/controls.csv (one row per model, condition and
permutation) and prints the summary over runs.

    python -m experiments.chartraj.controls [--perms 5]
"""

import argparse
import glob
import os

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..logger import get_logger
from ..reveal.evaluate import batches, read_fraction, run_model
from ..reveal.model import build_classifier
from ..reveal.reveal import paths
from ..training import load_model, save_csv
from . import data

T_MIN = 1e-6  # the solver needs t1 > t0


@eqx.filter_jit
def at_times(model, coeffs, T):
    """Logits and accepted solver steps of the model's own system, read until T
    (per series) instead of until the halting event. The state is the AIT
    system's (x, accumulated halting, mean field), so the solver takes the same
    steps as the model's own solve: the trained model depends on them."""
    ode = model.ode
    z0 = model.initial_state(coeffs)

    def one(x0, c, t):
        state0 = (x0, jnp.zeros(()), jnp.zeros_like(x0))
        sol = dfx.diffeqsolve(
            dfx.ODETerm(ode._vector_field), ode.solver, 0.0, t, ode.dt0, state0, args=c,
            stepsize_controller=ode.stepsize_controller, max_steps=ode.max_steps,
            saveat=dfx.SaveAt(t1=True), throw=False,
        )
        return sol.ys[0][-1], sol.stats["num_steps"]

    x, steps = jax.vmap(one)(z0, coeffs, jnp.maximum(T, T_MIN))
    return jax.vmap(model.head)(x), steps


def evaluate_at(model, coeffs, y, t_end, T):
    outs = [at_times(model, c, jnp.asarray(t)) for c, t in
            zip(batches(coeffs), batches(T))]
    logits = np.concatenate([np.asarray(o[0]) for o in outs])
    steps = np.concatenate([np.asarray(o[1]) for o in outs])
    return dict(acc=float((logits.argmax(-1) == y).mean()), T_mean=float(T.mean()),
                read_mean=read_fraction(T, t_end), steps_mean=float(steps.mean()))


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--perms", type=int, default=5, help="shuffles per model")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    results_dir, models_dir = paths(data)
    logger = get_logger("chartraj-controls")
    d = data.build()
    coeffs, y = d["coeffs_test"], d["y_test"]
    t_end = data.split_end_times(d, "test")
    rng = np.random.default_rng(a.seed)
    rows = []
    for path in sorted(glob.glob(os.path.join(models_dir, "ait_*_run*.eqx"))):
        name = os.path.basename(path)[: -len(".eqx")]
        tag, run = name.rsplit("_run", 1)
        model, hp = load_model(path, lambda **hp: build_classifier(jax.random.PRNGKey(0), **hp))
        lam = float(tag[4:])
        logits, T, _ = run_model(model, coeffs)
        own = dict(acc=float((logits.argmax(-1) == y).mean()))
        base = dict(lam=lam, run=int(run))
        stats = dict(T_sd=float(T.std()), rho_T_tend=spearman(T, t_end))
        real = evaluate_at(model, coeffs, y, t_end, T)
        rows.append(base | stats | dict(condition="real", perm=0, **real, model_acc=own["acc"]))
        rows.append(base | stats | dict(condition="mean", perm=0, **evaluate_at(
            model, coeffs, y, t_end, np.full_like(T, T.mean()))))
        for k in range(a.perms):
            rows.append(base | stats | dict(condition="shuffle", perm=k, **evaluate_at(
                model, coeffs, y, t_end, rng.permutation(T))))
        logger.info(f"{name}: own {own['acc']:.4f}, re-read {real['acc']:.4f}, "
                    f"mean {rows[-a.perms - 1]['acc']:.4f}, "
                    f"shuffle {np.mean([r['acc'] for r in rows[-a.perms:]]):.4f}")
    save_csv(rows, os.path.join(results_dir, "controls.csv"), logger)
    summary(pd.DataFrame(rows))


def summary(df):
    """Per lambda, the mean over runs (per run, the shuffles are averaged first)."""
    per_run = df.groupby(["lam", "run", "condition"])[["acc", "read_mean", "steps_mean"]].mean()
    cols = per_run.groupby(["lam", "condition"]).mean().unstack("condition")
    print("\nmean over runs, test set (acc, fraction read, solver steps):")
    for lam in cols.index:
        print(f"lambda {lam:g}")
        for cond in ("real", "mean", "shuffle"):
            print(f"  {cond:8s} acc {cols.loc[lam, ('acc', cond)] * 100:5.1f}  "
                  f"read {cols.loc[lam, ('read_mean', cond)]:.2f}  "
                  f"steps {cols.loc[lam, ('steps_mean', cond)]:5.1f}")
    acc = per_run["acc"].unstack("condition")
    gap = (acc["real"] - acc["shuffle"]).groupby("lam").agg(["mean", "std"]) * 100
    print("\nreal - shuffle accuracy (points), mean and sd over runs:")
    print(gap.round(2).to_string())
    stats = df.drop_duplicates(["lam", "run"]).groupby("lam")[["T_sd", "rho_T_tend"]].mean()
    print("\nspread of T* and its rank correlation with the end time of the character:")
    print(stats.round(3).to_string())


if __name__ == "__main__":
    main()
