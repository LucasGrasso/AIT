"""Why do the learned stopping rules stop late? Inference-only diagnostics on
every trained AIT, SAIT and prefix model of the reveal experiment, on the test set.

For each model the hidden state is solved to t_max on a grid of times, and
the model's own head is read at every grid time. Per test series:

    ready    the first grid time from which the model's own head stays
             correct to t_max (its own oracle: the earliest a perfect stopping
             rule could stop with this classifier)
    actual   where the model stops: T* (AIT), the median halting time (SAIT:
             the first grid time where the halting probability reaches 1/2),
             t_max (prefix model; its threshold rule is in eval.csv)
    pstar    SAIT only: the median of the optimal halting distribution given
             the model's own head, p*(t) ~ prior(t) exp(-loss_t / beta), on
             the grid (the prior's atom at t_max included), with the loss the
             model was trained on (cross-entropy, or the 0-1 error)

Reading the three together:
    head late (ready late)           -> the classifier is the bottleneck
    head early, pstar early, actual late
                                     -> the hazard doesn't reach the optimum
                                        it is trained for (optimisation)
    head early, pstar late           -> the objective itself waits (prior
                                        rate / beta), not the optimisation

Writes, in results/reveal/diagnostics/:
    head_over_time.csv  per model and run, at every grid time: the head's
                        test accuracy and the fraction of series halted
    stops.csv           per model and run: mean and median of ready / actual /
                        pstar, the fraction read at each, the head's accuracy
                        at each, and the median of each minus tau
    head_vs_tau.csv     the head's accuracy against t - tau
and prints a summary.

    python -m experiments.reveal.diagnose [--grid 0.01] [--runs 0 1] [--tags ait_0.1 ...]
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

from ait import AITNeuralODE, StochasticAIT

from ..logger import get_logger
from ..training import load_model, save_csv
from .data import build
from .model import build_classifier
from .reveal import MODELS_DIR, RESULTS

BATCH = 256
TAU_BINS = np.round(np.arange(-0.3, 0.51, 0.05), 2)  # t - tau


def parts(model):
    """(encoder, field, head, accumulator or hazard or None, kind)."""
    ode = model.ode
    if isinstance(ode, StochasticAIT):
        return model.encoder, ode.f, ode.head, ode, "sait"
    if isinstance(ode, AITNeuralODE):
        return model.encoder, ode.f, model.head, ode, "ait"
    return model.encoder, ode.f, model.head, None, "prefix"


@eqx.filter_jit
def trajectory(model, coeffs, grid, t1):
    """Logits (B, n, classes) and the halting accumulator Lambda or A
    (B, n; zeros for the prefix model) at the grid times, solved to t1 with
    the model's own solver and no stopping event."""
    _, f, head, halting, kind = parts(model)
    ode = model.ode

    def rate(t, z, c):
        if kind == "sait":
            return halting._hazard(t, z, c)
        if kind == "ait":
            return jnp.reshape(halting.h(t, z, c), ())
        return jnp.zeros((), z.dtype)

    def field(t, s, c):
        return (f(t, s[0], c), rate(t, s[0], c))

    def one(z, c):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(field), ode.solver, 0.0, t1, ode.dt0, (z, jnp.zeros((), z.dtype)),
            args=c, saveat=dfx.SaveAt(ts=grid), stepsize_controller=ode.stepsize_controller,
            max_steps=ode.max_steps, throw=False,
        )
        zs, acc = sol.ys
        return jax.vmap(head)(zs), acc

    return jax.vmap(one)(model.initial_state(coeffs), coeffs)


def first_from(mask):
    """Index of the first grid time from which `mask` (B, n) holds to the end
    (n - 1 if it never does)."""
    stays = np.flip(np.cumprod(np.flip(mask, 1), 1), 1).astype(bool)
    return np.where(stays.any(1), stays.argmax(1), mask.shape[1] - 1)


def first_reaching(values, level):
    """Index of the first grid time where values (B, n) >= level (n - 1 if never)."""
    hit = values >= level
    hit[:, -1] = True
    return hit.argmax(1)


def pstar_median(loss, grid, rate, beta):
    """Median grid index of p*(t) ~ prior(t) exp(-loss_t / beta), with an
    exponential prior of rate `rate` truncated at t_max (atom there)."""
    dt = np.gradient(grid)
    log_prior = np.log(rate) - rate * grid + np.log(dt)
    log_prior[-1] = -rate * grid[-1]  # the atom at t_max
    logw = log_prior[None, :] - loss / beta
    w = np.exp(logw - logw.max(1, keepdims=True))
    cdf = np.cumsum(w, 1) / w.sum(1, keepdims=True)
    return first_reaching(cdf, 0.5)


def main():
    p = argparse.ArgumentParser(description="Diagnose the learned stopping rules of a CDE experiment")
    p.add_argument("--grid", type=float, default=0.01, help="time step of the grid")
    p.add_argument("--runs", type=int, nargs="*", default=None, help="only these run indices")
    p.add_argument("--tags", nargs="*", default=None, help="only these settings (tags)")
    args = p.parse_args()
    out_dir = os.path.join(RESULTS, "diagnostics")
    logger = get_logger("reveal-diagnose")
    d = build()
    coeffs, y = d["coeffs_test"], d["y_test"]
    t_end = np.ones(len(y))
    tau = d["tau_test"]

    curves, stops, aligned = [], [], []
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.eqx"))):
        name = os.path.basename(path)[: -len(".eqx")]
        tag, run = name.rsplit("_run", 1)
        if args.runs is not None and int(run) not in args.runs:
            continue
        if args.tags is not None and tag not in args.tags:
            continue
        model, hp = load_model(path, lambda **hp: build_classifier(jax.random.PRNGKey(0), **hp))
        if hp["model"] not in ("ait", "sait", "prefix"):
            continue
        kind = parts(model)[4]
        grid = jnp.asarray(np.round(np.arange(0.0, hp["t_max"] + 1e-9, args.grid), 10))
        outs = [trajectory(model, jnp.asarray(coeffs[i : i + BATCH]), grid, float(hp["t_max"]))
                for i in range(0, len(y), BATCH)]
        logits = np.concatenate([np.asarray(o[0]) for o in outs])  # (n, g, classes)
        accum = np.concatenate([np.asarray(o[1]) for o in outs])  # (n, g)
        grid = np.asarray(grid)
        logp = np.asarray(jax.nn.log_softmax(jnp.asarray(logits), -1))
        loss = -np.take_along_axis(logp, y[:, None, None], 2)[..., 0]
        correct = logits.argmax(-1) == y[:, None]
        n = np.arange(len(y))

        idx = dict(ready=first_from(correct))
        if kind == "sait":
            halted = 1 - np.exp(-accum)
            idx["actual"] = first_reaching(halted, 0.5)
            trained_loss = (~correct).astype(float) if hp.get("hazard_loss") == "error" else loss
            idx["pstar"] = pstar_median(trained_loss, grid, hp["prior_rate"], hp["beta"])
        elif kind == "ait":
            halted = (accum >= 1.0).astype(float)
            idx["actual"] = first_reaching(accum, 1.0)
        else:
            halted = np.zeros_like(accum)
            idx["actual"] = np.full(len(y), len(grid) - 1)

        base = dict(tag=tag, model=kind, run=int(run))
        for j, t in enumerate(grid):
            curves.append(base | dict(t=float(t), acc=correct[:, j].mean(),
                                      halted=halted[:, j].mean()))
        row = dict(base)
        for k, i in idx.items():
            t_stop = grid[i]
            row |= {f"{k}_mean": t_stop.mean(), f"{k}_median": float(np.median(t_stop)),
                    f"{k}_read": float(np.mean(np.minimum(t_stop, t_end) / t_end)),
                    f"{k}_acc": correct[n, i].mean()}
            if tau is not None:
                row[f"{k}_minus_tau"] = float(np.median(t_stop - tau))
        stops.append(row)
        if tau is not None:  # the head's accuracy against t - tau
            rel = grid[None, :] - tau[:, None]
            for b in TAU_BINS:
                near = np.abs(rel - b) < args.grid / 2 + 1e-9
                if near.any():
                    aligned.append(base | dict(t_minus_tau=float(b), acc=correct[near].mean()))
        logger.info(f"diagnosed {name}")

    os.makedirs(out_dir, exist_ok=True)
    save_csv(curves, os.path.join(out_dir, "head_over_time.csv"), logger)
    save_csv(stops, os.path.join(out_dir, "stops.csv"), logger)
    if aligned:
        save_csv(aligned, os.path.join(out_dir, "head_vs_tau.csv"), logger)
    summary(pd.DataFrame(stops), pd.DataFrame(aligned) if aligned else None)


def summary(stops, aligned):
    """Mean over runs per setting."""
    cols = [c for c in stops.columns if c.endswith(("_read", "_acc", "_minus_tau"))]
    table = stops.groupby("tag")[cols].mean().round(3)
    order = ["ready", "actual", "pstar"]
    cols = [f"{k}_{m}" for k in order for m in ("read", "acc", "minus_tau") if f"{k}_{m}" in table]
    pd.set_option("display.width", 220)
    print("\nper setting (mean over runs): fraction read and head accuracy at its own oracle "
          "(ready), where it stops (actual), and SAIT's optimum given its head (pstar)")
    print(table[cols].to_string())
    if aligned is not None:
        wide = aligned.groupby(["tag", "t_minus_tau"])["acc"].mean().unstack().round(2)
        print("\nhead accuracy against t - tau (mean over runs)")
        print(wide.to_string())


if __name__ == "__main__":
    main()
