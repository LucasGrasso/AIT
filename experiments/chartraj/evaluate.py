"""Accuracy, fraction of the series read and solver steps of every trained
model, on the validation and test sets.

    ait_{lam}:   halts at T* (per series)
    node-T{T}:   reads a fixed prefix of length T
    prefix:      stops at the first grid time where the softmax confidence
                 reaches tau, for a sweep of tau (or at t_max); its steps are
                 those of a solve from 0 to that time
    ponder_*:    continuous PonderNet (ponder.py): stops at the first data
                 sample where the halting probability reaches q, for a sweep
                 of q; steps of the test-time solve (hidden state and hazard)
                 from 0 to that time

Besides T (absolute time, 1 = the longest character), `read` is the fraction
of each character read, min(T, t_end) / t_end, averaged: after a character
ends the path is constant, so time past t_end reads nothing.

Writes results/chartraj/eval.csv (one row per method, setting, run, split),
results/chartraj/matched.csv (the threshold matched to each AIT model on
validation, see matched_rows) and results/chartraj/halting.npz (per-series T* of the AIT models, test set).

    python -m experiments.chartraj.evaluate
"""

import glob
import os
import re

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..logger import get_logger
from ..training import save_csv
from .data import build, end_times
from .model import CDEClassifier
from .ponder import PonderCDE
from .run import RESULTS

MODELS_DIR = os.path.join(RESULTS, "models")
QS = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)
TAUS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01)  # 1.01: never stop
BATCH = 256


def ponder_kwargs(name):
    m = re.match(r"ponder_r([0-9.e-]+)_b[0-9.e-]+(?:_lam[0-9.e-]+)?(-conf)?_run", name)
    return dict(prior_rate=float(m.group(1)), conf_input=m.group(2) is not None)


def load(path, length):
    name = os.path.basename(path)
    if name.startswith("ponder_"):
        template = PonderCDE(jax.random.PRNGKey(0), length, **ponder_kwargs(name))
        return eqx.tree_deserialise_leaves(path, template)
    if name.startswith("ait_"):
        template = CDEClassifier(jax.random.PRNGKey(0), length, model="ait")
    elif name.startswith("node-T"):
        T = float(re.match(r"node-T([0-9.]+)_run", name).group(1))
        template = CDEClassifier(jax.random.PRNGKey(0), length, model="node", T=T)
    else:
        template = CDEClassifier(jax.random.PRNGKey(0), length, model="prefix")
    return eqx.tree_deserialise_leaves(path, template)


@eqx.filter_jit
def forward(model, coeffs):
    return model(coeffs)


@eqx.filter_jit
def steps_to(model, coeffs, t1):
    """Accepted solver steps of the CDE from 0 to t1 (per series)."""
    ode = model.ode
    z0 = model.initial_state(coeffs)

    def one(z, c, t):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(ode._vector_field),
            ode.solver,
            0.0,
            t,
            ode.dt0,
            z,
            args=c,
            stepsize_controller=ode.stepsize_controller,
            max_steps=ode.max_steps,
            saveat=dfx.SaveAt(t1=True),
            throw=False,
        )
        return sol.stats["num_steps"]

    return jax.vmap(one)(z0, coeffs, t1)


def batches(coeffs):
    for i in range(0, len(coeffs), BATCH):
        yield jnp.asarray(coeffs[i : i + BATCH])


def run_model(model, coeffs):
    outs = [forward(model, c) for c in batches(coeffs)]
    return tuple(np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(3))


def read_fraction(T, t_end):
    return float(np.mean(np.minimum(T, t_end) / t_end))


def threshold_rows(model, coeffs, y, t_end, base):
    """The confidence-threshold rule on the prefix model, for every tau."""
    logits, _, _ = run_model(model, coeffs)  # (n, grid, classes)
    grid = np.append(np.arange(0.0, model.ode.T, model.ode.save_interval), model.ode.T)
    p = jax.nn.softmax(jnp.asarray(logits), -1)
    conf, pred = np.asarray(p.max(-1)), np.asarray(p.argmax(-1))
    rows = []
    for tau in TAUS:
        hit = conf >= tau
        hit[:, -1] = True  # stop at t_max at the latest
        idx = hit.argmax(1)
        t_stop = grid[idx]
        correct = pred[np.arange(len(y)), idx] == y
        steps = np.concatenate(
            [np.asarray(steps_to(model, c, jnp.asarray(t))) for c, t in
             zip(batches(coeffs), np.array_split(t_stop, range(BATCH, len(y), BATCH)))]
        )
        rows.append(base | dict(setting=tau, acc=correct.mean(), T_mean=t_stop.mean(),
                                read_mean=read_fraction(t_stop, t_end),
                                steps_mean=steps.mean()))
    return rows


def ponder_rows(model, coeffs, y, t_end, base):
    """The test-time rule of the ponder model, for every q."""
    infer, steps_fn = eqx.filter_jit(model.infer), eqx.filter_jit(model.steps_to)
    zs, lams = zip(*[infer(c) for c in batches(coeffs)])
    zs, lams = jnp.concatenate(zs), jnp.concatenate(lams)
    grid = model.grid()
    rows = []
    for q in QS:
        logits, idx = model.stop_logits(zs, lams, q)
        t_stop = grid[np.asarray(idx)]
        steps = np.concatenate(
            [np.asarray(steps_fn(c, jnp.asarray(t))) for c, t in
             zip(batches(coeffs), np.array_split(t_stop, range(BATCH, len(y), BATCH)))]
        )
        rows.append(base | dict(setting=q, acc=(np.asarray(logits).argmax(-1) == y).mean(),
                                T_mean=t_stop.mean(), read_mean=read_fraction(t_stop, t_end),
                                steps_mean=steps.mean()))
    return rows


def matched_rows(rows):
    """For every AIT setting and run, the confidence threshold with the
    smallest tau whose validation accuracy is at least the AIT model's (never
    stopping early if none is), both evaluated on the test set (Table 5)."""
    def get(method, split, run, setting=None):
        return [r for r in rows if r["method"] == method and r["split"] == split
                and r["run"] == run and (setting is None or np.isclose(r["setting"], setting))]

    out = []
    for a in (r for r in rows if r["method"] == "ait" and r["split"] == "val"):
        val = sorted(get("threshold", "val", a["run"]), key=lambda r: r["setting"])
        if not val:
            continue
        ok = [r["setting"] for r in val if r["acc"] >= a["acc"] - 1e-12]
        tau = ok[0] if ok else max(TAUS)
        t = get("threshold", "test", a["run"], tau)[0]
        ait = get("ait", "test", a["run"], a["setting"])[0]
        out.append(dict(lam=a["setting"], run=a["run"], tau=tau,
                        ait_acc=ait["acc"], ait_read=ait["read_mean"], ait_steps=ait["steps_mean"],
                        thr_acc=t["acc"], thr_read=t["read_mean"], thr_steps=t["steps_mean"]))
    return out


def main():
    logger = get_logger("chartraj-eval")
    d = build()
    length = int(d["length"])
    rows, halting = [], {}
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.eqx"))):
        name = os.path.basename(path)[: -len(".eqx")]
        tag, run = name.rsplit("_run", 1)
        model = load(path, length)
        for split in ("val", "test"):
            coeffs, y = d[f"coeffs_{split}"], d[f"y_{split}"]
            t_end = end_times(d[f"len_{split}"], length)
            base = dict(run=int(run), split=split)
            if tag.startswith("ponder_"):
                rows += ponder_rows(model, coeffs, y, t_end, base | dict(method=tag))
                continue
            if tag == "prefix":
                rows += threshold_rows(model, coeffs, y, t_end, base | dict(method="threshold"))
                continue
            logits, T, steps = run_model(model, coeffs)
            method, setting = ("ait", float(tag[4:])) if tag.startswith("ait_") else (
                "fixed", float(tag[6:]))
            rows.append(base | dict(method=method, setting=setting,
                                    acc=(logits.argmax(-1) == y).mean(),
                                    T_mean=T.mean(), read_mean=read_fraction(T, t_end),
                                    steps_mean=steps.mean()))
            if method == "ait" and split == "test":
                halting[f"{tag}_run{run}"] = T
        logger.info(f"evaluated {name}")
    save_csv(rows, os.path.join(RESULTS, "eval.csv"), logger)
    save_csv(matched_rows(rows), os.path.join(RESULTS, "matched.csv"), logger)
    np.savez(os.path.join(RESULTS, "halting.npz"), y=d["y_test"], len=d["len_test"],
             **halting)


if __name__ == "__main__":
    main()
