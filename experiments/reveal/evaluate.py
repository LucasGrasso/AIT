"""Accuracy, fraction of each series read and solver steps of every trained
model of the reveal experiment, on the validation and test sets.

    ait_{lam}:   halts at T* (per series)
    sait-...:    stops where the halting probability reaches q, for a sweep
                 of q (method: the SAIT tag; setting: q)
    node-T{T}:   reads a fixed prefix of length T
    prefix:      threshold: stops at the first grid time where the softmax
                 confidence reaches tau, for a sweep of tau (or at t_max);
                 oracle: stops at the first grid time after which the
                 prediction stays correct (a bound no causal rule can beat)
                 Steps are those of a solve from 0 to the stopping time.

`read` is the mean fraction of each series read (every series ends at t = 1).

Writes, in results/reveal/:
    eval.csv     one row per method, setting, run and split
    matched.csv  the threshold matched to each AIT setting and SAIT q on validation
    halting.npz  per test series: the label, length, AIT's T* (ait_<lam>_run<i>),
                 SAIT's stopping times (<sait tag>_q<q>_run<i>), the
                 threshold's and the oracle's (threshold<tau>_run<i>,
                 oracle_run<i>), and the reveal time tau

    python -m experiments.reveal.evaluate
"""

import glob
import os

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..logger import get_logger
from ..training import load_model, save_csv
from . import data
from .model import build_classifier
from .reveal import paths

TAUS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01)  # 1.01: never stop
QS = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)  # SAIT: stop when P(halted) reaches q
BATCH = 256


@eqx.filter_jit
def forward(model, coeffs):
    return model(coeffs)


@eqx.filter_jit
def forward_q(model, coeffs, q):
    return model(coeffs, q=q)


@eqx.filter_jit
def steps_to(model, coeffs, t1):
    """Accepted solver steps of the CDE from 0 to t1 (per series)."""
    ode = model.ode
    z0 = model.initial_state(coeffs)

    def one(z, c, t):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(ode._vector_field), ode.solver, 0.0, t, ode.dt0, z, args=c,
            stepsize_controller=ode.stepsize_controller, max_steps=ode.max_steps,
            saveat=dfx.SaveAt(t1=True), throw=False,
        )
        return sol.stats["num_steps"]

    return jax.vmap(one)(z0, coeffs, t1)


def batches(a):
    for i in range(0, len(a), BATCH):
        yield jnp.asarray(a[i : i + BATCH])


def run_model(model, coeffs, q=None):
    outs = [forward(model, c) if q is None else forward_q(model, c, q) for c in batches(coeffs)]
    return tuple(np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(3))


def sait_rows(model, coeffs, y, t_end, base, method):
    """SAIT's test-time rule for every q. Returns (rows, {name: stopping times})."""
    rows, stops = [], {}
    for q in QS:
        logits, T, steps = run_model(model, coeffs, q)
        rows.append(base | dict(method=method, setting=q, acc=(logits.argmax(-1) == y).mean(),
                                T_mean=T.mean(), read_mean=read_fraction(T, t_end),
                                steps_mean=steps.mean()))
        stops[f"q{q:g}"] = T
    return rows, stops


def solve_steps(model, coeffs, t_stop):
    return np.concatenate([np.asarray(steps_to(model, c, t)) for c, t in
                           zip(batches(coeffs), batches(t_stop))])


def read_fraction(T, t_end=1.0):
    return float(np.mean(np.minimum(T, t_end) / t_end))


def prefix_rows(model, coeffs, y, t_end, base):
    """The confidence threshold for every tau, and the oracle, on the prefix
    model. Returns (rows, {name: stopping times})."""
    logits, _, _ = run_model(model, coeffs)  # (n, grid, classes)
    grid = np.append(np.arange(0.0, model.ode.T, model.ode.save_interval), model.ode.T)
    p = jax.nn.softmax(jnp.asarray(logits), -1)
    conf, pred = np.asarray(p.max(-1)), np.asarray(p.argmax(-1))
    n = np.arange(len(y))

    def row(method, setting, idx):
        t_stop = grid[idx]
        return base | dict(method=method, setting=setting, acc=(pred[n, idx] == y).mean(),
                           T_mean=t_stop.mean(), read_mean=read_fraction(t_stop, t_end),
                           steps_mean=solve_steps(model, coeffs, t_stop).mean()), t_stop

    rows, stops = [], {}
    for tau in TAUS:
        hit = conf >= tau
        hit[:, -1] = True  # stop at t_max at the latest
        r, stops[f"threshold{tau:g}"] = row("threshold", tau, hit.argmax(1))
        rows.append(r)
    # oracle: the first grid time from which the prediction is correct at every later time
    correct = pred == y[:, None]
    stays = np.flip(np.cumprod(np.flip(correct, 1), 1), 1).astype(bool)
    idx = np.where(stays.any(1), stays.argmax(1), len(grid) - 1)
    r, stops["oracle"] = row("oracle", 0.0, idx)
    rows.append(r)
    return rows, stops


LEARNED = ("ait", "sait")  # the learned stopping rules, matched to the threshold


def matched_rows(rows):
    """For every learned rule (AIT setting, SAIT tag and q) and run, the
    confidence threshold with the smallest tau whose validation accuracy is at
    least the rule's (never stopping early if none is), both evaluated on the
    test set."""
    def get(method, split, run, setting=None):
        return [r for r in rows if r["method"] == method and r["split"] == split
                and r["run"] == run and (setting is None or np.isclose(r["setting"], setting))]

    out = []
    for a in (r for r in rows if r["method"].startswith(LEARNED) and r["split"] == "val"):
        val = sorted(get("threshold", "val", a["run"]), key=lambda r: r["setting"])
        if not val:
            continue
        ok = [r["setting"] for r in val if r["acc"] >= a["acc"] - 1e-12]
        tau = ok[0] if ok else max(TAUS)
        t = get("threshold", "test", a["run"], tau)[0]
        rule = get(a["method"], "test", a["run"], a["setting"])[0]
        out.append(dict(method=a["method"], setting=a["setting"], run=a["run"], tau=tau,
                        acc=rule["acc"], read=rule["read_mean"], steps=rule["steps_mean"],
                        thr_acc=t["acc"], thr_read=t["read_mean"], thr_steps=t["steps_mean"]))
    return out


def main(ds=data):
    """Evaluate every checkpoint of the dataset module `ds`."""
    results_dir, models_dir = paths(ds)
    logger = get_logger(f"{ds.NAME}-eval")
    d = ds.build()
    rows, halting = [], {}
    for path in sorted(glob.glob(os.path.join(models_dir, "*.eqx"))):
        name = os.path.basename(path)[: -len(".eqx")]
        tag, run = name.rsplit("_run", 1)
        model, hp = load_model(path, lambda **hp: build_classifier(jax.random.PRNGKey(0), **hp))
        for split in ("val", "test"):
            coeffs, y = d[f"coeffs_{split}"], d[f"y_{split}"]
            t_end = ds.split_end_times(d, split)
            base = dict(run=int(run), split=split)
            if hp["model"] in ("prefix", "sait"):
                if hp["model"] == "prefix":
                    r, stops = prefix_rows(model, coeffs, y, t_end, base)
                else:  # the method is the tag (each SAIT setting is swept over q)
                    r, stops = sait_rows(model, coeffs, y, t_end, base, tag)
                    stops = {f"{tag}_{k}": v for k, v in stops.items()}
                rows += r
                if split == "test":
                    halting |= {f"{k}_run{run}": v for k, v in stops.items()}
                continue
            logits, T, steps = run_model(model, coeffs)
            method, setting = ("ait", hp.get("lam", float(tag[4:]))) if hp["model"] == "ait" else (
                "fixed", hp["T"])
            rows.append(base | dict(method=method, setting=setting,
                                    acc=(logits.argmax(-1) == y).mean(),
                                    T_mean=T.mean(), read_mean=read_fraction(T, t_end),
                                    steps_mean=steps.mean()))
            if method == "ait" and split == "test":
                halting[f"{tag}_run{run}"] = T
        logger.info(f"evaluated {name}")
    if "tau_test" in d:
        halting["tau"] = d["tau_test"]
    else:  # series of different lengths: their number of samples and the time each one ends
        halting["len"] = d["len_test"]
        halting["t_end"] = ds.split_end_times(d, "test")
    save_csv(rows, os.path.join(results_dir, "eval.csv"), logger)
    save_csv(matched_rows(rows), os.path.join(results_dir, "matched.csv"), logger)
    np.savez(os.path.join(results_dir, "halting.npz"), y=d["y_test"], **halting)


if __name__ == "__main__":
    main()
