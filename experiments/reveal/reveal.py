"""Train neural CDE classifiers on the delayed-reveal set with the recipe of
Kidger et al. (2020), over several seeds.

    python -m experiments.reveal.reveal --model node --T 0.5      # fixed prefix
    python -m experiments.reveal.reveal --model ait --lam 0.1
    python -m experiments.reveal.reveal --model prefix            # behind the threshold
    python -m experiments.reveal.reveal --model sait --prior-rate 8 --beta 0.1
    python -m experiments.reveal.reveal --model sait --freeze-classifier --conf-input \
        [--hazard-loss error] --prior-rate 8 --beta 0.1

Tags: node-T<T>, ait_<lam>, prefix, sait[-frozen][-err]-r<r>-b<beta>[-conf].
Writes results/reveal/<tag>.csv (every epoch of every run),
results/reveal/<tag>_summary.csv (one row per run) and every run's model to
models/reveal/<tag>_run<i>.eqx, with its hyperparameters. A frozen-classifier
SAIT run i starts from the classifier of models/reveal/prefix_run<i>.eqx.
"""

import argparse
import os

import jax

from ..logger import get_logger
from ..training import load_model, save_csv, save_model
from ..training.train_sweep import nparams, torch_seed
from . import data
from .model import MODELS, build_classifier, ce_loss, last_accuracy, prefix_loss
from .recipe import PlateauTrainer, PonderObjective, SAITObjective

def paths(ds):
    """(results directory, checkpoint directory) of a dataset module."""
    return os.path.join("results", ds.NAME), os.path.join("models", ds.NAME)


RESULTS, MODELS_DIR = paths(data)


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=MODELS, default="ait")
    p.add_argument("--lam", type=float, default=0.0, help="AIT time penalty")
    p.add_argument("--T", type=float, default=1.0, help="end time of the node model")
    p.add_argument("--beta", type=float, default=0.01, help="SAIT: weight of the KL")
    p.add_argument("--prior-rate", type=float, default=2.0,
                   help="SAIT: rate of the exponential prior on the halting time")
    p.add_argument("--conf-input", action="store_true",
                   help="SAIT: the hazard also sees the classifier's confidence and entropy")
    p.add_argument("--freeze-classifier", action="store_true",
                   help="SAIT: train only the hazard, on the classifier of prefix run i")
    p.add_argument("--hazard-loss", choices=["ce", "error"], default="ce",
                   help="SAIT: the loss in the expected loss; error (0-1) needs "
                        "--freeze-classifier")
    p.add_argument("--t-max", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--grid", type=float, default=0.05, help="time grid of the prefix model")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--head-factor", type=float, default=100.0)
    p.add_argument("--max-epochs", type=int, default=1000)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    return p


def tag(a):
    if a.model == "sait":
        frozen = ("-frozen" if a.freeze_classifier else "") + (
            "-err" if a.hazard_loss == "error" else "")
        return f"sait{frozen}-r{a.prior_rate:g}-b{a.beta:g}{'-conf' if a.conf_input else ''}"
    return {"ait": f"ait_{a.lam:g}", "node": f"node-T{a.T:g}", "prefix": "prefix"}[a.model]


def hyperparams(a, ds=data):
    """What build_classifier needs (and, for SAIT, beta, which the diagnostics
    read), stored in every checkpoint."""
    hp = dict(length=ds.length(), channels=ds.CHANNELS, n_classes=ds.N_CLASSES, model=a.model,
              hidden=a.hidden, width=a.width, depth=a.depth, t_max=a.t_max, tol=a.tol)
    if a.model != "sait":
        return hp | dict(T=a.T, grid=a.grid)
    hp |= dict(prior_rate=a.prior_rate, conf_input=a.conf_input, beta=a.beta)
    if a.freeze_classifier:
        hp["freeze_classifier"] = True
    if a.hazard_loss != "ce":
        hp["hazard_loss"] = a.hazard_loss
    return hp


def build(key, **hp):
    return build_classifier(key, **hp)


def trainer(a):
    if a.model == "sait":
        objective = SAITObjective(ce_loss, last_accuracy, beta=a.beta, prior_rate=a.prior_rate)
    else:
        objective = PonderObjective(prefix_loss if a.model == "prefix" else ce_loss,
                                    last_accuracy, lam=a.lam if a.model == "ait" else 0.0)
    return PlateauTrainer(objective, lr=a.lr, head_factor=a.head_factor,
                          max_epochs=a.max_epochs, log_every=a.log_every)


def from_prefix(model, run, a, models_dir=MODELS_DIR):
    """A frozen-classifier SAIT starts from prefix run `run`'s classifier."""
    path = os.path.join(models_dir, f"prefix_run{run}.eqx")
    if not os.path.exists(path):
        raise SystemExit(f"--freeze-classifier needs the trained prefix model {path}")
    prefix, hp = load_model(path, lambda **hp: build(jax.random.PRNGKey(0), **hp))
    if (hp["hidden"], hp["width"], hp["depth"]) != (a.hidden, a.width, a.depth):
        raise SystemExit(f"{path} has another architecture: {hp}")
    return model.with_classifier(prefix.encoder, prefix.ode.f, prefix.head)


def main(ds=data):
    """Train on the dataset module `ds` (this module's `data`: the reveal set)."""
    results_dir, models_dir = paths(ds)
    p = parser()
    a = p.parse_args()
    if a.model == "sait" and a.lam != 0.0:
        p.error("SAIT has no time penalty: set its time scale with --prior-rate")
    if a.freeze_classifier and a.model != "sait":
        p.error("--freeze-classifier needs --model sait")
    if a.hazard_loss != "ce" and not a.freeze_classifier:
        p.error("--hazard-loss error needs --freeze-classifier (it has no gradient)")
    name, hp = tag(a), hyperparams(a, ds)
    logger = get_logger(f"{ds.NAME}-{name}")
    logger.info(f"{name} | {vars(a)} | jax devices {jax.devices()}")
    fit = trainer(a)
    root = jax.random.PRNGKey(a.seed)
    rows, summaries = [], []
    for run in range(a.runs):
        # the third key is unused; kept so the seeds match the published runs
        model_key, data_key, _ = jax.random.split(jax.random.fold_in(root, run), 3)
        model = build(model_key, **hp)
        if a.freeze_classifier:
            model = from_prefix(model, run, a, models_dir)
        logger.info(f"=== run {run + 1}/{a.runs} | params {nparams(model):,} ===")
        model, run_rows, summary = fit.fit(model, ds.get_loaders(a.batch_size, torch_seed(data_key)),
                                           a.model, run, logger)
        rows += run_rows
        extra = (dict(prior_rate=a.prior_rate, beta=a.beta, conf_input=a.conf_input)
                 if a.model == "sait" else dict(lam=a.lam if a.model == "ait" else 0.0, T=a.T))
        summaries.append(summary | extra)
        os.makedirs(models_dir, exist_ok=True)
        save_model(os.path.join(models_dir, f"{name}_run{run}.eqx"), model, hp)
    save_csv(rows, os.path.join(results_dir, f"{name}.csv"), logger)
    save_csv(summaries, os.path.join(results_dir, f"{name}_summary.csv"), logger)


if __name__ == "__main__":
    main()
