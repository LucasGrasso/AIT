"""Train neural CDE classifiers on CharacterTrajectories with the recipe of
Kidger et al. (2020), see train.py.

    python -m experiments.chartraj.run --model ait --lam 0.1
    python -m experiments.chartraj.run --model node --T 0.475   # fixed prefix
    python -m experiments.chartraj.run --model prefix           # threshold baseline
    python -m experiments.chartraj.run --model ponder --prior-rate 2 --beta 0.01

Writes results/chartraj/{tag}.csv (every epoch), {tag}_summary.csv (best
weights per run, with test metrics) and models/{tag}_run{i}.eqx.
"""

import os

import equinox as eqx
import jax

from ..logger import get_logger
from ..training import base_parser, ce_loss, save_csv
from ..training.train_sweep import nparams, torch_seed
from .data import get_loaders, length
from .model import MODELS, CDEClassifier, last_accuracy, prefix_loss
from .ponder import PonderCDE, make_ponder_loss, ponder_accuracy
from .train import RecipeTrainer

RESULTS = os.path.join("results", "chartraj")


def tag(args):
    if args.model == "ait":
        return f"ait_{args.lam:g}"
    if args.model == "node":
        return f"node-T{args.T:g}"
    if args.model == "ponder":
        name = f"ponder_r{args.prior_rate:g}_b{args.beta:g}"
        name += f"_lam{args.lam:g}" if args.lam else ""
        return name + ("-conf" if args.conf_input else "")
    return "prefix"


def main():
    p = base_parser("Neural CDE on CharacterTrajectories", model_choices=MODELS + ("ponder",))
    p.add_argument("--T", type=float, default=1.0, help="end time of the node model")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--grid", type=float, default=0.05, help="time grid of the prefix model")
    p.add_argument("--head-factor", type=float, default=100.0)
    p.add_argument("--max-epochs", type=int, default=1000)
    p.add_argument("--prior-rate", type=float, default=2.0,
                   help="ponder: rate of the exponential prior on the halting time")
    p.add_argument("--beta", type=float, default=0.01, help="ponder: weight of the KL to the prior")
    p.add_argument("--conf-input", action="store_true",
                   help="ponder: the hazard also sees the classifier's confidence and entropy")
    p.set_defaults(batch_size=32, runs=5, lam=0.0)
    args = p.parse_args()
    name = tag(args)
    logger = get_logger(f"chartraj-{name}")
    L = length()
    logger.info(f"{name} | {vars(args)}")

    ponder = args.model == "ponder"
    trainer = RecipeTrainer(
        task_loss_fn=(make_ponder_loss(args.beta) if ponder
                      else prefix_loss if args.model == "prefix" else ce_loss),
        score_fn=ponder_accuracy if ponder else last_accuracy,
        lam=args.lam if args.model in ("ait", "ponder") else 0.0,
        lr=args.lr,
        head_factor=args.head_factor,
        max_epochs=args.max_epochs,
        log_every=args.log_every,
    )
    model_dir = os.path.join(RESULTS, "models")
    os.makedirs(model_dir, exist_ok=True)
    root = jax.random.PRNGKey(args.seed)
    rows, summaries = [], []
    for run in range(args.runs):
        model_key, data_key, _ = jax.random.split(jax.random.fold_in(root, run), 3)
        if ponder:
            model = PonderCDE(model_key, L, hidden=args.hidden, width=args.width,
                              depth=args.depth, t_max=args.t_max, tol=args.tol,
                              prior_rate=args.prior_rate, conf_input=args.conf_input)
        else:
            model = CDEClassifier(model_key, L, model=args.model, hidden=args.hidden,
                                  width=args.width, depth=args.depth, T=args.T,
                                  t_max=args.t_max, tol=args.tol, grid=args.grid)
        logger.info(f"=== run {run + 1}/{args.runs} | params {nparams(model):,} ===")
        train, val, test = get_loaders(args.batch_size, args.subset, torch_seed(data_key))
        model, r, s = trainer.fit(model, train, val, test, args.model, run, logger)
        rows += r
        summaries.append(s | dict(lam=trainer.lam, T=args.T, prior_rate=args.prior_rate,
                                  beta=args.beta, conf_input=args.conf_input))
        eqx.tree_serialise_leaves(os.path.join(model_dir, f"{name}_run{run}.eqx"), model)
    save_csv(rows, os.path.join(RESULTS, f"{name}.csv"), logger)
    save_csv(summaries, os.path.join(RESULTS, f"{name}_summary.csv"), logger)


if __name__ == "__main__":
    main()
