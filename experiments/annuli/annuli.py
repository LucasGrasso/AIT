import os

import jax
import optax

from ..training import (
    train_sweep,
    Trainer,
    save_csv,
    save_model,
    base_parser,
    config_from_args,
    smooth_l1_loss,
    sign_accuracy,
)
from ..logger import get_logger

from .model import build_model
from .data import get_loaders


def resolve_variant(model, readout, time_dependent, prior_rate=None, beta=None):
    """Name of the model variant. Anything but the plain NODE or AIT is kept
    apart from the main results and plots: the AIT ablations in ablation/,
    SAIT in sait/."""
    if model == "node":
        name = "node"
    elif model == "sait":
        name = f"sait-r{prior_rate:g}-b{beta:g}"
    else:
        name = "ait" if readout in (None, "meanfield") else "ait-endpoint"
    if not time_dependent:
        name += "-notime"
    return name


def main():
    p = base_parser("Annuli (ANODE gd) AIT-NODE / SAIT / NODE", model_choices=("ait", "node", "sait"))
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--n-inner-train", type=int, default=1000)
    p.add_argument("--n-outer-train", type=int, default=2000)
    p.add_argument("--n-inner-test", type=int, default=1000)
    p.add_argument("--n-outer-test", type=int, default=2000)
    p.add_argument(
        "--readout",
        choices=["meanfield", "endpoint"],
        default=None,
        help="AIT only; default meanfield",
    )
    p.add_argument("--beta", type=float, default=0.01, help="SAIT: weight of the KL")
    p.add_argument(
        "--prior-rate",
        type=float,
        default=2.0,
        help="SAIT: rate of the exponential prior on the halting time",
    )
    args = p.parse_args()

    if args.model != "ait" and args.readout:
        p.error("--readout needs --model ait")
    if args.model == "sait":
        args.lam = 0.0  # SAIT has no time penalty: the prior rate sets its time scale
    variant = resolve_variant(
        args.model, args.readout, args.time_dependent, args.prior_rate, args.beta
    )
    subdir = "" if variant == args.model else ("sait" if args.model == "sait" else "ablation")

    logger = get_logger(f"annuli{args.dim}d")
    logger.info(
        f"jax devices: {jax.devices()} | dim={args.dim} "
        f"| model={variant} | lam={args.lam}"
    )

    hyperparams = dict(
        dim=args.dim,
        model=args.model,
        width=args.width,
        t_max=args.t_max,
        time_dependent=args.time_dependent,
    )
    if args.model == "ait":
        hyperparams["readout"] = args.readout
    if args.model == "sait":
        hyperparams["prior_rate"] = args.prior_rate

    def model_factory(key):
        return build_model(key, **hyperparams)

    def loaders_factory(seed):
        return get_loaders(
            args.batch_size,
            d=args.dim,
            n_inner_train=args.n_inner_train,
            n_outer_train=args.n_outer_train,
            n_inner_test=args.n_inner_test,
            n_outer_test=args.n_outer_test,
            seed=seed,
        )

    trainer = Trainer(
        optax.adam(args.lr),
        task_loss_fn=smooth_l1_loss,
        score_fn=sign_accuracy,
        lam=args.lam,
        beta=args.beta if args.model == "sait" else None,
        log_every=args.log_every,
    )
    rows, models = train_sweep(
        model_factory,
        loaders_factory,
        config_from_args(args) | {"model": variant},
        trainer,
        logger,
    )

    lam_str = f"{args.lam:.10f}".rstrip("0").rstrip(".")
    tag = f"{variant}_annuli{args.dim}d" + ("" if args.model == "sait" else f"_{lam_str}")
    save_csv(rows, os.path.join("results", subdir, f"{tag}.csv"), logger)

    # checkpoint the best run: highest final-epoch score, then lowest loss
    last = max(r["epoch"] for r in rows)
    finals = [r for r in rows if r["epoch"] == last]
    best = max(finals, key=lambda r: (r["test_score"], -r["test_task_loss"]))
    os.makedirs(os.path.join("models", subdir), exist_ok=True)
    ckpt = os.path.join("models", subdir, f"{tag}.eqx")
    save_model(ckpt, models[best["run"]], hyperparams)
    logger.info(
        f"saved best run {best['run']} (score {best['test_score']:.4f}) -> {ckpt}"
    )


if __name__ == "__main__":
    main()
