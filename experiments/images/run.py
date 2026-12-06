import argparse
import os
from dataclasses import dataclass
from typing import Callable

import jax
import optax

from ..training import (
    train_sweep,
    Trainer,
    save_csv,
    base_parser,
    config_from_args,
    ce_loss,
    accuracy,
)
from ..logger import get_logger

from .img_ode_classifier import ARCHS, SOLVERS, ImgODEClassifier
from .mnist.data import get_loaders as mnist_loaders
from .cifar.data import get_loaders as cifar_loaders


@dataclass(frozen=True)
class DatasetSpec:
    channels: int
    hw: int
    get_loaders: Callable


DATASETS = {
    "mnist": DatasetSpec(channels=1, hw=28, get_loaders=mnist_loaders),
    "cifar": DatasetSpec(channels=3, hw=32, get_loaders=cifar_loaders),
}


def main():
    p = base_parser("Image AIT-NODE / NODE")
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--nf", type=int, default=64)
    p.add_argument("--solver", choices=list(SOLVERS), default="dopri5")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=64)
    p.add_argument(
        "--arch",
        choices=ARCHS,
        default="conv",
        help="anode: the ReLU field of Dupont et al. (2019), t before every conv",
    )
    p.add_argument("--augment", type=int, default=0, help="zero channels (ANODE)")
    p.add_argument(
        "--cap", type=float, default=None, help="bound on the field's RMS speed"
    )
    p.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="weight of the kinetic-energy penalty; with lam it sets the speed "
        "sqrt(lam / mu) that the model settles at",
    )
    p.add_argument(
        "--x64",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="64-bit; off by default since 64-bit convolutions are ~10x slower on GPU",
    )
    args = p.parse_args()
    jax.config.update("jax_enable_x64", args.x64)  # experiments/ turns it on

    spec = DATASETS[args.dataset]
    logger = get_logger(args.dataset)
    logger.info(
        f"jax devices: {jax.devices()} | dataset={args.dataset} "
        f"| model={args.model} | lam={args.lam} | {args.solver} tol={args.tol} "
        f"| {'64' if args.x64 else '32'}-bit | arch={args.arch} "
        f"augment={args.augment} cap={args.cap} mu={args.mu} t_max={args.t_max}"
    )

    def model_factory(key):
        return ImgODEClassifier(
            key,
            model=args.model,
            channels=spec.channels,
            nf=args.nf,
            hw=spec.hw,
            t_max=args.t_max,
            time_dependent=args.time_dependent,
            solver=args.solver,
            tol=args.tol,
            max_steps=args.max_steps,
            arch=args.arch,
            augment=args.augment,
            cap=args.cap,
            kinetic=args.mu > 0,
        )

    def loaders_factory(seed):
        return spec.get_loaders(args.batch_size, args.subset, seed=seed)

    trainer = Trainer(
        optax.adam(args.lr),
        task_loss_fn=ce_loss,
        score_fn=accuracy,
        lam=args.lam,
        mu=args.mu,
        log_every=args.log_every,
    )
    lam_str = f"{args.lam:.10f}".rstrip("0").rstrip(".")
    ckpt_dir = os.path.join("results", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    config = config_from_args(args) | dict(
        dataset=args.dataset,
        lam=args.lam,
        batch_size=args.batch_size,
        lr=args.lr,
        t_max=args.t_max,
        nf=args.nf,
        solver=args.solver,
        tol=args.tol,
        max_steps=args.max_steps,
        x64=args.x64,
        subset=args.subset,
    )
    if (args.arch, args.augment, args.cap) != ("conv", 0, None):
        # only when set, so checkpoints of the default model still resume
        config |= dict(arch=args.arch, augment=args.augment, cap=args.cap)
    if args.mu:
        config |= dict(mu=args.mu)
    # the default model keeps its old file names
    name = args.model
    name += "-anode" if args.arch == "anode" else ""
    name += f"-aug{args.augment}" if args.augment else ""
    name += f"-cap{args.cap:g}" if args.cap is not None else ""
    name += f"-ke{args.mu:g}" if args.mu else ""
    name += f"-T{args.t_max:g}" if args.t_max != 1.0 else ""
    rows, _ = train_sweep(
        model_factory,
        loaders_factory,
        config,
        trainer,
        logger,
        checkpoint=os.path.join(
            ckpt_dir, f"{name}_{args.dataset}_{lam_str}.pkl"
        ),
    )

    out_path = os.path.join("results", f"{name}_{args.dataset}_{lam_str}.csv")
    save_csv(rows, out_path, logger)


if __name__ == "__main__":
    main()
