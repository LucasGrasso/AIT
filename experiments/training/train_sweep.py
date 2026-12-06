import os
import pickle

import jax
import equinox as eqx


def nparams(model):
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return sum(x.size for x in leaves)


def torch_seed(key):
    """torch's DataLoader Generator wants a Python int, not a JAX key."""
    return int(jax.random.randint(key, (), 0, 2**31 - 1))


def _save_progress(path, config, rows, n_done):
    """Write atomically, so a crash mid-write keeps the previous checkpoint."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(config=config, rows=rows, n_done=n_done), f)
    os.replace(tmp, path)


def _load_progress(path, config, logger):
    if path is None or not os.path.exists(path):
        return [], 0
    with open(path, "rb") as f:
        state = pickle.load(f)
    # more runs may be added later; everything else must match
    same = lambda c: {k: v for k, v in c.items() if k != "runs"}
    if same(state["config"]) != same(config):
        raise ValueError(
            f"{path} was saved with {state['config']}, not {config}: "
            "delete it to start over"
        )
    logger.info(f"resuming from {path}: {state['n_done']} run(s) done")
    return state["rows"], state["n_done"]


def train_sweep(
    model_factory, loaders_factory, config, trainer, logger, checkpoint=None
):
    """Runs `config['runs']` trains with different seeds, same hyperparams.

    model_factory(key)    -> model(x) -> (out, T, steps)
    loaders_factory(seed) -> (train_loader, test_loader)
    trainer               -> Trainer instance
    config: dict{runs, seed, epochs, model}
    checkpoint: optional path. After every finished run, the rows so far are
      pickled there and the model saved next to it (path + ".run{i}.eqx"); a
      rerun with the same config (the number of runs may grow) skips the
      finished runs. Each run's keys depend only on its index, so a resumed
      sweep matches an uninterrupted one.
    """
    root = jax.random.PRNGKey(config["seed"])
    all_rows, n_done = _load_progress(checkpoint, config, logger)
    models = []
    for run_idx in range(config["runs"]):
        model_key, data_key, train_key = jax.random.split(
            jax.random.fold_in(root, run_idx), 3
        )
        model = model_factory(model_key)
        if run_idx < n_done:
            model = eqx.tree_deserialise_leaves(f"{checkpoint}.run{run_idx}.eqx", model)
            models.append(model)
            continue
        logger.info(
            f"=== run {run_idx + 1}/{config['runs']} | params {nparams(model):,} ==="
        )
        train_loader, test_loader = loaders_factory(torch_seed(data_key))
        model, rows = trainer.fit(
            model,
            train_loader,
            test_loader,
            config["epochs"],
            config["model"],
            run_idx,
            logger,
            key=train_key,
        )
        all_rows.extend(rows)
        models.append(model)
        if checkpoint is not None:
            eqx.tree_serialise_leaves(f"{checkpoint}.run{run_idx}.eqx", model)
            _save_progress(checkpoint, config, all_rows, run_idx + 1)
    return all_rows, models
