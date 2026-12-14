"""The training recipe of Kidger et al. (2020) for the neural CDE classifiers of
the reveal experiment, with the objectives it trains on.

An objective has
    loss(model, x, y)     -> (scalar to minimise, dict of batch values)
    evaluate(model, x, y) -> dict of batch sums (divided by the number of
                             samples by the trainer)
    objective(means)      -> the validation objective of the plateau rule
"""

import time
from abc import ABC, abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax


def to_jax(xb, yb):
    return jnp.asarray(xb.numpy()), jnp.asarray(yb.numpy())


class Trainer(ABC):
    def __init__(self, objective, log_every=10):
        self.objective = objective
        self.log_every = log_every

    @eqx.filter_jit
    def train_step(self, model, opt_state, optimizer, x, y):
        (_, aux), grads = eqx.filter_value_and_grad(
            lambda m: self.objective.loss(m, x, y), has_aux=True
        )(model)
        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
        )
        return eqx.apply_updates(model, updates), opt_state, aux

    @eqx.filter_jit
    def eval_step(self, model, x, y):
        return self.objective.evaluate(model, x, y)

    def evaluate(self, model, loader):
        """Means over the loader of the objective's evaluate() sums."""
        sums, n = {}, 0
        for xb, yb in loader:
            x, y = to_jax(xb, yb)
            for k, v in self.eval_step(model, x, y).items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n += y.shape[0]
        return {k: v / n for k, v in sums.items()}

    @abstractmethod
    def fit(self, model, loaders, name, run, logger):
        """loaders: the experiment's tuple of loaders, training first."""


# the recipe of Kidger et al. (2020, App. D) for CharacterTrajectories
PLATEAU, DECAY, THRESHOLD = 10, 0.1, 1e-4
STAGNATION = 50


class PlateauTrainer(Trainer):
    """The training recipe of Kidger et al. (2020, App. D, D.2):

    - Adam, learning rate `lr`; the model's final linear layer (`model.head`)
      uses a `head_factor` times larger learning rate (they use 10-100x).
    - The learning rate is divided by 10 when the validation objective hasn't
      improved for 10 epochs (relative threshold 1e-4, as PyTorch's
      ReduceLROnPlateau).
    - Training stops when the training loss or the training accuracy hasn't
      improved for 50 epochs, or after `max_epochs`.
    - The weights kept are those with the best validation accuracy; they are
      evaluated on the test set at the end.
    """

    def __init__(self, objective, lr=1e-3, head_factor=100.0, max_epochs=1000, log_every=10):
        super().__init__(objective, log_every)
        self.lr, self.head_factor, self.max_epochs = lr, head_factor, max_epochs

    def make_optimizer(self, model):
        """Adam with a larger learning rate on the head, then a global factor
        that the plateau rule lowers."""
        params = eqx.filter(model, eqx.is_inexact_array)
        labels = jax.tree.map(lambda _: "body", params)
        labels = eqx.tree_at(lambda m: (m.head.weight, m.head.bias), labels, ("head", "head"))
        return optax.chain(
            # labels passed as a function: an equinox module is callable, and
            # optax would otherwise call it
            optax.multi_transform(
                {"body": optax.adam(self.lr), "head": optax.adam(self.lr * self.head_factor)},
                lambda _: labels,
            ),
            optax.inject_hyperparams(optax.scale)(step_size=1.0),
        )

    @staticmethod
    def set_decay(opt_state, factor):
        inject = opt_state[1]
        hp = dict(inject.hyperparams, step_size=jnp.asarray(factor))
        return (opt_state[0], inject._replace(hyperparams=hp))

    def metrics(self, means):
        """Renames evaluate()'s means as reported: loss, acc, T, steps, objective."""
        return dict(loss=means["task"], acc=means["score"], T=means["T"], steps=means["steps"],
                    objective=self.objective.objective(means))

    def fit(self, model, loaders, name, run, logger):
        train_loader, val_loader, test_loader = loaders
        optimizer = self.make_optimizer(model)
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        best = dict(acc=-1.0, model=model, epoch=-1)
        val_best, since_val = np.inf, 0
        train_loss_best, train_acc_best, since_loss, since_acc = np.inf, -1.0, 0, 0
        decay, rows = 1.0, []
        for epoch in range(self.max_epochs):
            t0, task_sum, correct, n = time.time(), 0.0, 0.0, 0
            for xb, yb in train_loader:
                x, y = to_jax(xb, yb)
                model, opt_state, aux = self.train_step(model, opt_state, optimizer, x, y)
                task_sum += float(aux["task"]) * y.shape[0]
                correct += float(aux["correct"])
                n += y.shape[0]
            train_loss, train_acc = task_sum / n, correct / n
            val = self.metrics(self.evaluate(model, val_loader))

            if val["acc"] > best["acc"]:
                best = dict(acc=val["acc"], model=model, epoch=epoch)
            if val["objective"] < val_best * (1 - THRESHOLD):
                val_best, since_val = val["objective"], 0
            else:
                since_val += 1
                if since_val >= PLATEAU:
                    decay *= DECAY
                    opt_state = self.set_decay(opt_state, decay)
                    since_val = 0
            since_loss = 0 if train_loss < train_loss_best * (1 - THRESHOLD) else since_loss + 1
            since_acc = 0 if train_acc > train_acc_best else since_acc + 1
            train_loss_best = min(train_loss_best, train_loss)
            train_acc_best = max(train_acc_best, train_acc)

            rows.append(dict(run=run, model=name, epoch=epoch, lr=self.lr * decay,
                             train_loss=train_loss, train_acc=train_acc,
                             **{f"val_{k}": v for k, v in val.items()}))
            if epoch % self.log_every == 0:
                logger.info(f"ep {epoch:03d} | train {train_acc:.4f} | val {val['acc']:.4f} "
                            f"| T* {val['T']:.3f} | steps {val['steps']:.1f} "
                            f"| lr {self.lr * decay:.0e} | {time.time() - t0:.1f}s")
            if since_loss >= STAGNATION or since_acc >= STAGNATION:
                break

        test = self.metrics(self.evaluate(best["model"], test_loader))
        summary = dict(run=run, model=name, epochs=epoch + 1, best_epoch=best["epoch"],
                       val_acc=best["acc"], **{f"test_{k}": v for k, v in test.items()})
        logger.info(f"stopped after {epoch + 1} epochs; best epoch {best['epoch']} "
                    f"(val {best['acc']:.4f}): test {test['acc']:.4f}, T* {test['T']:.3f}, "
                    f"steps {test['steps']:.1f}")
        return best["model"], rows, summary


class PonderObjective:
    """For models returning (out, T, steps[, E]):

        task_loss(out, y) + lam mean(T) [+ mu mean(E)]

    lam = 0 for fixed-time NODEs; the kinetic term only when the model returns
    the kinetic energy E (kinetic=True). score(out, y) -> (sum, count)."""

    def __init__(self, task_loss, score, lam=0.0, mu=0.0):
        self.task_loss, self.score = task_loss, score
        self.lam, self.mu = lam, mu

    def loss(self, model, x, y):
        res = model(x)
        out, T = res[0], res[1]
        task = self.task_loss(out, y)
        ponder = self.lam * T.mean()
        loss = task + ponder
        kinetic = jnp.array(0.0)
        if len(res) > 3:
            kinetic = self.mu * res[3].mean()
            loss = loss + kinetic
        return loss, dict(task=task, ponder=ponder, kinetic=kinetic,
                          correct=self.score(out, y)[0])

    def evaluate(self, model, x, y):
        out, T, steps = model(x)[:3]
        return dict(task=self.task_loss(out, y) * y.shape[0], score=self.score(out, y)[0],
                    T=T.sum(), steps=steps.sum())

    def objective(self, means):
        """The validation objective from evaluate()'s means."""
        return means["task"] + self.lam * means["T"]

    def columns(self):
        """Hyperparameters reported in every row of the results."""
        return {"mu": self.mu} if self.mu else {}


class SAITObjective:
    """For StochasticAIT models (with a loss_terms(x, y) method and a
    prediction model(x) -> (out, T, steps)), as in PonderNet:

        E_tau[loss] + beta KL(p || prior)

    (no time penalty: see ait.sait). evaluate() scores the test-time prediction
    (stopping where the halting probability reaches 1/2): task_loss(out, y),
    score(out, y), its stopping time and solver steps. prior_rate is only
    reported in the results."""

    def __init__(self, task_loss, score, beta=0.01, prior_rate=None):
        self.task_loss, self.score = task_loss, score
        self.beta, self.prior_rate = beta, prior_rate

    def loss(self, model, x, y):
        terms = model.loss_terms(x, y)
        task = terms["task"].mean()
        kl = self.beta * terms["kl"].mean()
        aux = dict(task=task, kl=kl)
        if "metric" in terms:  # e.g. the expected number correct, for the trainer
            aux["correct"] = terms["metric"].sum()
        return task + kl, aux

    def evaluate(self, model, x, y):
        out, T, steps = model(x)
        return dict(task=self.task_loss(out, y) * y.shape[0], score=self.score(out, y)[0],
                    T=T.sum(), steps=steps.sum())

    def objective(self, means):
        return means["task"]

    def columns(self):
        return {"prior_rate": self.prior_rate, "beta": self.beta}
