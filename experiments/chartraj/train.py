"""The training recipe of Kidger et al. (2020, App. D, D.2) for CharacterTrajectories.

- Adam, learning rate 1e-3, batch 32; the final linear layer (head) uses a
  `head_factor` times larger learning rate (they use 10-100x).
- The learning rate is divided by 10 when the validation loss hasn't improved
  for 10 epochs (relative threshold 1e-4, as PyTorch's ReduceLROnPlateau).
- Training stops when the training loss or the training accuracy hasn't
  improved for 50 epochs, or after 1000 epochs.
- The weights kept are those with the best validation accuracy.

For AIT the loss and the validation loss include the time penalty lam * T*.
"""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..training import to_jax

PLATEAU, DECAY, THRESHOLD = 10, 0.1, 1e-4
STAGNATION = 50


def make_optimizer(model, lr, head_factor):
    """Adam with a larger learning rate on the head, then a global factor that
    the plateau rule lowers."""
    params = eqx.filter(model, eqx.is_inexact_array)
    labels = jax.tree.map(lambda _: "body", params)
    labels = eqx.tree_at(lambda m: (m.head.weight, m.head.bias), labels, ("head", "head"))
    return optax.chain(
        # labels passed as a function: an equinox module is callable, and optax
        # would otherwise call it
        optax.multi_transform(
            {"body": optax.adam(lr), "head": optax.adam(lr * head_factor)}, lambda _: labels
        ),
        optax.inject_hyperparams(optax.scale)(step_size=1.0),
    )


def set_decay(opt_state, factor):
    inject = opt_state[1]
    hp = dict(inject.hyperparams, step_size=jnp.asarray(factor))
    return (opt_state[0], inject._replace(hyperparams=hp))


class RecipeTrainer:
    def __init__(self, task_loss_fn, score_fn, lam=0.0, lr=1e-3, head_factor=100.0,
                 max_epochs=1000, log_every=10):
        self.task_loss_fn, self.score_fn = task_loss_fn, score_fn
        self.lam, self.lr, self.head_factor = lam, lr, head_factor
        self.max_epochs, self.log_every = max_epochs, log_every

    @eqx.filter_jit
    def train_step(self, model, opt_state, optimizer, x, y):
        def loss_fn(m):
            out, T, _ = m(x)
            task = self.task_loss_fn(out, y)
            return task + self.lam * T.mean(), (task, self.score_fn(out, y)[0])

        (loss, (task, correct)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        return eqx.apply_updates(model, updates), opt_state, task, correct

    @eqx.filter_jit
    def eval_step(self, model, x, y):
        out, T, steps = model(x)
        return (self.task_loss_fn(out, y) * y.shape[0], self.score_fn(out, y)[0],
                T.sum(), steps.sum())

    def evaluate(self, model, loader):
        sums, n = np.zeros(4), 0
        for xb, yb in loader:
            x, y = to_jax(xb, yb)
            sums += np.array([float(v) for v in self.eval_step(model, x, y)])
            n += y.shape[0]
        task, correct, T, steps = sums / n
        return dict(loss=task, acc=correct, T=T, steps=steps, objective=task + self.lam * T)

    def fit(self, model, train_loader, val_loader, test_loader, name, run, logger):
        optimizer = make_optimizer(model, self.lr, self.head_factor)
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        best = dict(acc=-1.0, model=model, epoch=-1)
        val_best, since_val = np.inf, 0
        train_loss_best, train_acc_best, since_loss, since_acc = np.inf, -1.0, 0, 0
        decay, rows = 1.0, []
        for epoch in range(self.max_epochs):
            t0, task_sum, correct, n = time.time(), 0.0, 0.0, 0
            for xb, yb in train_loader:
                x, y = to_jax(xb, yb)
                model, opt_state, task, c = self.train_step(model, opt_state, optimizer, x, y)
                task_sum += float(task) * y.shape[0]
                correct += float(c)
                n += y.shape[0]
            train_loss, train_acc = task_sum / n, correct / n
            val = self.evaluate(model, val_loader)

            if val["acc"] > best["acc"]:
                best = dict(acc=val["acc"], model=model, epoch=epoch)
            if val["objective"] < val_best * (1 - THRESHOLD):
                val_best, since_val = val["objective"], 0
            else:
                since_val += 1
                if since_val >= PLATEAU:
                    decay *= DECAY
                    opt_state = set_decay(opt_state, decay)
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

        test = self.evaluate(best["model"], test_loader)
        summary = dict(run=run, model=name, epochs=epoch + 1, best_epoch=best["epoch"],
                       val_acc=best["acc"], **{f"test_{k}": v for k, v in test.items()})
        logger.info(f"stopped after {epoch + 1} epochs; best epoch {best['epoch']} "
                    f"(val {best['acc']:.4f}): test {test['acc']:.4f}, T* {test['T']:.3f}, "
                    f"steps {test['steps']:.1f}")
        return best["model"], rows, summary
