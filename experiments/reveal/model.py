"""Neural CDE classifiers for the delayed-reveal set,

    dz/dt = g(z) dX/dt,   z(0) = W X(0),   logits = head(z(T)),

with g a ReLU MLP (3 hidden layers of width 32 in Kidger et al. 2020,
App. D.2) whose output goes through tanh, which bounds how fast the hidden
state can change. Time is the data's own time: stopping at T means the model
has read the series up to T (plus at most one sample of interpolation
look-ahead).

    ait:    AIT halting unit on z (and t), endpoint readout z(T*)
    node:   fixed prefix: integrate to a fixed T and classify z(T)
    prefix: integrate to t_max and classify z(t) on a time grid, trained on the
            mean loss over the grid; at test time it can stop at any grid time
            (the confidence-threshold baseline, see evaluate.py)
    sait:   Stochastic AIT (CDESAITClassifier): a hazard on z and t (and, with
            conf_input, the classifier's confidence and entropy), trained on
            the expected loss over the halting time; at test time it stops
            where the halting probability reaches q
"""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from ait import AITNeuralODE, CDEField, NeuralODE, ODEFn, StochasticAIT, path_start

from ..mlp_model import MLPHaltUnit

MODELS = ("ait", "node", "prefix", "sait")
SAIT_H_MIN = 1e-6  # keeps the hazard's log finite


def cde_field(key, length, channels, hidden, width, depth):
    """g(z) dX/dt with g a ReLU MLP whose output goes through tanh."""
    g = eqx.nn.MLP(hidden, hidden * channels, width, depth, activation=jax.nn.relu,
                   final_activation=jax.nn.tanh, key=key)
    return CDEField(g, hidden, length, channels)


class CDEClassifier(eqx.Module):
    """coeffs (B, L-1, 4 C) -> (logits, T, steps); prefix: logits (B, n_grid, classes)."""

    encoder: eqx.nn.Linear
    ode: AITNeuralODE | NeuralODE
    head: eqx.nn.Linear
    model: str = eqx.field(static=True)

    def __init__(self, key, length, channels, n_classes, model="ait", hidden=32, width=32,
                 depth=3, T=1.0, t_max=1.0, tol=1e-3, grid=0.05, max_steps=4096):
        if model == "sait":
            raise ValueError("SAIT is CDESAITClassifier (see build_classifier)")
        kf, kh, ke, kc = jax.random.split(key, 4)
        f = cde_field(kf, length, channels, hidden, width, depth)
        # dopri5 as in Kidger et al.; they don't state the tolerance for this task
        solve = dict(tol=tol, max_steps=max_steps, solver=dfx.Dopri5())
        if model == "ait":
            halt = MLPHaltUnit(kh, hidden, t_max, width=width)
            self.ode = AITNeuralODE(f, halt, t_max=t_max, readout="endpoint", **solve)
        elif model == "node":
            self.ode = NeuralODE(f, T=T, **solve)
        elif model == "prefix":
            self.ode = NeuralODE(f, T=t_max, dense=True, save_interval=grid, **solve)
        else:
            raise ValueError(f"model must be one of {MODELS}")
        self.encoder = eqx.nn.Linear(channels, hidden, key=ke)
        self.head = eqx.nn.Linear(hidden, n_classes, key=kc)
        self.model = model

    def initial_state(self, coeffs):
        return jax.vmap(self.encoder)(path_start(coeffs).astype(self.encoder.weight.dtype))

    def __call__(self, coeffs):
        z0 = self.initial_state(coeffs)
        if self.model == "prefix":
            zs, ts, steps = self.ode(z0, coeffs)  # zs: (B, n_grid, hidden)
            logits = jax.vmap(jax.vmap(self.head))(zs)
            return logits, ts[:, -1], steps
        z, T, steps = self.ode(z0, coeffs)
        T = jnp.broadcast_to(T, (z.shape[0],))
        return jax.vmap(self.head)(z), T, steps


class CDEHazard(ODEFn):
    """SAIT's hazard rate: softplus(MLP([z, t] or [z, t, confidence, entropy]))
    + h_min, the confidence and entropy of the classifier's softmax at z (passed
    in as `readout`, the logits). It starts at about init_rate everywhere."""

    mlp: eqx.nn.MLP
    conf_input: bool = eqx.field(static=True)
    h_min: float = eqx.field(static=True)

    def __init__(self, key, hidden, width=32, conf_input=False, init_rate=1.0, h_min=SAIT_H_MIN):
        in_dim = hidden + 1 + (2 if conf_input else 0)
        mlp = eqx.nn.MLP(in_dim, 1, width, 1, activation=jnp.tanh, key=key)
        last = mlp.layers[-1]
        bias = jnp.full_like(last.bias, jnp.log(jnp.expm1(init_rate)))
        self.mlp = eqx.tree_at(lambda m: (m.layers[-1].weight, m.layers[-1].bias), mlp,
                               (last.weight * 0.1, bias))
        self.conf_input, self.h_min = conf_input, h_min

    def __call__(self, t, z, args=None, readout=None):
        x = [z, jnp.reshape(t, (1,)).astype(z.dtype)]
        if self.conf_input:
            logp = jax.nn.log_softmax(readout)
            p = jnp.exp(logp)
            x.append(jnp.stack([p.max(), -(p * logp).sum()]).astype(z.dtype))
        return jax.nn.softplus(self.mlp(jnp.concatenate(x)))[0] + self.h_min


def ce_one(logits, y):
    """The cross-entropy of one sample, inside SAIT's solve."""
    return -jax.nn.log_softmax(logits)[y]


def correct_one(logits, y):
    return (logits.argmax() == y).astype(logits.dtype)


def error_one(logits, y):
    """The 0-1 error of one sample: 0 if the top class is right, 1 if not. It
    has no gradient, so it can only train the hazard (frozen classifier)."""
    return (logits.argmax() != y).astype(logits.dtype)


HAZARD_LOSSES = {"ce": ce_one, "error": error_one}


class CDESAITClassifier(eqx.Module):
    """A neural CDE classifier with Stochastic AIT: the same encoder, field and
    head as CDEClassifier, the head being SAIT's readout.

    model(coeffs, q=0.5) -> (logits, T, steps), stopping where the halting
    probability reaches q; loss_terms(coeffs, y) -> SAIT's training terms, with
    the expected accuracy over the halting time as `metric`.

    freeze_classifier=True stops the gradient through the encoder, field and
    head, so training only moves the hazard: with the classifier taken from a
    trained prefix model (see CDEExperiment.init_model), this asks whether a
    learned halting rule can match the confidence threshold on the threshold's
    own classifier.

    hazard_loss is the loss inside SAIT's expected loss: "ce" (cross-entropy,
    the default) or "error" (the 0-1 error, frozen classifier only). With the
    error, the optimal halting distribution rewards the head being right rather
    than confident."""

    encoder: eqx.nn.Linear
    ode: StochasticAIT
    model: str = eqx.field(static=True)
    freeze_classifier: bool = eqx.field(static=True)

    def __init__(self, key, length, channels, n_classes, hidden=32, width=32, depth=3,
                 t_max=1.0, tol=1e-3, prior_rate=2.0, conf_input=False, max_steps=4096,
                 model="sait", freeze_classifier=False, hazard_loss="ce", **unused):
        if hazard_loss != "ce" and not freeze_classifier:
            raise ValueError("a hazard loss without a gradient needs freeze_classifier")
        kf, kh, ke, kc = jax.random.split(key, 4)
        f = cde_field(kf, length, channels, hidden, width, depth)
        h = CDEHazard(kh, hidden, width, conf_input, init_rate=prior_rate)
        head = eqx.nn.Linear(hidden, n_classes, key=kc)
        self.ode = StochasticAIT(f, h, head, HAZARD_LOSSES[hazard_loss], t_max=t_max,
                                 prior_rate=prior_rate,
                                 tol=tol, max_steps=max_steps, solver=dfx.Dopri5(),
                                 metric=correct_one, readout_feedback=conf_input)
        self.encoder = eqx.nn.Linear(channels, hidden, key=ke)
        self.model = model
        self.freeze_classifier = freeze_classifier

    @property
    def head(self):  # the trainer gives the head its own learning rate
        return self.ode.head

    def with_classifier(self, encoder, f, head):
        """This model with another classifier (encoder, CDE field, head), e.g.
        a prefix model's."""
        return eqx.tree_at(lambda m: (m.encoder, m.ode.f, m.ode.head), self, (encoder, f, head))

    def _frozen(self):
        """This model, with no gradient through the classifier if frozen
        (Adam then leaves those parameters where they are)."""
        if not self.freeze_classifier:
            return self
        stop = lambda t: jax.tree.map(
            lambda a: jax.lax.stop_gradient(a) if eqx.is_inexact_array(a) else a, t)
        return self.with_classifier(stop(self.encoder), stop(self.ode.f), stop(self.ode.head))

    def initial_state(self, coeffs):
        return jax.vmap(self.encoder)(path_start(coeffs).astype(self.encoder.weight.dtype))

    def loss_terms(self, coeffs, y):
        m = self._frozen()
        return m.ode.loss_terms(m.initial_state(coeffs), y, coeffs)

    def __call__(self, coeffs, q=0.5):
        return self.ode(self.initial_state(coeffs), coeffs, q=q)


def build_classifier(key, **hp):
    """The classifier a checkpoint's hyperparameters describe."""
    if hp.get("model") == "sait":
        return CDESAITClassifier(key, **hp)
    hp = {k: v for k, v in hp.items() if k not in ("prior_rate", "conf_input")}
    return CDEClassifier(key, **hp)


def ce_loss(logits, y):
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


def prefix_loss(logits, y):
    """Mean cross-entropy over the time grid, for the prefix model."""
    y = jnp.broadcast_to(y[:, None], logits.shape[:2])
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


def last_accuracy(logits, y):
    """Accuracy at the end of the grid (prefix model) or of the solve."""
    if logits.ndim == 3:
        logits = logits[:, -1]
    return (logits.argmax(-1) == y).sum(), y.shape[0]
