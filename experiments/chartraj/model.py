"""Neural CDE classifiers for CharacterTrajectories.

    dz/dt = g(z) dX/dt,   z(0) = W X(0),   logits = head(z(T))

X is the interpolated path (see data.py), passed to the vector field as the
solver `args`, so the ODE classes of the library are used unchanged. Time is
the data's own time: stopping at T means the model has read the series up to
T (plus at most one sample of interpolation look-ahead), so T can't be traded
for speed as in a plain NODE.

    ait:    AIT halting unit on z (and t), endpoint readout z(T*)
    node:   fixed prefix: integrate to a fixed T and classify z(T)
    prefix: integrate to t_max and classify z(t) on a time grid, trained on the
            mean loss over the grid; at test time it can stop at any grid time
            (the confidence-threshold baseline, see evaluate.py)
"""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from ait import AITNeuralODE, NeuralODE
from ait.odefn import ODEFn
from ..mlp_model import MLPHaltUnit
from .data import CHANNELS, N_CLASSES

MODELS = ("ait", "node", "prefix")


def split_coeffs(coeffs):
    """(..., L-1, 4 C) -> the four (..., L-1, C) arrays CubicInterpolation takes."""
    return tuple(jnp.split(coeffs, 4, axis=-1))


class CDEField(ODEFn):
    """g(z) dX/dt with g a ReLU MLP (3 hidden layers of width 32 in Kidger et
    al. 2020, App. D.2) whose output goes through tanh, which bounds how fast
    the hidden state can change."""

    mlp: eqx.nn.MLP
    hidden: int = eqx.field(static=True)
    length: int = eqx.field(static=True)

    def __init__(self, key, hidden, length, width=32, depth=3):
        self.mlp = eqx.nn.MLP(
            hidden,
            hidden * CHANNELS,
            width,
            depth,
            activation=jax.nn.relu,
            final_activation=jax.nn.tanh,
            key=key,
        )
        self.hidden, self.length = hidden, length

    def __call__(self, t, z, coeffs):
        ts = jnp.linspace(0.0, 1.0, self.length, dtype=z.dtype)
        path = dfx.CubicInterpolation(ts, split_coeffs(coeffs.astype(z.dtype)))
        g = self.mlp(z).reshape(self.hidden, CHANNELS)
        return g @ path.derivative(t)


class CDEClassifier(eqx.Module):
    """coeffs (B, L-1, 4 C) -> (logits, T, steps); prefix: logits (B, n_grid, classes)."""

    encoder: eqx.nn.Linear
    ode: AITNeuralODE | NeuralODE
    head: eqx.nn.Linear
    model: str = eqx.field(static=True)

    def __init__(
        self,
        key,
        length,
        model="ait",
        hidden=32,
        width=32,
        depth=3,
        T=1.0,
        t_max=1.0,
        tol=1e-3,
        grid=0.05,
        max_steps=4096,
    ):
        kf, kh, ke, kc = jax.random.split(key, 4)
        f = CDEField(kf, hidden, length, width, depth)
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
        self.encoder = eqx.nn.Linear(CHANNELS, hidden, key=ke)
        self.head = eqx.nn.Linear(hidden, N_CLASSES, key=kc)
        self.model = model

    def initial_state(self, coeffs):
        x0 = split_coeffs(coeffs)[3][:, 0]  # the constant term at t_0 is X(0)
        return jax.vmap(self.encoder)(x0.astype(self.encoder.weight.dtype))

    def __call__(self, coeffs):
        z0 = self.initial_state(coeffs)
        if self.model == "prefix":
            zs, ts, steps = self.ode(z0, coeffs)  # zs: (B, n_grid, hidden)
            logits = jax.vmap(jax.vmap(self.head))(zs)
            return logits, ts[:, -1], steps
        z, T, steps = self.ode(z0, coeffs)
        T = jnp.broadcast_to(T, (z.shape[0],))
        return jax.vmap(self.head)(z), T, steps


def prefix_loss(logits, y):
    """Mean cross-entropy over the time grid, for the prefix model."""
    y = jnp.broadcast_to(y[:, None], logits.shape[:2])
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


def last_accuracy(logits, y):
    """Accuracy at the end of the grid (prefix model) or of the solve."""
    if logits.ndim == 3:
        logits = logits[:, -1]
    return (logits.argmax(-1) == y).sum(), y.shape[0]
