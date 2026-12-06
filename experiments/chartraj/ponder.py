"""Continuous-time PonderNet: a neural CDE that halts at a random time with a
learned hazard rate (Banino et al. 2021, "PonderNet", in continuous time).

The halting unit gives a hazard rate h(z_t, t) > 0. With

    Lambda(t) = int_0^t h ds,    S(t) = exp(-Lambda(t)),    p(t) = h(z_t, t) S(t),

the halting time tau has density p on [0, T_max] and an atom S(T_max) at
T_max. Training minimises the expected loss under that distribution,

    L = int_0^T_max p(t) l(head(z_t), y) dt + S(T_max) l(head(z_T_max), y)
        + beta KL(p || prior) + lam E[tau],

so the classifier is trained at every time, weighted by where it is likely to
stop, and the halting unit gets gradient from the whole trajectory (unlike
AIT, whose only signal is dL/dT* at one point). The prior is exponential with
rate `prior_rate`, truncated at T_max (the continuous analogue of PonderNet's
geometric prior), and E[tau] = int_0^T_max S dt.

All integrals are solved with the hidden state in one ODE solve. The loss
needs y; instead of passing it into the solve, the cross-entropy is
accumulated for all classes, J_c = int p(t) (-log softmax(head(z_t))_c) dt,
and the loss picks J_y (N_CLASSES extra scalars, cheap next to the CDE).

At test time the model stops deterministically at the first data sample where
the halting probability 1 - S(t) reaches q, i.e. Lambda(t) >= -log(1 - q),
or at T_max; sweeping q gives an accuracy / earliness curve from one model.
The stopping rule only uses the path up to t, so it is causal as AIT's.
"""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .data import CHANNELS, N_CLASSES
from .model import CDEField, split_coeffs

EPS = 1e-6


class HazardUnit(eqx.Module):
    """h(z, t) = softplus(MLP([z, t, (confidence, entropy)])) > 0."""

    mlp: eqx.nn.MLP
    conf_input: bool = eqx.field(static=True)

    def __init__(self, key, hidden, width=32, conf_input=False, init_rate=1.0):
        in_dim = hidden + 1 + (2 if conf_input else 0)
        mlp = eqx.nn.MLP(in_dim, 1, width, 1, activation=jnp.tanh, key=key)
        # start at a hazard of about init_rate everywhere
        last = mlp.layers[-1]
        bias = jnp.full_like(last.bias, jnp.log(jnp.expm1(init_rate)))
        self.mlp = eqx.tree_at(lambda m: (m.layers[-1].weight, m.layers[-1].bias), mlp,
                               (last.weight * 0.1, bias))
        self.conf_input = conf_input

    def __call__(self, t, z, logp):
        x = [z, jnp.reshape(t, (1,)).astype(z.dtype)]
        if self.conf_input:
            p = jnp.exp(logp)
            x.append(jnp.stack([p.max(), -(p * logp).sum()]))
        return jax.nn.softplus(self.mlp(jnp.concatenate(x)))[0] + EPS


class PonderCDE(eqx.Module):
    """coeffs (B, L-1, 4 C) -> (out, E[tau], steps), out a dict (see __call__)."""

    encoder: eqx.nn.Linear
    field: CDEField
    hazard: HazardUnit
    head: eqx.nn.Linear
    length: int = eqx.field(static=True)
    t_max: float = eqx.field(static=True)
    prior_rate: float = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    def __init__(self, key, length, hidden=32, width=32, depth=3, t_max=1.0, tol=1e-3,
                 max_steps=4096, prior_rate=2.0, conf_input=False):
        kf, kh, ke, kc = jax.random.split(key, 4)
        self.field = CDEField(kf, hidden, length, width, depth)
        self.hazard = HazardUnit(kh, hidden, width, conf_input, init_rate=prior_rate)
        self.encoder = eqx.nn.Linear(CHANNELS, hidden, key=ke)
        self.head = eqx.nn.Linear(hidden, N_CLASSES, key=kc)
        self.length, self.t_max, self.prior_rate = length, t_max, prior_rate
        self.tol, self.max_steps = tol, max_steps

    # -- pieces ---------------------------------------------------------------
    def initial_state(self, coeffs):
        x0 = split_coeffs(coeffs)[3][:, 0]  # the constant term at t_0 is X(0)
        return jax.vmap(self.encoder)(x0.astype(self.encoder.weight.dtype))

    def grid(self):
        """The data sample times up to t_max: where the test-time rule may stop."""
        ts = np.linspace(0.0, 1.0, self.length)
        return ts[ts <= self.t_max + 1e-9]

    def _solve(self, vf, y0, coeffs, t1, saveat):
        return dfx.diffeqsolve(
            dfx.ODETerm(vf), dfx.Dopri5(), 0.0, t1, None, y0, args=coeffs,
            stepsize_controller=dfx.PIDController(rtol=self.tol, atol=self.tol),
            max_steps=self.max_steps, saveat=saveat, throw=False,
        )

    def _train_vf(self, t, s, coeffs):
        z, lam = s["z"], s["Lambda"]
        logp = jax.nn.log_softmax(self.head(z))
        h = self.hazard(t, z, logp)
        S = jnp.exp(-lam)
        p = h * S
        r = self.prior_rate
        return dict(
            z=self.field(t, z, coeffs),
            Lambda=h,
            J=-p * logp,
            E=S,
            K=p * (jnp.log(h) - lam - jnp.log(r) + r * t),
        )

    def _infer_vf(self, t, s, coeffs):
        z = s["z"]
        h = self.hazard(t, z, jax.nn.log_softmax(self.head(z)))
        return dict(z=self.field(t, z, coeffs), Lambda=h)

    # -- training -------------------------------------------------------------
    def __call__(self, coeffs):
        """out: J (B, classes), S_T (B,), logits_T (B, classes), K (B,),
        logits_med (B, classes) = prediction of the test-time rule at q = 0.5."""
        z0 = self.initial_state(coeffs)
        ts = self.grid()
        zero = jnp.zeros((), z0.dtype)

        def one(z, c):
            s0 = dict(z=z, Lambda=zero, J=jnp.zeros(N_CLASSES, z.dtype), E=zero, K=zero)
            sol = self._solve(self._train_vf, s0, c, self.t_max, dfx.SaveAt(ts=ts))
            last = jax.tree.map(lambda a: a[-1], sol.ys)
            return sol.ys["z"], sol.ys["Lambda"], last, sol.stats["num_steps"]

        zs, lams, last, steps = jax.vmap(one)(z0, coeffs)
        S_T = jnp.exp(-last["Lambda"])
        r, T = self.prior_rate, self.t_max
        K = last["K"] + S_T * (-last["Lambda"] + r * T)  # the atom at T_max
        out = dict(J=last["J"], S_T=S_T, logits_T=jax.vmap(self.head)(last["z"]), K=K,
                   logits_med=self.stop_logits(zs, lams, 0.5)[0])
        return out, last["E"], steps

    # -- test time ------------------------------------------------------------
    def stop_logits(self, zs, lams, q):
        """Logits and stop index of the rule Lambda >= -log(1 - q), on the grid."""
        hit = lams >= -jnp.log1p(-q)
        hit = hit.at[:, -1].set(True)
        idx = hit.argmax(1)
        z = jnp.take_along_axis(zs, idx[:, None, None], 1)[:, 0]
        return jax.vmap(self.head)(z), idx

    def infer(self, coeffs):
        """(z on the grid (B, n, hidden), Lambda on the grid (B, n)), solving only
        the hidden state and the hazard, as at test time."""
        z0 = self.initial_state(coeffs)
        ts = self.grid()

        def one(z, c):
            s0 = dict(z=z, Lambda=jnp.zeros((), z.dtype))
            sol = self._solve(self._infer_vf, s0, c, self.t_max, dfx.SaveAt(ts=ts))
            return sol.ys["z"], sol.ys["Lambda"]

        return jax.vmap(one)(z0, coeffs)

    def steps_to(self, coeffs, t1):
        """Accepted steps of the test-time solve (hidden state and hazard) from 0
        to t1 (per series)."""
        z0 = self.initial_state(coeffs)

        def one(z, c, t):
            s0 = dict(z=z, Lambda=jnp.zeros((), z.dtype))
            return self._solve(self._infer_vf, s0, c, t, dfx.SaveAt(t1=True)).stats["num_steps"]

        return jax.vmap(one)(z0, coeffs, t1)


def make_ponder_loss(beta):
    def loss(out, y):
        ce_T = optax.softmax_cross_entropy_with_integer_labels(out["logits_T"], y)
        J_y = jnp.take_along_axis(out["J"], y[:, None], 1)[:, 0]
        return (J_y + out["S_T"] * ce_T + beta * out["K"]).mean()

    return loss


def ponder_accuracy(out, y):
    """Accuracy of the test-time rule at q = 0.5 (stop when halting is more
    likely than not)."""
    return (out["logits_med"].argmax(-1) == y).sum(), y.shape[0]
