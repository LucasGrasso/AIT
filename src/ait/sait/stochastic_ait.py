"""Stochastic Adaptive Integration Time (SAIT): a continuous-time PonderNet
(Banino et al. 2021).

Where AIT stops deterministically when the accumulated halting rate reaches 1,
SAIT treats the halting unit as a hazard rate h(t, z) > 0 and makes the halting
time tau a random variable on [0, t_max]:

    Lambda(t) = int_0^t h ds,   S(t) = exp(-Lambda(t)),   p(t) = h(t, z(t)) S(t),

so tau has density p on [0, t_max) and an atom S(t_max) at t_max. Training
minimises the expected loss of the readout over tau,

    E[l] = int_0^t_max p(t) l(head(z(t)), y) dt + S(t_max) l(head(z(t_max)), y),

plus beta KL(p || prior), as in PonderNet. The prior is exponential with rate
`prior_rate`, truncated at t_max with the remaining mass as an atom there; it
sets how long the model waits. There is no separate time penalty: lam E[tau]
(E[tau] = int_0^t_max S dt, also returned) would only act as a faster prior,
of rate prior_rate + lam / beta, plus a bias toward t_max. For a fixed
trajectory the optimal halting distribution is p*(t) ~ prior(t) exp(-l(t) / beta).

All terms are solved with the state in a single solve to t_max; the target y
is passed into the solve with the vector field's `args`.

At test time the model stops deterministically at the first time the halting
probability 1 - S(t) reaches q (q = 0.5: the median of tau), i.e. when Lambda
reaches -log(1 - q), with a solver event as in AIT, or at t_max, and returns
head(z) there.

As for AIT, in a NODE the prior's time scale can be met by running the same
path faster (the field and hazard both scaled up), so it does not reduce
computation by itself.
"""

from collections.abc import Callable

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx

from ..odefn import ODEFn


class StochasticAIT(eqx.Module):
    """f: the vector field, h: the hazard rate (> 0, a scalar), head: the
    readout applied to the state, loss(head(z), y) -> scalar for one sample.

    loss_terms(x, y[, args]) -> dict of per-sample arrays (B,):
        task   the expected loss over tau
        time   E[tau]
        kl     KL(p || prior)
        steps  accepted solver steps of the training solve (to t_max)
    __call__(x[, args], q=0.5) -> (head(z(T)), T, steps) with T the time
        where the halting probability reaches q (or t_max).
    """

    f: ODEFn
    h: ODEFn
    head: eqx.Module
    loss: Callable = eqx.field(static=True)
    t_max: float = eqx.field(static=True)
    prior_rate: float = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    dt0: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    solver: dfx.AbstractSolver = eqx.field(static=True)
    stepsize_controller: dfx.AbstractStepSizeController = eqx.field(static=True)

    def __init__(self, f, h, head, loss, t_max=1.0, prior_rate=2.0, tol=1e-5, dt0=0.01,
                 max_steps=4096, solver=None, stepsize_controller=None):
        self.f, self.h, self.head, self.loss = f, h, head, loss
        self.t_max, self.prior_rate = t_max, prior_rate
        self.tol, self.dt0, self.max_steps = tol, dt0, max_steps
        self.solver = dfx.Tsit5() if solver is None else solver
        self.stepsize_controller = (
            dfx.PIDController(rtol=tol, atol=tol)
            if stepsize_controller is None
            else stepsize_controller
        )

    def _hazard(self, t, z, args):
        return jnp.reshape(self.h(t, z, args), ())

    # -- training: expected loss, E[tau] and KL in one solve ---------------------
    def _train_field(self, t, s, args):
        y, data_args = args
        z, lam = s["z"], s["Lambda"]
        h = self._hazard(t, z, data_args)
        S = jnp.exp(-lam)
        p = h * S
        r = self.prior_rate
        return dict(
            z=self.f(t, z, data_args),
            Lambda=h,
            J=p * self.loss(self.head(z), y),  # expected loss, continuous part
            E=S,  # E[tau] = int S dt
            K=p * (jnp.log(h) - lam - jnp.log(r) + r * t),  # p log(p / prior)
        )

    def _loss_terms_one(self, x0, y, args=None):
        zero = jnp.zeros((), x0.dtype)
        sol = dfx.diffeqsolve(
            dfx.ODETerm(self._train_field),
            self.solver,
            t0=0.0,
            t1=self.t_max,
            dt0=self.dt0,
            y0=dict(z=x0, Lambda=zero, J=zero, E=zero, K=zero),
            args=(y, args),
            saveat=dfx.SaveAt(t1=True),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
        )
        end = jax.tree.map(lambda a: a[-1], sol.ys)
        S_T = jnp.exp(-end["Lambda"])  # the atom at t_max
        r, T = self.prior_rate, self.t_max
        return dict(
            task=end["J"] + S_T * self.loss(self.head(end["z"]), y),
            time=end["E"],
            kl=end["K"] + S_T * (-end["Lambda"] + r * T),  # S_T log(S_T / e^{-rT})
            steps=sol.stats["num_steps"],
        )

    def loss_terms(self, x, y, args=None):
        if args is None:
            return jax.vmap(self._loss_terms_one)(x, y)
        return jax.vmap(self._loss_terms_one)(x, y, args)

    # -- test time: stop where the halting probability reaches q -----------------
    def _predict_field(self, t, s, args):
        z = s[0]
        return (self.f(t, z, args), self._hazard(t, z, args))

    def _predict_one(self, x0, args=None, q=0.5):
        threshold = -jnp.log1p(-q)

        def cond(t, y, args, **kwargs):  # diffrax passes the state as `y`
            return threshold - y[1]  # crosses 0 when Lambda reaches -log(1 - q)

        sol = dfx.diffeqsolve(
            dfx.ODETerm(self._predict_field),
            self.solver,
            t0=0.0,
            t1=self.t_max,
            dt0=self.dt0,
            y0=(x0, jnp.zeros((), x0.dtype)),
            args=args,
            event=dfx.Event(cond, optx.Newton(rtol=self.tol, atol=self.tol)),
            saveat=dfx.SaveAt(t1=True),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            throw=False,
        )
        return self.head(sol.ys[0][-1]), sol.ts[-1], sol.stats["num_steps"]

    def __call__(self, x, args=None, q=0.5):
        if args is None:
            return jax.vmap(lambda x0: self._predict_one(x0, None, q))(x)
        return jax.vmap(lambda x0, a: self._predict_one(x0, a, q))(x, args)
