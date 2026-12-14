"""StochasticAIT against closed forms, with a constant hazard c: tau is then
exponential with rate c, truncated at t_max."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ait import ODEFn, StochasticAIT

jax.config.update("jax_enable_x64", True)

T_MAX = 1.0


class Const(ODEFn):
    v: jax.Array

    def __call__(self, t, x, args=None):
        return jnp.broadcast_to(self.v, x.shape)


class ConstHazard(ODEFn):
    rate: float = eqx.field(static=True)

    def __call__(self, t, x, args=None):
        return jnp.asarray(self.rate)


def sq_loss(pred, y):
    return jnp.sum((pred - y) ** 2)


def model(rate, prior_rate=2.0, v=1.0):
    return StochasticAIT(Const(jnp.array([v])), ConstHazard(rate), lambda z: z, sq_loss,
                         t_max=T_MAX, prior_rate=prior_rate, tol=1e-10)


def truncated_exponential(c, f, n=200_001):
    """E[f(tau)] for tau ~ Exp(c) truncated at T_MAX, by quadrature."""
    t = np.linspace(0.0, T_MAX, n)
    density = c * np.exp(-c * t)
    return np.trapezoid(density * f(t), t) + np.exp(-c * T_MAX) * f(T_MAX)


X0, Y = jnp.zeros((3, 1)), jnp.zeros((3, 1))


def test_expected_time_and_loss():
    """z(t) = t, so the loss at tau is tau^2: task = E[tau^2]."""
    c = 1.5
    terms = model(c).loss_terms(X0, Y)
    np.testing.assert_allclose(terms["time"], (1 - np.exp(-c * T_MAX)) / c, rtol=1e-7)
    np.testing.assert_allclose(terms["task"], truncated_exponential(c, lambda t: t**2), rtol=1e-6)


def test_kl_to_prior():
    """KL is 0 when the hazard is the prior's rate, and matches quadrature otherwise."""
    np.testing.assert_allclose(model(2.0, prior_rate=2.0).loss_terms(X0, Y)["kl"], 0.0, atol=1e-9)
    c, r = 0.7, 2.0
    log_ratio = lambda t: np.where(t < T_MAX, np.log(c / r) - (c - r) * t, -(c - r) * T_MAX)
    expected = truncated_exponential(c, log_ratio)
    np.testing.assert_allclose(model(c, prior_rate=r).loss_terms(X0, Y)["kl"], expected, rtol=1e-5)


def test_predict_stops_at_quantile():
    """The q-quantile of Exp(c) is -log(1 - q) / c; past t_max it stops at t_max."""
    out, T, _ = model(4.0)(X0, q=0.5)
    np.testing.assert_allclose(T, np.log(2) / 4.0, rtol=1e-7)
    np.testing.assert_allclose(out, np.full((3, 1), np.log(2) / 4.0), rtol=1e-7)
    _, T, _ = model(0.1)(X0, q=0.5)
    np.testing.assert_allclose(T, T_MAX)



class ReadoutHazard(ODEFn):
    """A hazard that is the readout itself: h = head(z) = z(t) = t + 1."""

    def __call__(self, t, x, args=None, readout=None):
        return readout[0]


def test_metric_and_readout_feedback():
    """With h = 1 + t: Lambda = t + t^2 / 2, S = exp(-Lambda); a constant metric
    of 1 integrates to 1, and E[tau] = int_0^1 S dt."""
    m = StochasticAIT(Const(jnp.array([1.0])), ReadoutHazard(), lambda z: z, sq_loss,
                      t_max=T_MAX, tol=1e-10, metric=lambda out, y: jnp.asarray(1.0),
                      readout_feedback=True)
    terms = m.loss_terms(jnp.ones((2, 1)), jnp.zeros((2, 1)))
    np.testing.assert_allclose(terms["metric"], 1.0, rtol=1e-8)
    t = np.linspace(0.0, T_MAX, 200_001)
    np.testing.assert_allclose(terms["time"], np.trapezoid(np.exp(-(t + t**2 / 2)), t), rtol=1e-7)
    _, T, _ = m(jnp.ones((2, 1)), q=0.5)  # t + t^2 / 2 = log 2
    np.testing.assert_allclose(T, -1 + np.sqrt(1 + 2 * np.log(2)), rtol=1e-7)
