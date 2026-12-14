"""The kinetic-energy output of NeuralODE and AITNeuralODE."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ait import AITNeuralODE, NeuralODE
from ait.odefn import HaltingUnit, ODEFn

jax.config.update("jax_enable_x64", True)


class Const(ODEFn):
    v: jax.Array

    def __call__(self, t, x, args=None):
        return jnp.broadcast_to(self.v, x.shape)


class Linear(ODEFn):
    a: jax.Array

    def __call__(self, t, x, args=None):
        return self.a * x


class ConstHalt(HaltingUnit):
    rate: float = eqx.field(static=True)

    def __init__(self, rate):
        super().__init__(h_min=0.0)
        self.rate = rate

    def __call__(self, t, x, args=None):
        return jnp.asarray(self.rate)


V = jnp.array([1.0, -2.0, 0.5])
X0 = jnp.zeros((4, 3))
SOLVE = dict(tol=1e-8, solver=dfx.Tsit5())


def test_node_kinetic_constant_field():
    """E = mean(v^2) T for a constant field."""
    ode = NeuralODE(Const(V), T=2.0, kinetic=True, **SOLVE)
    x, T, _, E = ode(X0)
    np.testing.assert_allclose(E, 2.0 * jnp.mean(V**2), rtol=1e-6)
    np.testing.assert_allclose(x, 2.0 * jnp.broadcast_to(V, X0.shape), rtol=1e-6)


def test_ait_kinetic_stops_at_halting_time():
    """With h = 4 the event is at T* = 1/4, so E = mean(v^2) / 4."""
    ode = AITNeuralODE(
        Const(V), ConstHalt(4.0), t_max=1.0, readout="endpoint", kinetic=True, **SOLVE
    )
    x, T, _, E = ode(X0)
    np.testing.assert_allclose(T, 0.25, rtol=1e-6)
    np.testing.assert_allclose(E, 0.25 * jnp.mean(V**2), rtol=1e-6)


def test_kinetic_leaves_the_solution_unchanged():
    """Adding E changes no output except appending it (non-constant field)."""
    f, h = Linear(jnp.array(-0.7)), ConstHalt(2.0)
    x0 = jnp.linspace(-1, 1, 12).reshape(4, 3)
    for build in (
        lambda k: NeuralODE(f, T=1.0, kinetic=k, **SOLVE),
        lambda k: AITNeuralODE(f, h, t_max=1.0, kinetic=k, **SOLVE),
    ):
        plain, with_e = build(False)(x0), build(True)(x0)
        assert len(plain) == 3 and len(with_e) == 4
        for a, b in zip(plain[:2], with_e[:2]):
            np.testing.assert_allclose(a, b, rtol=1e-6)


def test_kinetic_gradient():
    """x' = a x, x(0) = x0, T = 1: f = a x0 e^{at}, so
    E = mean(x0^2) a^2 int_0^1 e^{2at} dt = mean(x0^2) a (e^{2a} - 1) / 2."""
    x0 = jnp.array([[1.0, 2.0, -1.0]])

    def energy(a):
        return NeuralODE(Linear(a), T=1.0, kinetic=True, **SOLVE)(x0)[3][0]

    a = jnp.array(-0.3)
    exact = jnp.mean(x0**2) * ((jnp.exp(2 * a) - 1) + 2 * a * jnp.exp(2 * a)) / 2
    np.testing.assert_allclose(jax.grad(energy)(a), exact, rtol=1e-5)
