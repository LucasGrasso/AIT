"""Neural controlled differential equations (Kidger et al. 2020),

    dz/dt = g(z) dX/dt,

as an ODEFn, so NeuralODE and AITNeuralODE solve them unchanged: the control
path X is passed as the solver `args`, as the coefficients of a cubic
interpolation on the uniform grid t_k = k / (length - 1) on [0, 1] (e.g. from
diffrax.backward_hermite_coefficients). Time is the data's own time, so a CDE
cannot trade integration time for speed as a NODE can.
"""

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp

from ..odefn import ODEFn


def split_coeffs(coeffs):
    """(..., length - 1, 4 C) -> the four (..., length - 1, C) arrays of a
    cubic interpolation, as diffrax.CubicInterpolation takes them."""
    return tuple(jnp.split(coeffs, 4, axis=-1))


def path_start(coeffs):
    """X(t_0) from (..., length - 1, 4 C) coefficients: (..., C)."""
    return split_coeffs(coeffs)[3][..., 0, :]


class CDEField(ODEFn):
    """g(z) dX/dt, with g any module mapping the hidden state (hidden,) to a
    (hidden * channels,) vector, reshaped to a (hidden, channels) matrix."""

    g: eqx.Module
    hidden: int = eqx.field(static=True)
    length: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)

    def __init__(self, g, hidden, length, channels):
        self.g = g
        self.hidden, self.length, self.channels = hidden, length, channels

    def __call__(self, t, z, coeffs):
        ts = jnp.linspace(0.0, 1.0, self.length, dtype=z.dtype)
        path = dfx.CubicInterpolation(ts, split_coeffs(coeffs.astype(z.dtype)))
        return self.g(z).reshape(self.hidden, self.channels) @ path.derivative(t)
