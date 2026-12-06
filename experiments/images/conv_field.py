import jax
import jax.numpy as jnp
import equinox as eqx

from ait.odefn import ODEFn


def _with_time(t, x):
    tc = jnp.full((1, *x.shape[1:]), t, dtype=x.dtype)
    return jnp.concatenate([x, tc], axis=0)


def cap_speed(v, cap):
    """Scale v down so its RMS over the state is at most `cap`. A NODE can trade
    time for speed (running T f(sT) for time 1 is running f for time T), so
    without a cap a penalty on the halting time just makes f faster."""
    if cap is None:
        return v
    rms = jnp.sqrt(jnp.mean(v**2))
    return v / jnp.maximum(1.0, rms / cap)


class ConvField(ODEFn):
    c1: eqx.nn.Conv2d
    c2: eqx.nn.Conv2d
    c3: eqx.nn.Conv2d
    time_dependent: bool = eqx.field(static=True)
    cap: float | None = eqx.field(static=True)

    def __init__(self, key, channels=1, nf=64, time_dependent=True, cap=None):
        k = jax.random.split(key, 3)
        in_ch = channels + (1 if time_dependent else 0)
        self.c1 = eqx.nn.Conv2d(in_ch, nf, 1, key=k[0])
        self.c2 = eqx.nn.Conv2d(nf, nf, 3, padding=1, key=k[1])
        self.c3 = eqx.nn.Conv2d(nf, channels, 1, key=k[2])
        self.time_dependent, self.cap = time_dependent, cap

    def __call__(self, t, x, args=None):  # x: (C, H, W)
        if self.time_dependent:
            x = _with_time(t, x)
        x = jax.nn.softplus(self.c1(x))
        x = jax.nn.softplus(self.c2(x))
        return cap_speed(self.c3(x), self.cap)


class ANODEField(ODEFn):
    """The image vector field of Dupont et al. (2019, appendix F.1.2): 1x1 conv
    (nf filters), 3x3 conv (nf), 1x1 conv (channels), ReLU, with t appended as
    a channel before every convolution. `channels` includes augmented ones."""

    c1: eqx.nn.Conv2d
    c2: eqx.nn.Conv2d
    c3: eqx.nn.Conv2d
    cap: float | None = eqx.field(static=True)

    def __init__(self, key, channels=1, nf=64, cap=None):
        k = jax.random.split(key, 3)
        self.c1 = eqx.nn.Conv2d(channels + 1, nf, 1, key=k[0])
        self.c2 = eqx.nn.Conv2d(nf + 1, nf, 3, padding=1, key=k[1])
        self.c3 = eqx.nn.Conv2d(nf + 1, channels, 1, key=k[2])
        self.cap = cap

    def __call__(self, t, x, args=None):  # x: (C, H, W)
        x = jax.nn.relu(self.c1(_with_time(t, x)))
        x = jax.nn.relu(self.c2(_with_time(t, x)))
        return cap_speed(self.c3(_with_time(t, x)), self.cap)
