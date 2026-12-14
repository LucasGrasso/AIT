import equinox as eqx
import jax
import jax.numpy as jnp

from ait.odefn import ODEFn, HaltingUnit


class MLPField(ODEFn):
    mlp: eqx.nn.MLP
    time_dependent: bool = eqx.field(static=True)

    def __init__(self, key, dim, width=64, depth=2, time_dependent=True):
        in_dim = dim + (1 if time_dependent else 0)
        self.mlp = eqx.nn.MLP(
            in_dim, dim, width, depth, activation=jax.nn.tanh, key=key
        )
        self.time_dependent = time_dependent

    def __call__(self, t, x, args=None):  # x: (dim,)
        if self.time_dependent:
            x = jnp.concatenate([x, jnp.reshape(t, (1,)).astype(x.dtype)])
        return self.mlp(x)


class MLPHaltUnit(HaltingUnit):
    mlp: eqx.nn.MLP
    time_dependent: bool = eqx.field(static=True)

    def __init__(self, key, dim, t_max, width=64, depth=1, time_dependent=True, h_min=None):
        in_dim = dim + (1 if time_dependent else 0)
        self.mlp = eqx.nn.MLP(in_dim, 1, width, depth, activation=jax.nn.tanh, key=key)
        self.time_dependent = time_dependent
        # floor of 1 / (t_max - t0), with t0 = 0: A(t) reaches 1 by t_max (AIT);
        # SAIT's hazard only needs to be positive
        super().__init__(h_min=1.0 / t_max if h_min is None else h_min)

    def __call__(self, t, x, args=None):  # x: (dim,)
        if self.time_dependent:
            x = jnp.concatenate([x, jnp.reshape(t, (1,)).astype(x.dtype)])
        return jax.nn.softplus(self.mlp(x))[0] + self.h_min
