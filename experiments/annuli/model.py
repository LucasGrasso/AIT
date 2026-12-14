import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from ait import AITNeuralODE, NeuralODE, StochasticAIT
from ..mlp_model import MLPField, MLPHaltUnit

SAIT_H_MIN = 1e-6  # keeps SAIT's hazard (and its log) positive


def smooth_l1_one(pred, y):
    """The smooth L1 loss of one sample, inside SAIT's solve."""
    return jnp.sum(optax.huber_loss(pred, y, delta=1.0))


class VecODEModel(eqx.Module):
    """An AIT-NODE or a NODE on R^dim with a linear head to one output. Its
    keyword arguments are the hyperparameters stored in a checkpoint."""

    ode: AITNeuralODE | NeuralODE
    head: eqx.nn.Linear

    def __init__(
        self,
        key,
        dim,
        model="ait",
        width=64,
        t_max=1.0,
        time_dependent=True,
        dense=False,
        save_interval=0.1,
        readout=None,
    ):
        if model != "ait" and readout is not None:
            raise ValueError("readout only applies to AIT")
        k = jax.random.split(key, 3)
        f = MLPField(k[0], dim, width, time_dependent=time_dependent)
        if model == "ait":
            self.ode = AITNeuralODE(
                f,
                MLPHaltUnit(
                    k[1], dim, t_max, width=width, time_dependent=time_dependent
                ),
                t_max=t_max,
                dense=dense,
                save_interval=save_interval,
                readout=readout or "meanfield",
            )
        else:
            self.ode = NeuralODE(f, T=t_max, dense=dense, save_interval=save_interval)
        self.head = eqx.nn.Linear(dim, 1, key=k[2])

    def __call__(self, x):  # x: (B, dim)
        x_out, T, steps = self.ode(x)
        out = jax.vmap(self.head)(x_out)  # (B, 1)
        return out, T, steps


class VecSAITModel(eqx.Module):
    """SAIT on R^dim, with the same vector field, halting network and linear
    head as VecODEModel; the head is SAIT's readout at the halting time."""

    ode: StochasticAIT

    def __init__(self, key, dim, width=64, t_max=1.0, time_dependent=True,
                 prior_rate=2.0, model="sait"):
        k = jax.random.split(key, 3)
        f = MLPField(k[0], dim, width, time_dependent=time_dependent)
        h = MLPHaltUnit(k[1], dim, t_max, width=width, time_dependent=time_dependent,
                        h_min=SAIT_H_MIN)
        head = eqx.nn.Linear(dim, 1, key=k[2])
        self.ode = StochasticAIT(f, h, head, smooth_l1_one, t_max=t_max, prior_rate=prior_rate)

    def loss_terms(self, x, y):
        return self.ode.loss_terms(x, y)

    def __call__(self, x):  # the prediction at the median halting time
        return self.ode(x)


def build_model(key, **hp):
    """The model a checkpoint's hyperparameters describe."""
    if hp.get("model") == "sait":
        return VecSAITModel(key, **hp)
    return VecODEModel(key, **hp)
