import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx

from ait import NeuralODE, AITNeuralODE
from .conv_field import ANODEField, ConvField
from .conv_halting_unit import ConvHaltUnit

SOLVERS = {"dopri5": dfx.Dopri5, "tsit5": dfx.Tsit5, "bosh3": dfx.Bosh3}
ARCHS = ("conv", "anode")


class ImgODEClassifier(eqx.Module):
    ode: AITNeuralODE | NeuralODE
    head: eqx.nn.Linear
    augment: int = eqx.field(static=True)

    def __init__(
        self,
        key,
        model="ait",
        channels=1,
        nf=64,
        hw=28,
        t_max=1.0,
        tol=1e-3,
        time_dependent=True,
        solver="dopri5",
        max_steps=64,
        arch="conv",
        augment=0,
        cap=None,
        kinetic=False,
    ):
        """Every solver step is kept for the backward pass, so nothing is
        recomputed; max_steps bounds that memory.

        arch="anode" is the field of Dupont et al. (2019); augment adds that
        many zero channels to the image (ANODE); cap bounds the RMS speed of
        the field, so that time is a real cost (see conv_field.cap_speed);
        kinetic=True makes the model also return the kinetic energy of the
        trajectory, for a penalty that does the same smoothly."""
        k = jax.random.split(key, 3)
        c = channels + augment
        if arch == "anode":
            f = ANODEField(k[0], c, nf, cap=cap)
        elif arch == "conv":
            f = ConvField(k[0], c, nf, time_dependent=time_dependent, cap=cap)
        else:
            raise ValueError(f"arch must be one of {ARCHS}")
        solve = dict(
            tol=tol,
            solver=SOLVERS[solver](),
            max_steps=max_steps,
            adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=max_steps),
            kinetic=kinetic,
        )
        if model == "ait":
            halt = ConvHaltUnit(
                k[1], c, time_dependent=time_dependent, h_min=1.0 / t_max
            )
            self.ode = AITNeuralODE(f, halt, t_max=t_max, **solve)
        else:
            self.ode = NeuralODE(f, T=t_max, **solve)
        self.head = eqx.nn.Linear(c * hw * hw, 10, key=k[2])
        self.augment = augment

    def __call__(self, imgs):  # (B, C, H, W)
        if self.augment:
            zeros = jnp.zeros((imgs.shape[0], self.augment, *imgs.shape[2:]))
            imgs = jnp.concatenate([imgs, zeros.astype(imgs.dtype)], axis=1)
        x_out, T, steps, *kinetic = self.ode(imgs)  # kinetic: [E] or []
        logits = jax.vmap(lambda z: self.head(z.reshape(-1)))(x_out)
        return logits, T, steps, *kinetic
