import jax.numpy as jnp
import optax


def smooth_l1_loss(pred, y, delta=1.0):
    return jnp.mean(optax.huber_loss(pred, y, delta=delta))
