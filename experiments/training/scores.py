import jax.numpy as jnp


def sign_accuracy(pred, y):
    correct = (jnp.sign(pred) == jnp.sign(y)).sum()
    return correct, y.shape[0]
