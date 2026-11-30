import jax

# Train and evaluate in 64-bit. In 32-bit on GPU, solver step counts at
# tol=1e-5 come out several times higher than on CPU or in 64-bit.
jax.config.update("jax_enable_x64", True)
