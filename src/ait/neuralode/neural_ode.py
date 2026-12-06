import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx

from ..odefn import ODEFn


class NeuralODE(eqx.Module):
    f: ODEFn
    T: float = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    dt0: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    save_interval: float = eqx.field(static=True)
    stepsize_controller: dfx.AbstractStepSizeController = eqx.field(static=True)
    solver: dfx.AbstractSolver = eqx.field(static=True, default=dfx.Tsit5())
    adjoint: dfx.AbstractAdjoint = eqx.field(static=True)
    kinetic: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        f,
        T=5.0,
        tol=1e-5,
        dt0=0.01,
        max_steps=4096,
        dense=False,
        save_interval=0.1,
        solver=None,
        stepsize_controller=None,
        adjoint=None,
        kinetic=False,
    ):
        """kinetic=True also integrates the kinetic energy E = int_0^T mean(f^2) dt
        and returns it as a fourth output (as in AITNeuralODE)."""
        self.f = f
        self.kinetic = kinetic
        self.T, self.tol, self.dt0, self.max_steps = T, tol, dt0, max_steps
        self.dense, self.save_interval = dense, save_interval
        if solver is not None:
            self.solver = solver
        if stepsize_controller is not None:
            self.stepsize_controller = stepsize_controller
        else:
            self.stepsize_controller = dfx.PIDController(rtol=tol, atol=tol)
        # None keeps diffrax's default. RecursiveCheckpointAdjoint(checkpoints=n)
        # stores up to n steps, so a solve with fewer steps recomputes nothing.
        self.adjoint = dfx.RecursiveCheckpointAdjoint() if adjoint is None else adjoint

    def _vector_field(self, t, state, args):
        if not self.kinetic:
            return self.f(t, state, args)
        dx = self.f(t, state[0], args)
        return (dx, jnp.mean(dx**2))  # d/dt [x, E]

    def _saveat(self):
        if self.dense:
            ts = jnp.arange(0.0, self.T, self.save_interval)
            return dfx.SaveAt(ts=ts, t1=True)
        return dfx.SaveAt(t1=True)

    def _solve_one(self, x0, args=None):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(self._vector_field),
            self.solver,
            t0=0.0,
            t1=self.T,
            dt0=self.dt0,
            y0=(x0, jnp.zeros(())) if self.kinetic else x0,
            args=args,
            saveat=self._saveat(),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            adjoint=self.adjoint,
        )
        assert sol.ys is not None and sol.ts is not None
        steps = sol.stats["num_steps"]
        if self.dense:
            # ys: (n_save, *state), or the pair (x, E) of such; ts: (n_save,)
            return sol.ys, sol.ts, steps
        if self.kinetic:
            x, E = sol.ys
            return x[-1], self.T, steps, E[-1]
        return sol.ys[-1], self.T, steps

    def __call__(self, x, args=None):  # x: (B, *shape)
        if args is None:
            return jax.vmap(self._solve_one)(x)
        return jax.vmap(self._solve_one)(x, args)
