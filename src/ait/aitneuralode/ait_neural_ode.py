import jax
import jax.numpy as jnp
import equinox as eqx
import optimistix as optx
import diffrax as dfx

from ..odefn import ODEFn, HaltingUnit
from ..readout import Readout


class AITNeuralODE(eqx.Module):
    f: ODEFn
    h: HaltingUnit
    t_max: float = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    dt0: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    save_interval: float = eqx.field(static=True)
    stepsize_controller: dfx.AbstractStepSizeController = eqx.field(static=True)
    readout: Readout = eqx.field(static=True, default=Readout.MEANFIELD)
    terminate: bool = eqx.field(static=True, default=True)
    normalize: bool = eqx.field(static=True, default=False)
    solver: dfx.AbstractSolver = eqx.field(static=True, default=dfx.Tsit5())
    adjoint: dfx.AbstractAdjoint = eqx.field(static=True)
    kinetic: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        f,
        h,
        t_max=5.0,
        tol=1e-5,
        dt0=0.01,
        max_steps=4096,
        dense=False,
        save_interval=0.1,
        readout=Readout.MEANFIELD,
        solver=None,
        stepsize_controller=None,
        adjoint=None,
        terminate=True,
        normalize=False,
        kinetic=False,
    ):
        """terminate=False drops the halting event and integrates to t_max, so
        A(t_max) >= 1 rather than exactly 1; it needs the mean-field readout,
        since the endpoint would then ignore h altogether. normalize=True divides
        the mean field by A at the end, a true average even without the event.
        kinetic=True also integrates the kinetic energy E = int_0^T* mean(f^2) dt
        and returns it as a fourth output, for a penalty mu * E. Unlike a
        penalty on T* alone, lam T* + mu E can't be lowered by running the same
        path faster: for a path of length L at constant speed it is minimised
        at speed sqrt(lam / mu) (RMS over the state)."""
        self.f, self.h = f, h
        self.kinetic = kinetic
        self.terminate, self.normalize = terminate, normalize
        self.t_max, self.tol = t_max, tol
        self.dt0, self.max_steps = dt0, max_steps
        self.dense, self.save_interval = dense, save_interval
        self.readout = Readout(readout)
        if not terminate and self.readout is not Readout.MEANFIELD:
            raise ValueError("terminate=False needs the mean-field readout")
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
        x, A, xbar = state[:3]
        dx = self.f(t, x, args)
        hx = jnp.reshape(self.h(t, x, args), ())
        dxbar = (
            hx * x if self.readout is Readout.MEANFIELD else jnp.zeros_like(x)
        )  # null out xbar if not meanfield
        if self.kinetic:  # dz/dt = [f, h, h·x, mean(f^2)]
            return (dx, hx, dxbar, jnp.mean(dx**2))
        return (dx, hx, dxbar)  # dz/dt = [f, h, h·x]

    def _cond(self, t, y, args, **kwargs):
        return 1.0 - y[1]

    def _process_output_state(self, ys):
        x, A, xbar = ys[:3]
        if self.readout is Readout.MEANFIELD:
            return xbar[-1] / A[-1] if self.normalize else xbar[-1]
        return x[-1]

    def _saveat(self):
        if self.dense:
            ts = jnp.arange(0.0, self.t_max, self.save_interval)
            return dfx.SaveAt(ts=ts, t1=True)
        return dfx.SaveAt(t1=True)

    def _solve_one(self, x0, args=None):
        state0 = (x0, jnp.zeros(()), jnp.zeros_like(x0))
        if self.kinetic:
            state0 += (jnp.zeros(()),)
        event = (
            dfx.Event(self._cond, optx.Newton(rtol=self.tol, atol=self.tol))
            if self.terminate
            else None
        )
        sol = dfx.diffeqsolve(
            dfx.ODETerm(self._vector_field),
            self.solver,
            t0=0.0,
            t1=self.t_max,
            dt0=self.dt0,
            y0=state0,
            args=args,
            event=event,
            saveat=self._saveat(),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            adjoint=self.adjoint,
            throw=False,
        )
        assert sol.ys is not None and sol.ts is not None
        steps = sol.stats["num_steps"]
        if self.dense:
            # ys = (x, A, xbar[, E]) trajectories (n_save, *state); points past
            # T* are inf
            return sol.ys, sol.ts, steps
        out = (self._process_output_state(sol.ys), sol.ts[-1], steps)
        return out + (sol.ys[3][-1],) if self.kinetic else out

    def __call__(self, x, args=None):
        if args is None:
            return jax.vmap(self._solve_one)(x)
        return jax.vmap(self._solve_one)(x, args)
