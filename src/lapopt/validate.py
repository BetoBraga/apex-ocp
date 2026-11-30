"""Verification and validation helpers.

* :func:`skidpad_speed` closed-form steady-state cornering speed of a point mass with
  downforce. With load sensitivity, drag and rolling resistance switched off and the aero
  balance matching the static weight distribution, the single-track model can use exactly
  ``mu * N`` of lateral force, so it is an upper bound for the optimal-control solution on a circle.
  In practice the OCP is a few per cent slower than this bound because the steered front
  tyre's lateral force has a component opposing the motion (cornering drag), which the rear
  must cancel with drive force, using up part of its friction ellipse.
* :func:`steady_state_speed` maximum steady-state speed of the full single-track model,
  solved as a separate small NLP. The OCP on a circle must reproduce it.
* :func:`integration_error` re-integrates the optimal controls interval by interval with an
  adaptive Runge-Kutta scheme (scipy RK45, tight tolerances) and compares the end states with
  the collocation solution. This measures the transcription error independently of IPOPT.
* :func:`mesh_study` solves the same problem on several mesh sizes to show convergence.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp

from .model import NX, X_SCALE, build_model
from .ocp import FZ_MIN, LapTimeOCP, OCPOptions, Solution
from .track import Track
from .vehicle import G, Vehicle


def skidpad_speed(veh: Vehicle, radius: float) -> float:
    """``m v^2 / R = mu (m g + 0.5 rho ClA v^2)``  ->  closed form for ``v``."""
    mu = veh.tyre_f.mu0
    denom = 1.0 - mu * veh.rho * veh.ClA * radius / (2 * veh.mass)
    if denom <= 0:
        raise ValueError("downforce grows faster than centripetal demand: no speed limit")
    return float(np.sqrt(mu * G * radius / denom))


def skidpad_vehicle(veh: Vehicle) -> Vehicle:
    """Idealised car for the analytical check (no drag, no load sensitivity, balanced aero)."""
    tf = veh.tyre_f.__class__(**{**veh.tyre_f.__dict__, "dmu": 0.0})
    return veh.with_(
        CdA=0.0,
        c_rr=0.0,
        aero_f=veh.lr / veh.wheelbase,
        tyre_f=tf,
        tyre_r=tf,
    )


def steady_state_speed(veh: Vehicle, radius: float) -> float:
    """Maximum steady-state speed of the full single-track model on a circle of ``radius``.

    A small, separate NLP: unknowns ``v, beta, delta, F_drive, ax, ay`` with ``n = 0``,
    ``xi = -beta`` (velocity tangent to the circle) and ``omega = v / R``; all time derivatives
    are forced to zero and the same friction/power constraints apply. It shares the model
    equations with the lap-time OCP but none of the transcription code, so agreement checks
    the collocation, periodicity and scaling machinery.
    """
    model = build_model(veh)
    w = ca.SX.sym("w", 6)
    v, beta, delta, f_drive, ax, ay = (w[i] for i in range(6))
    x = ca.vertcat(v, beta, v / radius, 0.0, -beta)
    u = ca.vertcat(delta, f_drive, 0.0)
    z = ca.vertcat(ax, ay)
    dx, _ = model.ode(x, u, z, 1.0 / radius, model.p0)
    g = ca.vertcat(dx[:3], model.alg(x, u, z, model.p0), model.path(x, u, z, model.p0))
    n_path = g.shape[0] - 5
    p_lo = [-np.inf] * 6 + [FZ_MIN] * 4
    p_hi = [0.0] * 5 + [np.inf] * 5
    assert len(p_lo) == n_path
    solver = ca.nlpsol(
        "ss", "ipopt", {"x": w, "f": -v, "g": g}, {"ipopt.print_level": 0, "print_time": False}
    )
    v0 = float(np.sqrt(veh.tyre_f.mu0 * G * radius))
    r = solver(
        x0=[v0, 0.0, veh.wheelbase / radius, 500.0, 0.0, v0**2 / radius],
        lbx=[1.0, -0.3, -veh.delta_max, 0.0, -80, -80],
        ubx=[150.0, 0.3, veh.delta_max, 4e4, 80, 80],
        lbg=[0.0] * 5 + p_lo,
        ubg=[0.0] * 5 + p_hi,
    )
    if not solver.stats()["success"]:
        raise RuntimeError(f"steady-state solve failed: {solver.stats()['return_status']}")
    return float(r["x"][0])


@dataclass(frozen=True)
class IntegrationCheck:
    max_state_error: np.ndarray  # per state, scaled by the characteristic magnitude
    lap_time_integrated: float
    lap_time_collocation: float

    @property
    def lap_time_error(self) -> float:
        return abs(self.lap_time_integrated - self.lap_time_collocation)


def integration_error(sol: Solution) -> IntegrationCheck:
    model = build_model(sol.veh)
    n_int = len(sol.s)
    h = sol.track.length / n_int
    errs = np.zeros((n_int, NX))
    t_total = 0.0
    for k in range(n_int):
        u, z = sol.u[k], sol.z[k]

        def rhs(s: float, y: np.ndarray, u: np.ndarray = u, z: np.ndarray = z) -> np.ndarray:
            dx, dt = model.ode(y[:NX], u, z, float(sol.track.kappa_at(s)), model.p0)
            return np.r_[np.asarray(dx).ravel(), float(dt)]

        y0 = np.r_[sol.x[k], 0.0]
        r = solve_ivp(rhs, (sol.s[k], sol.s[k] + h), y0, rtol=1e-9, atol=1e-10, method="RK45")
        x_end = r.y[:NX, -1]
        errs[k] = np.abs(x_end - sol.x[(k + 1) % n_int]) / np.array(X_SCALE)
        t_total += r.y[NX, -1]
    return IntegrationCheck(errs.max(axis=0), float(t_total), sol.lap_time)


def mesh_study(
    track: Track, veh: Vehicle, ds_values: list[float], base: OCPOptions | None = None
) -> list[tuple[float, float, int]]:
    """Return ``(ds, lap_time, iterations)`` for each mesh size."""
    base = base or OCPOptions()
    out = []
    for ds in ds_values:
        opts = OCPOptions(**{**base.__dict__, "ds": ds})
        sol = LapTimeOCP(track, veh, opts).solve()
        out.append((ds, sol.lap_time, sol.iterations))
    return out
