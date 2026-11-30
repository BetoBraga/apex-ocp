"""Quasi-steady-state (QSS) point-mass lap simulation.

The classic lap simulator used in motorsport before full optimal control became cheap: follow a
*fixed* path, compute the cornering-limited speed at every point, then sweep forward with
the acceleration limit and backward with the braking limit, and keep the minimum.

It serves three purposes here:

1. an independent baseline to compare the optimal-control solution against,
2. a warm start (speed profile) for the nonlinear program,
3. a consistency check: QSS run on the optimal racing line should land close to the
   optimal-control lap time, even though the models differ.

The point mass shares the tyre and aero parameters of the full model: total grip is
``mu(Fz) * N`` where ``N = m g + downforce(v)`` and ``mu`` is evaluated at the mean wheel load,
and traction is limited by the rear-axle load including longitudinal load transfer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import mu_of_load
from .vehicle import G, Vehicle


@dataclass(frozen=True)
class QSSResult:
    s: np.ndarray
    v: np.ndarray
    v_corner: np.ndarray
    ax: np.ndarray
    ay: np.ndarray
    lap_time: float


def _normal_load(veh: Vehicle, v: np.ndarray) -> np.ndarray:
    return veh.mass * G + 0.5 * veh.rho * veh.ClA * v**2


def lateral_capacity(veh: Vehicle, v: np.ndarray) -> np.ndarray:
    """Maximum lateral acceleration [m/s^2] of the point mass at speed ``v``."""
    n = _normal_load(veh, v)
    mu = 0.5 * (mu_of_load(veh.tyre_f, n / 4) + mu_of_load(veh.tyre_r, n / 4))
    return mu * n / veh.mass


def _drag_acc(veh: Vehicle, v: np.ndarray) -> np.ndarray:
    q = 0.5 * veh.rho * v**2
    return (veh.CdA * q + veh.c_rr * (veh.mass * G + veh.ClA * q)) / veh.mass


def _traction_capacity(veh: Vehicle, v: np.ndarray) -> np.ndarray:
    q = 0.5 * veh.rho * v**2
    nr0 = veh.mass * G * veh.lf / veh.wheelbase + (1 - veh.aero_f) * veh.ClA * q
    mu = mu_of_load(veh.tyre_r, nr0 / 2)
    # ax = mu (N_r0 + m ax h / L) / m  ->  solve for ax
    return mu * nr0 / (veh.mass * (1 - mu * veh.h_cg / veh.wheelbase))


def top_speed(veh: Vehicle) -> float:
    lo, hi = 1.0, 200.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if veh.power / (veh.mass * mid) > _drag_acc(veh, np.array(mid)):
            lo = mid
        else:
            hi = mid
    return lo


def corner_speed(veh: Vehicle, kappa: np.ndarray) -> np.ndarray:
    """Solve ``v^2 |kappa| = ay_max(v)`` by bisection, capped at the top speed."""
    k = np.abs(np.asarray(kappa, dtype=float))
    vmax = top_speed(veh)
    lo = np.full_like(k, 1.0)
    hi = np.full_like(k, vmax)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ok = mid**2 * k <= lateral_capacity(veh, mid)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return lo


def _ellipse_factor(ay: np.ndarray, ay_max: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(1.0 - (ay / ay_max) ** 2, 0.0, 1.0))


def simulate(veh: Vehicle, kappa: np.ndarray, ds: float | np.ndarray) -> QSSResult:
    """Run QSS on a closed path with curvature samples ``kappa`` spaced ``ds`` apart."""
    kappa = np.asarray(kappa, dtype=float)
    n = len(kappa)
    ds_arr = np.broadcast_to(np.asarray(ds, dtype=float), (n,)).copy()
    v_c = corner_speed(veh, kappa)
    i0 = int(np.argmin(v_c))

    v_f = v_c.copy()
    v = v_c[i0]
    for k in range(1, n + 1):
        i_prev, i = (i0 + k - 1) % n, (i0 + k) % n
        ay = v**2 * kappa[i_prev]
        a_grip = _traction_capacity(veh, v) * _ellipse_factor(ay, lateral_capacity(veh, v))
        a = min(a_grip, veh.power / (veh.mass * max(v, 1.0))) - _drag_acc(veh, v)
        v = min(v_c[i], np.sqrt(max(v**2 + 2 * a * ds_arr[i_prev], 1.0)))
        v_f[i] = min(v_f[i], v)

    v_b = v_c.copy()
    v = v_c[i0]
    for k in range(1, n + 1):
        i_next, i = (i0 - k + 1) % n, (i0 - k) % n
        ay = v**2 * kappa[i_next]
        a_brk = lateral_capacity(veh, v) * _ellipse_factor(ay, lateral_capacity(veh, v))
        a_brk = min(a_brk, veh.brake_max / veh.mass)
        a = a_brk + _drag_acc(veh, v)
        v = min(v_c[i], np.sqrt(v**2 + 2 * a * ds_arr[i]))
        v_b[i] = min(v_b[i], v)

    v_final = np.minimum(v_f, v_b)
    v_next = np.roll(v_final, -1)
    lap_time = float(np.sum(2 * ds_arr / (v_final + v_next)))
    ax = (v_next**2 - v_final**2) / (2 * ds_arr)
    s = np.r_[0.0, np.cumsum(ds_arr)[:-1]]
    return QSSResult(s=s, v=v_final, v_corner=v_c, ax=ax, ay=v_final**2 * kappa, lap_time=lap_time)
