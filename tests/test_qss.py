import numpy as np
import pytest
from scipy.integrate import solve_ivp

from lapopt import Vehicle, qss
from lapopt.vehicle import G


def test_corner_speed_satisfies_lateral_limit():
    veh = Vehicle()
    k = np.array([1 / 20, 1 / 60, 1 / 100])
    v = qss.corner_speed(veh, k)
    assert np.allclose(v**2 * k, qss.lateral_capacity(veh, v), rtol=1e-6)
    assert np.all(np.diff(v) > 0)
    # fast enough corners are flat out: capped at the power-limited top speed
    assert qss.corner_speed(veh, np.array([1 / 1000]))[0] == pytest.approx(qss.top_speed(veh))


def test_top_speed_balances_power_and_drag():
    veh = Vehicle()
    v = qss.top_speed(veh)
    q = 0.5 * veh.rho * v**2
    drag = veh.CdA * q + veh.c_rr * (veh.mass * G + veh.ClA * q)
    assert drag * v == pytest.approx(veh.power, rel=1e-6)


def test_forward_sweep_matches_ode_on_long_straight():
    """On a straight, QSS acceleration must equal integrating m dv/dt = min(P/v, grip) - drag."""
    veh = Vehicle()
    ds, n = 0.5, 4000
    kappa = np.zeros(n)
    kappa[0] = 1 / 15.0  # a hairpin sample fixes the start speed
    res = qss.simulate(veh, kappa, ds)
    v0 = res.v[1]  # the first step still carries the hairpin's lateral load

    def rhs(s, y):
        v = y[0]
        a = min(qss._traction_capacity(veh, v), veh.power / (veh.mass * v))
        return [(a - qss._drag_acc(veh, v)) / v]

    s_eval = np.arange(1, 2000) * ds
    sol = solve_ivp(rhs, (ds, s_eval[-1]), [v0], t_eval=s_eval, rtol=1e-8, max_step=0.5)
    assert np.allclose(res.v[1:2000], sol.y[0], rtol=5e-3)


def test_lap_time_of_constant_speed_circle():
    veh = Vehicle()
    r = 50.0
    n = 300
    res = qss.simulate(veh, np.full(n, 1 / r), 2 * np.pi * r / n)
    v = qss.corner_speed(veh, np.array([1 / r]))[0]
    ideal = 2 * np.pi * r / v
    # at the friction limit no grip is left to overcome drag, so QSS bleeds a little speed
    assert ideal <= res.lap_time < 1.01 * ideal
