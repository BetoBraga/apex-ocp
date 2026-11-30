import casadi as ca
import numpy as np
import pytest

from lapopt import Tyre, Vehicle
from lapopt.model import PARAM_NAMES, build_model, magic_formula, mu_of_load


def _mf(t, a, fz):
    return float(magic_formula(t, a, fz))


def test_magic_formula_peak_and_symmetry():
    t = Tyre()
    alphas = np.linspace(0, 0.4, 4001)
    fy = np.array([_mf(t, a, t.Fz0) for a in alphas])
    assert fy.max() == pytest.approx(t.mu0 * t.Fz0, rel=1e-4)
    assert _mf(t, -0.05, 3000) == pytest.approx(-_mf(t, 0.05, 3000))
    # cornering stiffness at zero slip is B*C*D
    eps = 1e-6
    assert _mf(t, eps, t.Fz0) / eps == pytest.approx(t.B * t.C * t.mu0 * t.Fz0, rel=1e-4)


def test_load_sensitivity_reduces_friction_coefficient():
    t = Tyre(dmu=-0.1)
    assert mu_of_load(t, t.Fz0) == pytest.approx(t.mu0)
    assert mu_of_load(t, 2 * t.Fz0) == pytest.approx(0.9 * t.mu0)
    # ... so splitting a load unevenly between two tyres loses grip
    even = 2 * mu_of_load(t, 4000) * 4000
    uneven = mu_of_load(t, 2000) * 2000 + mu_of_load(t, 6000) * 6000
    assert uneven < even


def test_straight_line_dynamics():
    veh = Vehicle()
    m = build_model(veh)
    v = 60.0
    x = [v, 0.0, 0.0, 0.0, 0.0]
    u = [0.0, 8000.0, 0.0]
    q = 0.5 * veh.rho * v**2
    drag = veh.CdA * q + veh.c_rr * (veh.mass * 9.81 + veh.ClA * q)
    ax = (8000.0 - drag) / veh.mass
    z = [ax, 0.0]
    dx, dt = m.ode(x, u, z, 0.0, m.p0)
    dx = np.asarray(dx).ravel()
    assert float(dt) == pytest.approx(1 / v)
    assert dx[0] == pytest.approx(ax / v)  # dv/ds = (dv/dt) / v
    assert np.allclose(dx[1:], 0.0, atol=1e-12)
    assert np.allclose(np.asarray(m.alg(x, u, z, m.p0)).ravel(), 0.0, atol=1e-10)


def test_load_transfer_conserves_total_load():
    veh = Vehicle()
    m = build_model(veh)
    out = np.asarray(m.outputs([50.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0, 0], [-30.0, 25.0], m.p0))
    fz = out[:4].ravel()
    downforce = out[11, 0]
    assert fz.sum() == pytest.approx(veh.mass * 9.81 + downforce)
    fl, fr, rl, rr = fz
    assert fr > fl and rr > rl  # left turn loads the right-hand side
    assert fl + fr > veh.mass * 9.81 * veh.lr / veh.wheelbase  # braking loads the front


def test_parameters_are_symbolic():
    m = build_model(Vehicle())
    assert len(m.p0) == len(PARAM_NAMES)
    x, u, z = [50.0, 0, 0, 0, 0], [0.0, 5000.0, 0.0], [0.0, 0.0]
    p_heavy = list(m.p0)
    p_heavy[PARAM_NAMES.index("mass")] += 100
    a = float(m.ode(x, u, z, 0.0, m.p0)[0][0])
    b = float(m.ode(x, u, z, 0.0, p_heavy)[0][0])
    assert b < a
    assert isinstance(m.ode, ca.Function)


def test_vehicle_json_roundtrip(tmp_path):
    veh = Vehicle().with_(mass=900.0, mu_scale=1.1)
    p = tmp_path / "car.json"
    import json

    p.write_text(json.dumps(veh.to_dict()))
    back = Vehicle.from_json(p)
    assert back == veh
    assert back.tyre_f.mu0 == pytest.approx(1.1 * Tyre().mu0)
    with pytest.raises(ValueError, match="unknown vehicle parameters"):
        Vehicle.from_dict({"masss": 1.0})
