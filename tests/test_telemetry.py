import numpy as np
import pytest

from lapopt import Vehicle
from lapopt import telemetry as T  # noqa: N812
from lapopt.vehicle import G


def _synthetic_straight(veh, power, cda, rng):
    """Integrate a full-throttle straight with known power and drag, then add sensor noise."""
    dt = 0.01
    t = np.arange(0, 14, dt)
    v = np.empty_like(t)
    v[0] = 30.0
    for i in range(1, len(t)):
        q = 0.5 * veh.rho * v[i - 1] ** 2
        rr = veh.c_rr * (veh.mass * G + veh.ClA * q)
        a = min(power / (veh.mass * v[i - 1]), 12.0) - (cda * q + rr) / veh.mass
        v[i] = v[i - 1] + a * dt
    keep = np.arange(0, len(t), 25)  # ~4 Hz like F1 car data
    kph = np.round(v[keep] * 3.6 + rng.normal(0, 0.3, keep.size))  # integer km/h
    d = np.r_[0, np.cumsum(v[:-1] * dt)][keep]
    raw = {
        "tel": {
            "time": t[keep].tolist(),
            "distance": d.tolist(),
            "speed": kph.tolist(),
            "throttle": [100] * keep.size,
            "brake": [0] * keep.size,
        }
    }
    return T.parse(raw)


def test_identify_power_drag_recovers_truth():
    veh = Vehicle()
    tel = _synthetic_straight(veh, 540e3, 0.95, np.random.default_rng(0))
    fit = T.identify_power_drag(tel, veh)
    assert fit.n_samples > 20
    assert fit.power == pytest.approx(540e3, rel=0.05)
    assert fit.cda == pytest.approx(0.95, rel=0.08)
    assert fit.power_ci[0] < fit.power < fit.power_ci[1]


def test_parse_handles_none_values():
    raw = {
        "tel": {
            "time": [0, 0.25, "None", 0.75],
            "distance": [0, 10, 20, 30],
            "speed": [100, 110, 120, None],
            "throttle": [100] * 4,
            "brake": [0] * 4,
        }
    }
    tel = T.parse(raw)
    assert len(tel.time) == 2
    assert tel.speed[1] == pytest.approx(110 / 3.6)


def test_compare_identical_traces(oval_ocp):
    _, sol = oval_ocp
    raw = {
        "tel": {
            "time": [*sol.t.tolist(), sol.lap_time],
            "distance": [*sol.s.tolist(), sol.track.length],
            "speed": (np.r_[sol.v, sol.v[0]] * 3.6).tolist(),
            "throttle": [0] * (len(sol.s) + 1),
            "brake": [0] * (len(sol.s) + 1),
        }
    }
    c = T.compare(sol, T.parse(raw))
    assert c.rmse_kph < 0.5
    assert c.corr > 0.999
    assert c.shift_m == pytest.approx(0.0, abs=5.0)
    assert c.lap_time_real == pytest.approx(sol.lap_time)


@pytest.mark.network
def test_fastest_lap_and_fetch_real_session(tmp_path):
    drv, lap, t = T.fastest_lap(2024, "Italian Grand Prix", cache_dir=tmp_path)
    assert (drv, lap) == ("NOR", 11)
    assert t == pytest.approx(79.327)
    tel = T.fetch(2024, "Italian Grand Prix", "Qualifying", drv, lap, cache_dir=tmp_path)
    assert tel.lap_time == pytest.approx(79.3, abs=0.5)
    assert tel.speed.max() * 3.6 > 330
    fit = T.identify_power_drag(tel, Vehicle())
    assert 400e3 < fit.power < 700e3 and 0.6 < fit.cda < 1.3
