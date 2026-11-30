import numpy as np
import pytest

from lapopt import LapTimeOCP, OCPOptions, Vehicle, circle, qss
from lapopt import sensitivity as S  # noqa: N812
from lapopt import validate as V  # noqa: N812
from lapopt.ocp import collocation_coefficients


def test_collocation_coefficients_exact_for_polynomials():
    tau, C, D, B = collocation_coefficients(3)
    assert B.sum() == pytest.approx(1.0)
    assert D.sum() == pytest.approx(1.0)
    # degree-3 polynomial p(t) = t^3: derivative at collocation points and end value exact
    p = tau**3
    for j in range(1, 4):
        assert C[:, j] @ p == pytest.approx(3 * tau[j] ** 2)
    assert D @ p == pytest.approx(1.0)
    # Gauss-Legendre quadrature with 3 points is exact up to degree 5
    assert B[1:] @ tau[1:] ** 5 == pytest.approx(1 / 6)


@pytest.mark.parametrize("radius", [30.0, 60.0])
def test_skidpad_matches_independent_steady_state(radius):
    veh = V.skidpad_vehicle(Vehicle())
    sol = LapTimeOCP(circle(radius, width=veh.width + 0.02), veh, OCPOptions(ds=4.0)).solve()
    assert sol.success
    v_ss = V.steady_state_speed(veh, radius)
    assert np.std(sol.v) < 1e-3
    assert sol.v.mean() == pytest.approx(v_ss, rel=2e-3)
    assert sol.v.mean() < V.skidpad_speed(veh, radius)
    assert sol.v.mean() > 0.9 * V.skidpad_speed(veh, radius)


def test_skidpad_bound_rejects_runaway_downforce():
    with pytest.raises(ValueError):
        V.skidpad_speed(Vehicle(ClA=50.0), 500.0)


def test_oval_solution_is_feasible_and_beats_centreline(oval_ocp):
    ocp, sol = oval_ocp
    centre = qss.simulate(sol.veh, ocp.track.kappa_at(sol.s), ocp.h)
    assert sol.lap_time < centre.lap_time
    wl, wr = ocp.track.width_at(sol.s)
    half = sol.veh.width / 2
    assert np.all(sol.n <= wl - half + 1e-6) and np.all(sol.n >= -(wr - half) - 1e-6)
    assert sol.regularisation < 1e-3 * sol.lap_time
    # uses (almost) all of the available track on corner entry and exit
    assert sol.n.max() > 0.9 * (wl.max() - half)
    assert np.all(np.diff(sol.t) > 0)
    assert sol.outputs["Fz_fl"].min() > 0


def test_reintegration_error_is_small(oval_ocp):
    _, sol = oval_ocp
    chk = V.integration_error(sol)
    assert chk.max_state_error.max() < 1e-2
    assert chk.lap_time_error < 1e-3


def test_envelope_sensitivities_match_finite_differences(oval_ocp):
    ocp, _ = oval_ocp
    perts = (S.Perturbation("mass", 10.0, "mass"), S.Perturbation("mu_scale", 0.01, "grip"))
    lap, rows = S.lap_time_sensitivities(ocp, perts)
    assert lap > 0
    for r in rows:
        assert r["converged"]
        assert r["envelope_s"] == pytest.approx(r["finite_diff_s"], rel=0.05)
    mass, grip = rows
    assert mass["envelope_s"] > 0 > grip["envelope_s"]


def test_params_override_without_rebuild(oval_ocp):
    ocp, sol = oval_ocp
    faster = ocp.solve(w0=ocp.last_w, params={"power": sol.veh.power * 1.2})
    assert faster.success and faster.lap_time < sol.lap_time
    assert faster.veh.power == pytest.approx(sol.veh.power * 1.2)
