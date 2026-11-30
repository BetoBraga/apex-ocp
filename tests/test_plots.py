import numpy as np

from lapopt import plots, qss
from lapopt import telemetry as T  # noqa: N812


def test_all_figures_render(oval_ocp, tmp_path):
    ocp, sol = oval_ocp
    centre = qss.simulate(sol.veh, ocp.track.kappa_at(sol.s), ocp.h)
    n = len(sol.s) + 1
    raw = {
        "tel": {
            "time": [*sol.t.tolist(), sol.lap_time],
            "distance": [*sol.s.tolist(), sol.track.length],
            "speed": (np.r_[sol.v, sol.v[0]] * 0.97 * 3.6).tolist(),
            "throttle": [100] * n,
            "brake": [0] * n,
        }
    }
    cmp_ = T.compare(sol, T.parse(raw))
    rows = [
        {"label": "a", "envelope_s": 0.1, "finite_diff_s": 0.11},
        {"label": "b", "envelope_s": -0.2, "finite_diff_s": -0.19},
    ]
    paths = [
        plots.track_map(sol, tmp_path / "map.png"),
        plots.speed_trace(sol, tmp_path / "s1.png", comparison=cmp_),
        plots.speed_trace(sol, tmp_path / "s2.png", qss_centre=centre),
        plots.gg_diagram(sol, tmp_path / "gg.png"),
        plots.controls(sol, tmp_path / "c.png"),
        plots.sensitivity_bars(rows, tmp_path / "sens.png"),
        plots.mesh_convergence([(10.0, 21.2, 100), (5.0, 21.1, 200)], tmp_path / "mesh.png"),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000
