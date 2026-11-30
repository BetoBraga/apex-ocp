import numpy as np
import pytest

from lapopt import track as T  # noqa: N812


def test_circle_geometry():
    tr = T.circle(50.0)
    assert tr.length == pytest.approx(2 * np.pi * 50.0, rel=1e-6)
    assert np.allclose(tr.kappa, 1 / 50.0, rtol=1e-3)
    # heading turns by exactly one revolution counter-clockwise
    assert tr.theta_at(tr.length) - tr.theta_at(0.0) == pytest.approx(2 * np.pi, rel=1e-6)


def test_oval_curvature_profile():
    tr = T.oval(straight=400.0, radius=60.0)
    assert tr.length == pytest.approx(2 * 400 + 2 * np.pi * 60, rel=5e-3)
    assert np.median(tr.kappa[tr.kappa > 0.01]) == pytest.approx(1 / 60, rel=0.05)
    # straights are straight
    assert np.mean(np.abs(tr.kappa) < 1e-3) > 0.5


def test_to_xy_offsets_along_left_normal():
    tr = T.circle(50.0)
    x, y = tr.to_xy(np.array([0.0, 10.0]), np.array([5.0, 5.0]))
    # counter-clockwise circle: left is towards the centre
    assert np.hypot(x, y) == pytest.approx([45.0, 45.0], abs=1e-3)


def test_periodic_interpolation_wraps():
    tr = T.circle(30.0)
    assert tr.kappa_at(tr.length + 1.0) == pytest.approx(tr.kappa_at(1.0))
    wl, wr = tr.width_at(np.array([0.0, tr.length * 1.5]))
    assert np.allclose(wl, 6.0) and np.allclose(wr, 6.0)


def test_load_csv_tum_format(tmp_path):
    phi = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    rows = np.c_[100 * np.cos(phi), 60 * np.sin(phi), np.full(200, 5.0), np.full(200, 6.0)]
    p = tmp_path / "ellipse.csv"
    np.savetxt(p, rows, delimiter=",", header="x_m,y_m,w_tr_right_m,w_tr_left_m")
    tr = T.load_csv(p, smoothing=0.0)
    assert tr.name == "ellipse"
    assert np.allclose(tr.w_left, 6.0, atol=1e-6) and np.allclose(tr.w_right, 5.0, atol=1e-6)
    # ellipse curvature extremes: a/b^2 and b/a^2
    assert tr.kappa.max() == pytest.approx(100 / 60**2, rel=1e-2)
    assert tr.kappa.min() == pytest.approx(60 / 100**2, rel=1e-2)


def test_load_tum_rejects_unknown_track():
    with pytest.raises(ValueError, match="unknown track"):
        T.load_tum("Interlagos2")


@pytest.mark.network
def test_load_tum_monza(tmp_path):
    tr = T.load_tum("Monza", cache_dir=tmp_path)
    assert tr.length == pytest.approx(5790, rel=0.01)
