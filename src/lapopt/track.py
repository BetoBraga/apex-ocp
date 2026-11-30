"""Race track geometry in curvilinear (Frenet) coordinates.

A track is a closed reference line ``c(s)`` (here: the centreline of the TUMFTM
racetrack-database) plus the distances to the left and right boundaries measured along the
left-pointing normal. The optimal-control problem is posed in the spatial domain, so the only
geometric quantities it needs are the heading ``theta(s)``, the curvature
``kappa(s) = d theta / ds`` and the half widths ``w_left(s)``, ``w_right(s)``.

Raw centrelines are measured points (GPS / satellite imagery), so differentiating them twice
amplifies noise into curvature spikes that the optimiser would happily exploit. We therefore fit
a *periodic smoothing spline* through the points and re-parametrise it by arc length.
"""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep

TUM_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{name}.csv"
TUM_TRACKS = [
    "Austin",
    "BrandsHatch",
    "Budapest",
    "Catalunya",
    "Hockenheim",
    "IMS",
    "Melbourne",
    "MexicoCity",
    "Montreal",
    "Monza",
    "MoscowRaceway",
    "Norisring",
    "Nuerburgring",
    "Oschersleben",
    "Sakhir",
    "SaoPaulo",
    "Sepang",
    "Shanghai",
    "Silverstone",
    "Sochi",
    "Spa",
    "Spielberg",
    "Suzuka",
    "YasMarina",
    "Zandvoort",
]


@dataclass(frozen=True)
class Track:
    """Arc-length parametrised closed track sampled on a fine uniform grid."""

    name: str
    s: np.ndarray  # arc length [m], uniform, s[0] = 0, excludes the closing point
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray  # heading of the reference line [rad], unwrapped
    kappa: np.ndarray  # curvature [1/m], positive = left-hand turn
    w_left: np.ndarray  # distance from reference line to left boundary [m]
    w_right: np.ndarray  # distance from reference line to right boundary [m]
    length: float

    # ------------------------------------------------------------------ interpolation
    def _interp(self, arr: np.ndarray, s_query: np.ndarray | float) -> np.ndarray:
        sq = np.mod(np.asarray(s_query, dtype=float), self.length)
        s_ext = np.append(self.s, self.length)
        return np.interp(sq, s_ext, np.append(arr, arr[0]))

    def kappa_at(self, s_query: np.ndarray | float) -> np.ndarray:
        return self._interp(self.kappa, s_query)

    def width_at(self, s_query: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        return self._interp(self.w_left, s_query), self._interp(self.w_right, s_query)

    def theta_at(self, s_query: np.ndarray | float) -> np.ndarray:
        # theta is unwrapped; remove the 2*pi*k trend before interpolating periodically
        total_turn = self.theta[-1] + (self.theta[1] - self.theta[0]) - self.theta[0]
        ramp = total_turn * self.s / self.length
        sq = np.asarray(s_query, dtype=float)
        base = self._interp(self.theta - ramp, sq)
        return base + total_turn * sq / self.length

    def to_xy(self, s_query: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map curvilinear coordinates ``(s, n)`` (n positive to the left) to Cartesian."""
        xc, yc = self._interp(self.x, s_query), self._interp(self.y, s_query)
        th = self.theta_at(s_query)
        return xc - n * np.sin(th), yc + n * np.cos(th)

    def boundaries(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xl, yl = self.to_xy(self.s, self.w_left)
        xr, yr = self.to_xy(self.s, -self.w_right)
        return xl, yl, xr, yr


# ---------------------------------------------------------------------- construction
def from_points(
    name: str,
    xy: np.ndarray,
    w_right: np.ndarray,
    w_left: np.ndarray,
    smoothing: float = 0.5,
    step: float = 1.0,
) -> Track:
    """Build a :class:`Track` from closed-loop centreline points.

    ``smoothing`` is the RMS deviation [m] the spline is allowed to have from the input points
    (scipy's ``s`` = N * smoothing**2). The result is resampled every ``step`` metres.
    """
    xy = np.asarray(xy, dtype=float)
    if np.hypot(*(xy[0] - xy[-1])) < 1e-6:  # drop explicit closing point
        xy, w_right, w_left = xy[:-1], w_right[:-1], w_left[:-1]
    n_pts = len(xy)
    data = [xy[:, 0], xy[:, 1], np.asarray(w_right, float), np.asarray(w_left, float)]
    # close the loop for splprep(per=1)
    data = [np.append(d, d[0]) for d in data]
    chord = np.r_[0.0, np.cumsum(np.hypot(np.diff(data[0]), np.diff(data[1])))]
    u = chord / chord[-1]
    tck, _ = splprep(data, u=u, s=n_pts * smoothing**2, per=1, k=3)

    # arc length of the fitted curve, then invert u(s) on a fine grid
    u_fine = np.linspace(0.0, 1.0, 20 * n_pts + 1)
    dx, dy, _, _ = splev(u_fine, tck, der=1)
    speed = np.hypot(dx, dy)
    s_fine = np.r_[0.0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(u_fine))]
    length = float(s_fine[-1])

    n_out = max(round(length / step), 16)
    s = np.linspace(0.0, length, n_out, endpoint=False)
    uq = np.interp(s, s_fine, u_fine)
    x, y, wr, wl = splev(uq, tck)
    dx, dy, _, _ = splev(uq, tck, der=1)
    ddx, ddy, _, _ = splev(uq, tck, der=2)
    kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    theta = np.unwrap(np.arctan2(dy, dx))
    return Track(
        name=name,
        s=s,
        x=np.asarray(x),
        y=np.asarray(y),
        theta=theta,
        kappa=kappa,
        w_left=np.asarray(wl),
        w_right=np.asarray(wr),
        length=length,
    )


def parse_tum_csv(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.loadtxt(io.StringIO(text), delimiter=",", comments="#")
    return arr[:, :2], arr[:, 2], arr[:, 3]


def load_tum(
    name: str, cache_dir: str | Path = ".cache/tracks", smoothing: float = 0.5, step: float = 1.0
) -> Track:
    """Load a track from the TUMFTM racetrack-database (LGPL-3.0), caching the CSV locally."""
    if name not in TUM_TRACKS:
        raise ValueError(f"unknown track {name!r}; choose from {', '.join(TUM_TRACKS)}")
    path = Path(cache_dir) / f"{name}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TUM_URL.format(name=name), timeout=30) as resp:
            path.write_bytes(resp.read())
    xy, wr, wl = parse_tum_csv(path.read_text())
    return from_points(name, xy, wr, wl, smoothing=smoothing, step=step)


def load_csv(path: str | Path, smoothing: float = 0.5, step: float = 1.0) -> Track:
    """Load any CSV in the TUM format: ``x_m, y_m, w_tr_right_m, w_tr_left_m``."""
    p = Path(path)
    xy, wr, wl = parse_tum_csv(p.read_text())
    return from_points(p.stem, xy, wr, wl, smoothing=smoothing, step=step)


# ---------------------------------------------------------------------- synthetic tracks
def circle(radius: float = 50.0, width: float = 12.0, n: int = 400) -> Track:
    """Counter-clockwise circle, used for steady-state validation (constant kappa = 1/R)."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.c_[radius * np.cos(phi), radius * np.sin(phi)]
    half = np.full(n, width / 2)
    return from_points(f"circle_R{radius:g}", xy, half, half, smoothing=0.0)


def oval(
    straight: float = 400.0, radius: float = 60.0, width: float = 12.0, step: float = 2.0
) -> Track:
    """Two straights joined by two semicircles (stadium shape), counter-clockwise."""
    pts: list[tuple[float, float]] = []
    for xs in np.arange(0.0, straight, step):
        pts.append((xs, -radius))
    for phi in np.arange(-np.pi / 2, np.pi / 2, step / radius):
        pts.append((straight + radius * np.cos(phi), radius * np.sin(phi)))
    for xs in np.arange(straight, 0.0, -step):
        pts.append((xs, radius))
    for phi in np.arange(np.pi / 2, 3 * np.pi / 2, step / radius):
        pts.append((radius * np.cos(phi), radius * np.sin(phi)))
    xy = np.array(pts)
    half = np.full(len(xy), width / 2)
    return from_points("oval", xy, half, half, smoothing=0.05)
