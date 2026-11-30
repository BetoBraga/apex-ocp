"""Compare the optimal lap with a real qualifying lap from public F1 telemetry.

Telemetry comes from the TracingInsights mirror on GitHub (same source as the f1-stint-lab
project): ``{year}/main/{Event}/{Session}/{DRIVER}/{lap}_tel.json``. Car data is sampled at
roughly 4 Hz and speeds are integer km/h, so derivatives need smoothing.

Two things are done with it:

* :func:`compare` puts the simulated and the real speed traces on a common distance grid
  (the two reference lines have slightly different lengths, so distance is normalised) and
  reports error metrics.
* :func:`identify_power_drag` estimates effective wheel power and drag area from full-throttle
  straights by linear least squares on ``m a + m g c_rr = P / v - 0.5 rho CdA v^2``. This is a
  small, honest example of system identification: two parameters, a physical model, residuals
  and confidence intervals.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .ocp import Solution
from .vehicle import G, Vehicle

TI_URL = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{path}"


@dataclass(frozen=True)
class Telemetry:
    time: np.ndarray  # s
    distance: np.ndarray  # m
    speed: np.ndarray  # m/s
    throttle: np.ndarray  # %
    brake: np.ndarray  # bool
    label: str = ""

    @property
    def lap_time(self) -> float:
        return float(self.time[-1] - self.time[0])


def _clean(vals: list[object]) -> np.ndarray:
    return np.array([np.nan if v in (None, "None", "") else float(v) for v in vals])  # type: ignore[arg-type]


def parse(raw: dict[str, object], label: str = "") -> Telemetry:
    tel = raw.get("tel", raw)
    assert isinstance(tel, dict)
    t, d, v = _clean(tel["time"]), _clean(tel["distance"]), _clean(tel["speed"])
    thr = _clean(tel.get("throttle", [0] * len(t)))
    brk = np.nan_to_num(_clean(tel.get("brake", [0] * len(t)))) > 0
    ok = np.isfinite(t) & np.isfinite(d) & np.isfinite(v)
    d = np.maximum.accumulate(np.clip(d[ok], 0, None))
    return Telemetry(t[ok], d, v[ok] / 3.6, np.nan_to_num(thr[ok]), brk[ok], label)


def _get_json(year: int, path: str, cache_dir: str | Path) -> object:
    cache = Path(cache_dir) / str(year) / path
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        url = TI_URL.format(year=year, path=urllib.parse.quote(path))
        with urllib.request.urlopen(url, timeout=30) as resp:
            cache.write_bytes(resp.read())
    return json.loads(cache.read_text())


def fastest_lap(
    year: int, event: str, session: str = "Qualifying", cache_dir: str | Path = ".cache/telemetry"
) -> tuple[str, int, float]:
    """Return ``(driver, lap, lap_time)`` of the fastest timed lap of a session."""
    drivers = _get_json(year, f"{event}/{session}/drivers.json", cache_dir)
    assert isinstance(drivers, dict)
    best: tuple[str, int, float] | None = None
    for entry in drivers["drivers"]:
        drv = entry["driver"]
        try:
            laps = _get_json(year, f"{event}/{session}/{drv}/laptimes.json", cache_dir)
        except OSError:
            continue
        assert isinstance(laps, dict)
        times = _clean(laps["time"])
        deleted = laps.get("del", [False] * len(times))
        for lap_no, t, dele in zip(laps["lap"], times, deleted, strict=False):
            if np.isfinite(t) and not dele and (best is None or t < best[2]):
                best = (drv, int(lap_no), float(t))
    if best is None:
        raise LookupError(f"no timed laps in {year} {event} {session}")
    return best


def fetch(
    year: int,
    event: str,
    session: str,
    driver: str,
    lap: int,
    cache_dir: str | Path = ".cache/telemetry",
) -> Telemetry:
    raw = _get_json(year, f"{event}/{session}/{driver}/{lap}_tel.json", cache_dir)
    assert isinstance(raw, dict)
    return parse(raw, label=f"{driver} {year} {event} {session} L{lap}")


@dataclass(frozen=True)
class Comparison:
    grid: np.ndarray  # normalised distance [0, 1)
    v_sim: np.ndarray
    v_real: np.ndarray
    shift_m: float
    rmse_kph: float
    corr: float
    lap_time_sim: float
    lap_time_real: float
    top_speed_sim_kph: float
    top_speed_real_kph: float
    min_speed_sim_kph: float
    min_speed_real_kph: float


def compare(sol: Solution, tel: Telemetry, n: int = 2000, max_shift_m: float = 150.0) -> Comparison:
    grid = np.linspace(0, 1, n, endpoint=False)
    s_sim = np.append(sol.s, sol.track.length) / sol.track.length
    v_sim = np.interp(grid, s_sim, np.append(sol.v, sol.v[0]))
    d_real = (tel.distance - tel.distance[0]) / (tel.distance[-1] - tel.distance[0])
    v_real = np.interp(grid, d_real, tel.speed)
    # the two reference lines may not start at exactly the same point: align by circular shift
    max_k = int(max_shift_m / sol.track.length * n)
    shifts = range(-max_k, max_k + 1)
    errs = [np.mean((np.roll(v_sim, k) - v_real) ** 2) for k in shifts]
    k_best = list(shifts)[int(np.argmin(errs))]
    v_sim = np.roll(v_sim, k_best)
    diff = (v_sim - v_real) * 3.6
    return Comparison(
        grid=grid,
        v_sim=v_sim,
        v_real=v_real,
        shift_m=k_best * sol.track.length / n,
        rmse_kph=float(np.sqrt(np.mean(diff**2))),
        corr=float(np.corrcoef(v_sim, v_real)[0, 1]),
        lap_time_sim=sol.lap_time,
        lap_time_real=tel.lap_time,
        top_speed_sim_kph=float(v_sim.max() * 3.6),
        top_speed_real_kph=float(v_real.max() * 3.6),
        min_speed_sim_kph=float(v_sim.min() * 3.6),
        min_speed_real_kph=float(v_real.min() * 3.6),
    )


@dataclass(frozen=True)
class PowerDragFit:
    power: float  # W
    cda: float  # m^2
    power_ci: tuple[float, float]
    cda_ci: tuple[float, float]
    n_samples: int
    rmse_acc: float  # m/s^2


def identify_power_drag(
    tel: Telemetry, veh: Vehicle, min_speed_kph: float = 180.0, window: int = 7
) -> PowerDragFit:
    """Least-squares fit of wheel power and CdA on full-throttle, high-speed samples.

    Downforce enters only through rolling resistance, taken from ``veh``. Samples are on a
    non-uniform time base, so speed is first interpolated to a uniform 0.25 s grid.
    """
    t_u = np.arange(tel.time[0], tel.time[-1], 0.25)
    v_u = np.interp(t_u, tel.time, tel.speed)
    thr_u = np.interp(t_u, tel.time, tel.throttle)
    brk_u = np.interp(t_u, tel.time, tel.brake.astype(float)) > 0
    v_s = savgol_filter(v_u, window, 2)
    a = savgol_filter(v_u, window, 2, deriv=1, delta=0.25)
    # require full throttle over the whole smoothing window, not just the sample itself
    full = np.convolve(thr_u >= 99, np.ones(window), mode="same") >= window
    mask = full & ~brk_u & (v_s * 3.6 >= min_speed_kph)
    v, acc = v_s[mask], a[mask]
    m = veh.mass
    rr = veh.c_rr * (m * G + 0.5 * veh.rho * veh.ClA * v**2)
    y = m * acc + rr
    X = np.c_[1.0 / v, -0.5 * veh.rho * v**2]
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ theta
    dof = max(len(y) - 2, 1)
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    p, c = float(theta[0]), float(theta[1])
    return PowerDragFit(
        power=p,
        cda=c,
        power_ci=(p - 1.96 * se[0], p + 1.96 * se[0]),
        cda_ci=(c - 1.96 * se[1], c + 1.96 * se[1]),
        n_samples=int(mask.sum()),
        rmse_acc=float(np.sqrt(sigma2) / m),
    )
