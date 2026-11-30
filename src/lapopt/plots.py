"""Static figures for reports (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from .ocp import Solution
from .qss import QSSResult
from .telemetry import Comparison

# Validated categorical order (blue, orange, aqua) and a single-hue sequential ramp.
SIM, REAL, BASE = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ["#cfe3fa", "#257de0", "#0b2f5c"])

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
    }
)


def _save(fig: plt.Figure, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _speed_line(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    vmin: float,
    vmax: float,
    closed: bool = True,
) -> LineCollection:
    pts = np.c_[np.r_[x, x[0]], np.r_[y, y[0]]] if closed else np.c_[x, y]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=SPEED_CMAP, linewidths=2.4)  # type: ignore[arg-type]
    lc.set_array(v[: len(segs)] * 3.6)
    lc.set_clim(vmin, vmax)
    ax.add_collection(lc)
    return lc


def track_map(sol: Solution, path: str | Path, zoom_m: float = 220.0) -> Path:
    """Full-lap racing line coloured by speed, plus a zoom on the slowest corner."""
    tr = sol.track
    xl, yl, xr, yr = tr.boundaries()
    x, y = sol.racing_line()
    vmin, vmax = sol.v.min() * 3.6, sol.v.max() * 3.6
    fig, (ax, az) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for bx, by in ((xl, yl), (xr, yr)):
        ax.plot(np.r_[bx, bx[0]], np.r_[by, by[0]], color=MUTED, lw=0.7)
    lc = _speed_line(ax, x, y, sol.v, vmin, vmax)
    ax.plot(x[0], y[0], "o", color=INK, ms=5)
    ax.annotate("start", (x[0], y[0]), xytext=(6, 6), textcoords="offset points", color=INK)
    ax.set_title(f"{tr.name}: optimal racing line, lap time {sol.lap_time:.3f} s", loc="left")

    # zoom window centred on the slowest point
    i0 = int(np.argmin(sol.v))
    win = np.abs(((tr.s - sol.s[i0] + tr.length / 2) % tr.length) - tr.length / 2) < zoom_m
    for bx, by in ((xl, yl), (xr, yr)):
        az.plot(bx[win], by[win], color=MUTED, lw=1.0)
    az.plot(tr.x[win], tr.y[win], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="centreline")
    swin = np.abs(((sol.s - sol.s[i0] + tr.length / 2) % tr.length) - tr.length / 2) < zoom_m
    idx = np.where(swin)[0]
    # keep the window contiguous across the start line
    order = np.argsort((sol.s[idx] - sol.s[i0] + tr.length / 2) % tr.length)
    idx = idx[order]
    _speed_line(az, x[idx], y[idx], sol.v[idx], vmin, vmax, closed=False)
    az.plot(x[i0], y[i0], "o", color=INK, ms=4)
    az.annotate(
        f"{sol.v[i0] * 3.6:.0f} km/h",
        (x[i0], y[i0]),
        xytext=(6, -12),
        textcoords="offset points",
        color=INK,
    )
    az.legend(loc="upper right", fontsize=8)
    az.set_title("slowest corner, zoomed", loc="left")
    for a in (ax, az):
        a.set_aspect("equal")
        a.grid(False)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    half = 0.55 * zoom_m
    az.set_xlim(x[i0] - half, x[i0] + half)
    az.set_ylim(y[i0] - half, y[i0] + half)
    cb = fig.colorbar(lc, ax=[ax, az], shrink=0.75, pad=0.03)
    cb.set_label("speed [km/h]")
    return _save(fig, path)


def speed_trace(
    sol: Solution,
    path: str | Path,
    comparison: Comparison | None = None,
    qss_centre: QSSResult | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    L = sol.track.length
    if comparison is not None:
        d = comparison.grid * L
        ax.plot(d, comparison.v_real * 3.6, color=REAL, label="real pole lap (telemetry)")
        ax.plot(d, comparison.v_sim * 3.6, color=SIM, label="optimal control")
    else:
        ax.plot(sol.s, sol.v * 3.6, color=SIM, label="optimal control")
    if qss_centre is not None:
        ax.plot(
            qss_centre.s,
            qss_centre.v * 3.6,
            color=BASE,
            lw=1.0,
            ls="--",
            label="QSS point mass on centreline",
        )
    ax.set_xlabel("distance [m]")
    ax.set_ylabel("speed [km/h]")
    ax.set_xlim(0, L)
    ax.legend(loc="lower right", ncol=3)
    title = "Speed trace"
    if comparison is not None:
        title += (
            f"  (RMSE {comparison.rmse_kph:.1f} km/h, r = {comparison.corr:.3f}; "
            f"sim {comparison.lap_time_sim:.2f} s vs real {comparison.lap_time_real:.2f} s)"
        )
    ax.set_title(title, loc="left")
    return _save(fig, path)


def gg_diagram(sol: Solution, path: str | Path) -> Path:
    ax_g = sol.outputs["ax"] / 9.81
    ay_g = sol.outputs["ay"] / 9.81
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(ay_g, ax_g, c=sol.v * 3.6, cmap=SPEED_CMAP, s=9, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("speed [km/h]")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("lateral acceleration [g]")
    ax.set_ylabel("longitudinal acceleration [g]")
    ax.set_aspect("equal")
    ax.set_title("g-g diagram of the optimal lap")
    return _save(fig, path)


def controls(sol: Solution, path: str | Path) -> Path:
    fig, axes = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True)
    s = sol.s
    axes[0].plot(s, np.degrees(sol.u[:, 0]), color=SIM)
    axes[0].set_ylabel("steer [deg]")
    axes[1].plot(s, sol.u[:, 1] / 1e3, color=SIM, label="drive")
    axes[1].plot(s, sol.u[:, 2] / 1e3, color=REAL, label="brake")
    axes[1].set_ylabel("force [kN]")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8)
    wl, wr = sol.track.width_at(s)
    half = sol.veh.width / 2
    axes[2].fill_between(s, -(wr - half), wl - half, color=GRID, lw=0, label="usable width")
    axes[2].plot(s, sol.n, color=SIM, label="lateral offset")
    axes[2].set_ylabel("n [m]")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8)
    axes[3].plot(s, np.degrees(sol.x[:, 1]), color=SIM)
    axes[3].set_ylabel("side slip [deg]")
    axes[3].set_xlabel("distance [m]")
    axes[0].set_title("Optimal controls and states", loc="left")
    return _save(fig, path)


def sensitivity_bars(rows: list[dict[str, object]], path: str | Path) -> Path:
    labels = [str(r["label"]) for r in rows]
    env = np.array([float(r["envelope_s"]) for r in rows])  # type: ignore[arg-type]
    fd = np.array([float(r["finite_diff_s"]) for r in rows])  # type: ignore[arg-type]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(rows) + 1))
    ax.barh(y + 0.18, env, height=0.34, color=SIM, label="envelope theorem (one solve)")
    ax.barh(y - 0.18, fd, height=0.34, color=REAL, label="finite difference (re-solve)")
    for yi, val in zip(y, env, strict=True):
        ax.annotate(
            f"{val:+.3f} s",
            (val, yi + 0.18),
            xytext=(4 if val >= 0 else -4, 0),
            textcoords="offset points",
            va="center",
            ha="left" if val >= 0 else "right",
            color=INK,
            fontsize=8,
        )
    ax.set_yticks(y, labels)
    ax.axvline(0, color=MUTED, lw=0.8)
    lim = 1.3 * max(np.abs(env).max(), np.abs(fd).max())
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("lap-time change [s]")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8)
    ax.set_title("Lap-time sensitivities", loc="left", pad=22)
    return _save(fig, path)


def mesh_convergence(rows: list[tuple[float, float, int]], path: str | Path) -> Path:
    ds = np.array([r[0] for r in rows])
    t = np.array([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(ds, t, "o-", color=SIM, ms=6)
    for d_i, t_i in zip(ds, t, strict=True):
        ax.annotate(
            f"{t_i:.3f}",
            (d_i, t_i),
            xytext=(5, 4),
            textcoords="offset points",
            color=INK,
            fontsize=8,
        )
    ax.invert_xaxis()
    ax.set_xlabel("mesh size h [m]")
    ax.set_ylabel("lap time [s]")
    ax.set_title("Mesh convergence", loc="left")
    return _save(fig, path)
