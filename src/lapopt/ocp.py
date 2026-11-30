"""Minimum-lap-time optimal control problem, transcribed by direct collocation.

Problem (spatial domain, closed lap of length S)::

    min_{x(s), u(s), z(s)}   T = integral_0^S  dt/ds(x, kappa) ds  +  regularisation
    s.t.    dx/ds = f(x, u, z, kappa(s))              vehicle dynamics
            0     = z - a(x, u, z)                   load-transfer consistency
            g(x, u, z) <= 0                          friction ellipses, power, ...
            -w_r(s) + b/2 <= n(s) <= w_l(s) - b/2    track limits
            x(0) = x(S), u(0) = u(S)                 periodic (flying lap)

The horizon is split into N equal intervals of length h. On each interval the state is a
degree-3 Lagrange polynomial through the Legendre collocation points; the controls and
algebraic variables are piecewise constant. Collocation turns the ODE into algebraic equality
constraints, and the resulting sparse NLP is solved with IPOPT (interior point, MUMPS linear
solver). CasADi's ``map`` builds the interval function once and evaluates it over all
intervals, which keeps graph construction and derivative evaluation fast.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from . import qss
from .model import (
    NU,
    NX,
    NZ,
    OUTPUT_NAMES,
    PARAM_NAMES,
    U_SCALE,
    X_SCALE,
    Z_SCALE,
    Model,
    build_model,
)
from .track import Track
from .vehicle import Vehicle

FZ_MIN = 0.3  # kN, minimum wheel load (no wheel lift)


@dataclass(frozen=True)
class OCPOptions:
    ds: float = 5.0  # target mesh size [m]
    degree: int = 3
    w_steer: float = 1e-3  # penalty on steering changes between intervals
    w_force: float = 1e-4  # penalty on drive/brake force changes between intervals
    overlap_tol: float = 0.01  # allowed drive x brake product, (1e4 N)^2 units
    max_iter: int = 3000
    tol: float = 1e-7
    print_level: int = 0
    ipopt: dict[str, Any] = field(default_factory=dict)


@dataclass
class Solution:
    track: Track
    veh: Vehicle
    s: np.ndarray  # interval start points [m]
    x: np.ndarray  # (N, NX)
    u: np.ndarray  # (N, NU)
    z: np.ndarray  # (N, NZ)
    t: np.ndarray  # elapsed time at s [s]
    lap_time: float
    outputs: dict[str, np.ndarray]
    success: bool
    status: str
    iterations: int
    solve_time: float
    regularisation: float
    xc: np.ndarray  # collocation states, (N, NX * degree)
    options: OCPOptions

    @property
    def v(self) -> np.ndarray:
        return self.x[:, 0]

    @property
    def n(self) -> np.ndarray:
        return self.x[:, 3]

    def racing_line(self) -> tuple[np.ndarray, np.ndarray]:
        return self.track.to_xy(self.s, self.n)


def collocation_coefficients(d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (tau, C, D, B): points, derivative matrix, continuity and quadrature weights."""
    tau = np.r_[0.0, ca.collocation_points(d, "legendre")]
    C = np.zeros((d + 1, d + 1))
    D = np.zeros(d + 1)
    B = np.zeros(d + 1)
    for j in range(d + 1):
        p = np.poly1d([1.0])
        for r in range(d + 1):
            if r != j:
                p *= np.poly1d([1.0, -tau[r]]) / (tau[j] - tau[r])
        D[j] = p(1.0)
        dp = np.polyder(p)
        for r in range(d + 1):
            C[j, r] = dp(tau[r])
        B[j] = np.polyint(p)(1.0)
    return tau, C, D, B


class LapTimeOCP:
    def __init__(self, track: Track, veh: Vehicle, options: OCPOptions | None = None) -> None:
        self.track, self.veh = track, veh
        self.opt = options or OCPOptions()
        self.model: Model = build_model(veh)
        self.N = max(round(track.length / self.opt.ds), 8)
        self.h = track.length / self.N
        self.s = np.arange(self.N) * self.h
        self._build()

    # ------------------------------------------------------------------ transcription
    def _build(self) -> None:
        d, N, h = self.opt.degree, self.N, self.h
        tau, C, D, B = collocation_coefficients(d)
        xs, us, zs = (np.array(a) for a in (X_SCALE, U_SCALE, Z_SCALE))

        x0 = ca.SX.sym("x0", NX)
        xc = ca.SX.sym("xc", NX, d)
        u = ca.SX.sym("u", NU)
        z = ca.SX.sym("z", NZ)
        kc = ca.SX.sym("kc", d)
        par = ca.SX.sym("p", len(PARAM_NAMES))
        X0, XC, U, Z = x0 * xs, xc * ca.repmat(xs, 1, d), u * us, z * zs
        res, x_end, dt = [], D[0] * X0, 0
        for j in range(1, d + 1):
            xp = C[0, j] * X0
            for r in range(1, d + 1):
                xp += C[r, j] * XC[:, r - 1]
            fj, dtj = self.model.ode(XC[:, j - 1], U, Z, kc[j - 1], par)
            res.append((h * fj - xp) / xs)
            x_end += D[j] * XC[:, j - 1]
            dt += B[j] * h * dtj
        g_path = self.model.path(X0, U, Z, par)
        g_alg = self.model.alg(X0, U, Z, par) / zs
        interval = ca.Function(
            "interval",
            [x0, xc, u, z, kc, par],
            [ca.vertcat(*res), x_end / xs, dt, g_path, g_alg],
        )
        imap = interval.map(N, "serial")

        X0v = ca.MX.sym("X0", NX, N)
        XCv = ca.MX.sym("XC", NX * d, N)
        Uv = ca.MX.sym("U", NU, N)
        Zv = ca.MX.sym("Z", NZ, N)
        Pv = ca.MX.sym("P", len(PARAM_NAMES))
        s_coll = self.s[None, :] + self.h * tau[1:, None]  # (d, N)
        KC = ca.DM(self.track.kappa_at(s_coll))
        XC_blocks = ca.reshape(XCv, NX, d * N)
        # map expects each interval's xc as an (NX, d) block: horizontally concatenated
        res, x_end, dt, g_path, g_alg = imap(X0v, XC_blocks, Uv, Zv, KC, Pv)

        X0_next = ca.horzcat(X0v[:, 1:], X0v[:, 0])
        U_next = ca.horzcat(Uv[:, 1:], Uv[:, 0])
        g_cont = x_end - X0_next
        du = U_next - Uv
        lap_time = ca.sum2(dt)
        reg = self.opt.w_steer * ca.sumsqr(du[0, :]) + self.opt.w_force * ca.sumsqr(du[1:, :])

        w = ca.vertcat(ca.vec(X0v), ca.vec(XCv), ca.vec(Uv), ca.vec(Zv))
        g = ca.vertcat(ca.vec(res), ca.vec(g_cont), ca.vec(g_path), ca.vec(g_alg))
        self._sizes = (NX * N, NX * d * N, NU * N, NZ * N)
        self._gsizes = (NX * d * N, NX * N, g_path.shape[0] * N, NZ * N)
        self._npath = g_path.shape[0]

        ipopt_opts = {
            "ipopt.max_iter": self.opt.max_iter,
            "ipopt.tol": self.opt.tol,
            "ipopt.print_level": self.opt.print_level,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.nlp_scaling_method": "gradient-based",
            "print_time": False,
            "expand": True,
        }
        ipopt_opts.update({f"ipopt.{k}": v for k, v in self.opt.ipopt.items()})
        self.solver = ca.nlpsol(
            "laptime", "ipopt", {"x": w, "p": Pv, "f": lap_time + reg, "g": g}, ipopt_opts
        )
        self._objective_parts = ca.Function("parts", [w, Pv], [lap_time, reg])
        # Envelope theorem: at a KKT point, dT*/dp = d/dp [f + lam_g' g] with (w, lam) fixed.
        lam_g = ca.MX.sym("lam_g", g.shape[0])
        lagr = lap_time + reg + ca.dot(lam_g, g)
        self._dlagr_dp = ca.Function("dL_dp", [w, lam_g, Pv], [ca.gradient(lagr, Pv)])
        self._bounds()

    def _bounds(self) -> None:
        d, N, veh = self.opt.degree, self.N, self.veh
        tau = collocation_coefficients(d)[0]
        xs, us, zs = (np.array(a) for a in (X_SCALE, U_SCALE, Z_SCALE))
        half = veh.width / 2

        def x_bounds(s_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            wl, wr = self.track.width_at(s_pts)
            lo = np.tile(np.array([5.0, -0.25, -3.0, 0.0, -1.0])[:, None], (1, s_pts.size))
            hi = np.tile(np.array([130.0, 0.25, 3.0, 0.0, 1.0])[:, None], (1, s_pts.size))
            lo[3] = -(wr.ravel() - half)
            hi[3] = wl.ravel() - half
            return lo / xs[:, None], hi / xs[:, None]

        lbx0, ubx0 = x_bounds(self.s)
        s_coll = (self.s[:, None] + self.h * tau[None, 1:]).ravel()  # interval-major
        lbxc_raw, ubxc_raw = x_bounds(s_coll)
        lbxc, ubxc = self._xc_layout(lbxc_raw), self._xc_layout(ubxc_raw)
        lbu = np.tile((np.array([-veh.delta_max, 0.0, -veh.brake_max]) / us)[:, None], (1, N))
        ubu = np.tile((np.array([veh.delta_max, 4e4, 0.0]) / us)[:, None], (1, N))
        lbz = np.tile((np.array([-80.0, -80.0]) / zs)[:, None], (1, N))
        ubz = -lbz
        self.lbw = np.concatenate([a.ravel(order="F") for a in (lbx0, lbxc, lbu, lbz)])
        self.ubw = np.concatenate([a.ravel(order="F") for a in (ubx0, ubxc, ubu, ubz)])

        n_res, n_cont, _, n_alg = self._gsizes
        p_lo = np.array([-np.inf] * 5 + [-np.inf] + [FZ_MIN] * 4)
        p_hi = np.array([0.0] * 5 + [self.opt.overlap_tol] + [np.inf] * 4)
        assert p_lo.size == self._npath
        self.lbg = np.concatenate([np.zeros(n_res + n_cont), np.tile(p_lo, N), np.zeros(n_alg)])
        self.ubg = np.concatenate([np.zeros(n_res + n_cont), np.tile(p_hi, N), np.zeros(n_alg)])

    def _xc_layout(self, arr: np.ndarray) -> np.ndarray:
        """(NX, N*d) interval-major samples -> (NX*d, N) matrix matching ``vec(XC)``."""
        d, N = self.opt.degree, self.N
        a = arr.reshape(NX, N, d)  # [state, interval, collocation point]
        return np.concatenate([a[:, :, j] for j in range(d)], axis=0)

    # ------------------------------------------------------------------ initial guess
    def initial_guess(self) -> np.ndarray:
        d, N, veh = self.opt.degree, self.N, self.veh
        xs, us, zs = (np.array(a) for a in (X_SCALE, U_SCALE, Z_SCALE))
        kappa = self.track.kappa_at(self.s)
        q = qss.simulate(veh, kappa, self.h)
        v = np.clip(q.v, 6.0, 120.0)
        x = np.vstack([v, np.zeros(N), v * kappa, np.zeros(N), np.zeros(N)])
        drag = 0.5 * veh.rho * veh.CdA * v**2
        f_long = veh.mass * q.ax + drag
        u = np.vstack(
            [
                np.clip(veh.wheelbase * kappa, -veh.delta_max, veh.delta_max),
                np.clip(f_long, 0.0, None),
                np.clip(f_long, -veh.brake_max, 0.0),
            ]
        )
        z = np.vstack([q.ax, v**2 * kappa])
        xc = np.concatenate([x] * d, axis=0)
        return self.pack(x, xc, u, z) / np.concatenate(
            [np.tile(xs, N), np.tile(xs, d * N), np.tile(us, N), np.tile(zs, N)]
        )

    def pack(self, x: np.ndarray, xc: np.ndarray, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.concatenate([a.ravel(order="F") for a in (x, xc, u, z)])

    def unpack(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d, N = self.opt.degree, self.N
        n1, n2, n3, _ = self._sizes
        xs, us, zs = (np.array(a) for a in (X_SCALE, U_SCALE, Z_SCALE))
        x = w[:n1].reshape(NX, N, order="F") * xs[:, None]
        xc = w[n1 : n1 + n2].reshape(NX * d, N, order="F") * np.tile(xs, d)[:, None]
        u = w[n1 + n2 : n1 + n2 + n3].reshape(NU, N, order="F") * us[:, None]
        z = w[n1 + n2 + n3 :].reshape(NZ, N, order="F") * zs[:, None]
        return x, xc, u, z

    # ------------------------------------------------------------------ solve
    def solve(
        self, w0: np.ndarray | None = None, params: dict[str, float] | None = None
    ) -> Solution:
        """Solve the NLP. ``params`` overrides entries of PARAM_NAMES without rebuilding."""
        p = list(self.model.p0)
        for k, val in (params or {}).items():
            p[PARAM_NAMES.index(k)] = float(val)
        self.p = p
        w0 = self.initial_guess() if w0 is None else w0
        t0 = time.perf_counter()
        sol = self.solver(x0=w0, p=p, lbx=self.lbw, ubx=self.ubw, lbg=self.lbg, ubg=self.ubg)
        elapsed = time.perf_counter() - t0
        stats = self.solver.stats()
        w = np.asarray(sol["x"]).ravel()
        self.last_w = w
        lap, reg = (float(v) for v in self._objective_parts(w, p))
        self.last_lam_g = np.asarray(sol["lam_g"]).ravel()
        x, xc, u, z = self.unpack(w)
        t = self._cumulative_time(x, xc, u, z)
        out = np.asarray(self.model.outputs.map(self.N)(x, u, z, p))
        return Solution(
            track=self.track,
            veh=self._vehicle_for(p),
            s=self.s.copy(),
            x=x.T,
            u=u.T,
            z=z.T,
            t=t,
            lap_time=lap,
            outputs={name: out[i] for i, name in enumerate(OUTPUT_NAMES)},
            success=bool(stats["success"]),
            status=str(stats["return_status"]),
            iterations=int(stats["iter_count"]),
            solve_time=elapsed,
            regularisation=reg,
            xc=xc.T,
            options=self.opt,
        )

    def _cumulative_time(
        self, x: np.ndarray, xc: np.ndarray, u: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        d = self.opt.degree
        tau, _, _, B = collocation_coefficients(d)
        s_coll = self.s[None, :] + self.h * tau[1:, None]
        kc = self.track.kappa_at(s_coll)
        dt = np.zeros(self.N)
        for j in range(d):
            xj = xc[j * NX : (j + 1) * NX]
            _, dtj = self.model.ode.map(self.N)(xj, u, z, kc[j][None, :], self.p)
            dt += B[j + 1] * self.h * np.asarray(dtj).ravel()
        return np.r_[0.0, np.cumsum(dt)[:-1]]

    def _vehicle_for(self, p: list[float]) -> Vehicle:
        changes: dict[str, float] = {
            name: val for name, val in zip(PARAM_NAMES, p, strict=True) if name != "mu_scale"
        }
        return self.veh.with_(**changes, mu_scale=p[PARAM_NAMES.index("mu_scale")])

    def sensitivities(self) -> dict[str, float]:
        """Lap-time sensitivity dT/dp [s per unit] at the last solution, from the multipliers."""
        grad = np.asarray(self._dlagr_dp(self.last_w, self.last_lam_g, self.p)).ravel()
        return dict(zip(PARAM_NAMES, grad.tolist(), strict=True))


def solve(track: Track, veh: Vehicle, options: OCPOptions | None = None) -> Solution:
    return LapTimeOCP(track, veh, options).solve()
