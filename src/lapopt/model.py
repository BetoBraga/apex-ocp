"""Dynamic single-track vehicle model with nonlinear load transfer, in the spatial domain.

States ``x = [v, beta, omega, n, xi]``
    v      speed of the CoG [m/s]
    beta   side-slip angle at the CoG [rad]
    omega  yaw rate [rad/s]
    n      lateral offset from the reference line, positive left [m]
    xi     heading of the car relative to the reference line [rad]

Controls ``u = [delta, F_drive, F_brake]``
    delta     steering angle at the front wheels [rad]
    F_drive   rear-axle drive force, >= 0 [N]
    F_brake   total brake force, <= 0 [N], split front/rear by the brake bias

Algebraic variables ``z = [ax, ay]``
    Body-frame accelerations used to compute load transfer. They are decision variables with
    the consistency constraint ``z = a(x, u, z)`` because wheel loads depend on the
    accelerations, which depend on the tyre forces, which depend on the wheel loads.

Each axle is a lumped pair of wheels: both wheels share the axle slip angle but carry their own
load, so lateral load transfer reduces axle grip through the tyre's load sensitivity. This is
the main effect a two-track model adds over a bicycle model for lap-time purposes, at a
fraction of the cost.

Time-domain equations (see README for the derivation)::

    v'     = ( FX cos(beta) + FY sin(beta)) / m
    beta'  = (-FX sin(beta) + FY cos(beta)) / (m v) - omega
    omega' = MZ / Iz
    n'     = v sin(xi + beta)
    xi'    = omega - kappa(s) * s'
    s'     = v cos(xi + beta) / (1 - n kappa(s))

Spatial domain: ``dx/ds = x' / s'``, so lap time is ``T = integral of 1/s' ds``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import casadi as ca

from .vehicle import G, Tyre, Vehicle

NX, NU, NZ = 5, 3, 2
STATE_NAMES = ("v", "beta", "omega", "n", "xi")
CONTROL_NAMES = ("delta", "F_drive", "F_brake")
ALG_NAMES = ("ax", "ay")

# Characteristic magnitudes used to scale decision variables to O(1) for IPOPT.
X_SCALE = (50.0, 0.05, 1.0, 5.0, 0.1)
U_SCALE = (0.05, 1e4, 1e4)
Z_SCALE = (20.0, 20.0)


def mu_of_load(t: Tyre, fz):  # type: ignore[no-untyped-def]
    return t.mu0 * (1.0 + t.dmu * (fz - t.Fz0) / t.Fz0)


def magic_formula(t: Tyre, alpha, fz):  # type: ignore[no-untyped-def]
    """Lateral tyre force [N] for slip angle ``alpha`` [rad] and vertical load ``fz`` [N]."""
    d = mu_of_load(t, fz) * fz
    ba = t.B * alpha
    return d * ca.sin(t.C * ca.atan(ba - t.E * (ba - ca.atan(ba))))


@dataclass(frozen=True)
class Model:
    veh: Vehicle
    ode: ca.Function  # (x, u, z, kappa, p) -> (dx/ds, dt/ds)
    path: ca.Function  # (x, u, z, p) -> path-constraint expressions g (see PATH_NAMES)
    alg: ca.Function  # (x, u, z, p) -> z - a(x, u, z)
    outputs: ca.Function  # (x, u, z, p) -> diagnostic signals (see OUTPUT_NAMES)
    p0: list[float]  # numeric values of PARAM_NAMES for ``veh``


PATH_NAMES = (
    "ellipse_fl",
    "ellipse_fr",
    "ellipse_rl",
    "ellipse_rr",
    "power",
    "drive_brake_overlap",
    "fz_fl",
    "fz_fr",
    "fz_rl",
    "fz_rr",
)
OUTPUT_NAMES = (
    "Fz_fl",
    "Fz_fr",
    "Fz_rl",
    "Fz_rr",
    "Fy_f",
    "Fy_r",
    "alpha_f",
    "alpha_r",
    "ax",
    "ay",
    "drag",
    "downforce",
)


# Vehicle parameters kept symbolic in the NLP, so they can be changed without rebuilding the
# problem and their lap-time sensitivities follow from the multipliers (envelope theorem).
PARAM_NAMES = ("mass", "power", "ClA", "CdA", "aero_f", "mu_scale")


def param_values(veh: Vehicle) -> list[float]:
    return [1.0 if name == "mu_scale" else float(getattr(veh, name)) for name in PARAM_NAMES]


def _symbolic_vehicle(veh: Vehicle, p: ca.SX) -> Vehicle:
    changes = {name: p[i] for i, name in enumerate(PARAM_NAMES) if name != "mu_scale"}
    mu = p[PARAM_NAMES.index("mu_scale")]
    return replace(
        veh,
        **changes,
        tyre_f=replace(veh.tyre_f, mu0=veh.tyre_f.mu0 * mu),
        tyre_r=replace(veh.tyre_r, mu0=veh.tyre_r.mu0 * mu),
    )


def build_model(veh_num: Vehicle) -> Model:
    p = ca.SX.sym("p", len(PARAM_NAMES))
    veh = _symbolic_vehicle(veh_num, p)
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    z = ca.SX.sym("z", NZ)
    kappa = ca.SX.sym("kappa")
    v, beta, omega, n, xi = (x[i] for i in range(NX))
    delta, f_drive, f_brake = (u[i] for i in range(NU))
    ax_lt, ay_lt = z[0], z[1]

    m, L = veh.mass, veh.wheelbase
    q = 0.5 * veh.rho * v**2
    downforce = veh.ClA * q
    drag = veh.CdA * q + veh.c_rr * (m * G + downforce)

    # --- wheel loads: static + aero + longitudinal and lateral transfer -----------------
    fz_f = m * G * veh.lr / L - m * ax_lt * veh.h_cg / L + veh.aero_f * downforce
    fz_r = m * G * veh.lf / L + m * ax_lt * veh.h_cg / L + (1 - veh.aero_f) * downforce
    dfz_f = veh.roll_f * m * ay_lt * veh.h_cg / veh.track_f
    dfz_r = (1 - veh.roll_f) * m * ay_lt * veh.h_cg / veh.track_r
    # ay > 0 is a left-hand turn, so the right-hand wheels are on the outside
    fz_fl, fz_fr = fz_f / 2 - dfz_f, fz_f / 2 + dfz_f
    fz_rl, fz_rr = fz_r / 2 - dfz_r, fz_r / 2 + dfz_r

    # --- slip angles and tyre forces ------------------------------------------------------
    vx = v * ca.cos(beta)
    alpha_f = delta - ca.atan((v * ca.sin(beta) + veh.lf * omega) / vx)
    alpha_r = -ca.atan((v * ca.sin(beta) - veh.lr * omega) / vx)
    fy_f = magic_formula(veh.tyre_f, alpha_f, fz_fl) + magic_formula(veh.tyre_f, alpha_f, fz_fr)
    fy_r = magic_formula(veh.tyre_r, alpha_r, fz_rl) + magic_formula(veh.tyre_r, alpha_r, fz_rr)
    fx_f = veh.brake_bias * f_brake
    fx_r = f_drive + (1 - veh.brake_bias) * f_brake

    # --- body-frame resultants ------------------------------------------------------------
    fx_body = fx_r + fx_f * ca.cos(delta) - fy_f * ca.sin(delta) - drag
    fy_body = fy_r + fx_f * ca.sin(delta) + fy_f * ca.cos(delta)
    mz = veh.lf * (fx_f * ca.sin(delta) + fy_f * ca.cos(delta)) - veh.lr * fy_r

    v_dot = (fx_body * ca.cos(beta) + fy_body * ca.sin(beta)) / m
    beta_dot = (-fx_body * ca.sin(beta) + fy_body * ca.cos(beta)) / (m * v) - omega
    omega_dot = mz / veh.Iz
    s_dot = v * ca.cos(xi + beta) / (1 - n * kappa)
    n_dot = v * ca.sin(xi + beta)
    xi_dot = omega - kappa * s_dot

    dt_ds = 1.0 / s_dot
    dx_ds = ca.vertcat(v_dot, beta_dot, omega_dot, n_dot, xi_dot) * dt_ds
    ode = ca.Function(
        "ode",
        [x, u, z, kappa, p],
        [dx_ds, dt_ds],
        ["x", "u", "z", "kappa", "p"],
        ["dx_ds", "dt_ds"],
    )

    # --- path constraints (ellipse/power/overlap <= 0, wheel loads >= FZ_MIN) ------------------
    def ellipse(t: Tyre, fx_w, fy_w, fz_w):  # type: ignore[no-untyped-def]
        cap = mu_of_load(t, fz_w) * fz_w
        return (fx_w / cap) ** 2 + (fy_w / cap) ** 2 - 1.0

    mf = magic_formula
    g = ca.vertcat(
        ellipse(veh.tyre_f, fx_f / 2, mf(veh.tyre_f, alpha_f, fz_fl), fz_fl),
        ellipse(veh.tyre_f, fx_f / 2, mf(veh.tyre_f, alpha_f, fz_fr), fz_fr),
        ellipse(veh.tyre_r, fx_r / 2, mf(veh.tyre_r, alpha_r, fz_rl), fz_rl),
        ellipse(veh.tyre_r, fx_r / 2, mf(veh.tyre_r, alpha_r, fz_rr), fz_rr),
        (f_drive * v - veh.power) / veh_num.power,
        -f_drive * f_brake / 1e8,  # drive and brake must not overlap (product ~ 0)
        fz_fl / 1e3,
        fz_fr / 1e3,
        fz_rl / 1e3,
        fz_rr / 1e3,
    )
    path = ca.Function("path", [x, u, z, p], [g])
    alg = ca.Function("alg", [x, u, z, p], [ca.vertcat(ax_lt - fx_body / m, ay_lt - fy_body / m)])
    outputs = ca.Function(
        "outputs",
        [x, u, z, p],
        [
            ca.vertcat(
                fz_fl,
                fz_fr,
                fz_rl,
                fz_rr,
                fy_f,
                fy_r,
                alpha_f,
                alpha_r,
                fx_body / m,
                fy_body / m,
                drag,
                downforce,
            )
        ],
    )
    return Model(
        veh=veh_num, ode=ode, path=path, alg=alg, outputs=outputs, p0=param_values(veh_num)
    )
