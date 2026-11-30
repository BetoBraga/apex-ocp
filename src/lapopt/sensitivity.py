"""Lap-time sensitivities: the numbers a performance engineer asks for first.

At an optimum of ``min_w f(w, p) s.t. g(w, p) = 0 / <= 0`` the envelope theorem gives

    dT*/dp = d/dp [ f(w*, p) + lam*' g(w*, p) ]

with the primal-dual solution held fixed, so a *single* solve yields the sensitivity to every
parameter. We check it against central finite differences (two warm-started re-solves per
parameter), which also exposes any active-set changes the first-order result cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import PARAM_NAMES
from .ocp import LapTimeOCP


@dataclass(frozen=True)
class Perturbation:
    param: str
    delta: float  # absolute (or relative, if ``relative``) change
    label: str
    relative: bool = False


DEFAULT_PERTURBATIONS = (
    Perturbation("mass", 10.0, "+10 kg mass"),
    Perturbation("power", 10e3, "+10 kW power"),
    Perturbation("ClA", 0.05, "+5 % downforce", relative=True),
    Perturbation("CdA", 0.05, "+5 % drag", relative=True),
    Perturbation("mu_scale", 0.01, "+1 % tyre grip"),
    Perturbation("aero_f", 0.01, "+1 pt front aero balance"),
)


def lap_time_sensitivities(
    ocp: LapTimeOCP,
    perturbations: tuple[Perturbation, ...] = DEFAULT_PERTURBATIONS,
    finite_differences: bool = True,
) -> tuple[float, list[dict[str, object]]]:
    """Solve once at the nominal point, then report envelope and finite-difference deltas."""
    base = ocp.solve()
    w_star = ocp.last_w.copy()
    grad = ocp.sensitivities()
    p0 = dict(zip(PARAM_NAMES, ocp.model.p0, strict=True))
    rows: list[dict[str, object]] = []
    for pert in perturbations:
        step = pert.delta * p0[pert.param] if pert.relative else pert.delta
        row: dict[str, object] = {
            "label": pert.label,
            "param": pert.param,
            "step": step,
            "envelope_s": grad[pert.param] * step,
            "per_unit_s": grad[pert.param],
        }
        if finite_differences:
            up = ocp.solve(w0=w_star, params={pert.param: p0[pert.param] + step})
            dn = ocp.solve(w0=w_star, params={pert.param: p0[pert.param] - step})
            row["finite_diff_s"] = 0.5 * (up.lap_time - dn.lap_time)
            row["converged"] = up.success and dn.success
        rows.append(row)
    # leave the OCP at the nominal solution
    ocp.last_w = w_star
    return base.lap_time, rows
