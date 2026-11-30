"""Command-line interface: ``lapopt --help``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from . import plots, qss, sensitivity, telemetry, validate
from .ocp import LapTimeOCP, OCPOptions, Solution
from .track import TUM_TRACKS, Track, circle, load_csv, load_tum, oval
from .vehicle import Vehicle

app = typer.Typer(add_completion=False, help="Minimum-lap-time optimal control for an F1 car.")


def _track(name: str) -> Track:
    if name.endswith(".csv"):
        return load_csv(name)
    if name == "oval":
        return oval()
    if name.startswith("circle"):
        return circle(float(name.removeprefix("circle") or 50.0))
    return load_tum(name)


def _vehicle(config: Path | None) -> Vehicle:
    return Vehicle.from_json(config) if config else Vehicle()


def _write_solution(sol: Solution, out: Path) -> dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    cols = ["s", "t", "v", "beta", "omega", "n", "xi", "delta", "F_drive", "F_brake", "ax", "ay"]
    data = np.column_stack([sol.s, sol.t, sol.x, sol.u, sol.z])
    np.savetxt(out / "trajectory.csv", data, delimiter=",", header=",".join(cols), comments="")
    x, y = sol.racing_line()
    np.savetxt(
        out / "racing_line.csv", np.c_[sol.s, x, y], delimiter=",", header="s,x,y", comments=""
    )
    summary: dict[str, object] = {
        "track": sol.track.name,
        "length_m": round(sol.track.length, 2),
        "intervals": len(sol.s),
        "lap_time_s": round(sol.lap_time, 4),
        "regularisation_s": round(sol.regularisation, 5),
        "top_speed_kph": round(float(sol.v.max() * 3.6), 1),
        "min_speed_kph": round(float(sol.v.min() * 3.6), 1),
        "max_lateral_g": round(float(np.abs(sol.outputs["ay"]).max() / 9.81), 2),
        "max_braking_g": round(float(-sol.outputs["ax"].min() / 9.81), 2),
        "solver_status": sol.status,
        "iterations": sol.iterations,
        "solve_time_s": round(sol.solve_time, 1),
    }
    return summary


@app.command()
def tracks() -> None:
    """List the tracks available from the TUMFTM racetrack-database."""
    typer.echo("\n".join(TUM_TRACKS))


@app.command()
def solve(
    track: str = typer.Argument(..., help="TUM track name, a CSV path, 'oval' or 'circle<R>'"),
    config: Path | None = typer.Option(None, help="vehicle JSON (see configs/)"),
    ds: float = typer.Option(5.0, help="mesh size [m]"),
    out: Path = typer.Option(Path("results"), help="output directory"),
    verbose: bool = typer.Option(False, help="print IPOPT iterations"),
) -> None:
    """Solve the minimum-lap-time problem and write trajectory, summary and figures."""
    tr, veh = _track(track), _vehicle(config)
    sol = LapTimeOCP(tr, veh, OCPOptions(ds=ds, print_level=5 if verbose else 0)).solve()
    dest = out / tr.name
    summary = _write_solution(sol, dest)
    centre = qss.simulate(veh, tr.kappa_at(sol.s), tr.length / len(sol.s))
    summary["qss_centreline_lap_time_s"] = round(centre.lap_time, 3)
    plots.track_map(sol, dest / "track_map.png")
    plots.speed_trace(sol, dest / "speed_trace.png", qss_centre=centre)
    plots.gg_diagram(sol, dest / "gg_diagram.png")
    plots.controls(sol, dest / "controls.png")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))
    if not sol.success:
        raise typer.Exit(code=1)


@app.command()
def compare(
    track: str = typer.Argument(..., help="TUM track name"),
    year: int = typer.Option(...),
    event: str = typer.Option(..., help='e.g. "Italian Grand Prix"'),
    driver: str = typer.Option(..., help="three-letter code, e.g. NOR"),
    lap: int = typer.Option(...),
    session: str = typer.Option("Qualifying"),
    config: Path | None = typer.Option(None),
    ds: float = typer.Option(5.0),
    out: Path = typer.Option(Path("results")),
) -> None:
    """Solve, then compare with a real lap and identify effective power and drag area."""
    tr, veh = _track(track), _vehicle(config)
    tel = telemetry.fetch(year, event, session, driver, lap)
    sol = LapTimeOCP(tr, veh, OCPOptions(ds=ds)).solve()
    dest = out / tr.name
    summary = _write_solution(sol, dest)
    cmp_ = telemetry.compare(sol, tel)
    fit = telemetry.identify_power_drag(tel, veh)
    centre = qss.simulate(veh, tr.kappa_at(sol.s), tr.length / len(sol.s))
    summary["telemetry"] = {
        "lap": tel.label,
        "lap_time_real_s": round(cmp_.lap_time_real, 3),
        "speed_rmse_kph": round(cmp_.rmse_kph, 2),
        "speed_correlation": round(cmp_.corr, 4),
        "top_speed_real_kph": round(cmp_.top_speed_real_kph, 1),
        "min_speed_real_kph": round(cmp_.min_speed_real_kph, 1),
        "alignment_shift_m": round(cmp_.shift_m, 1),
        "identified_power_kw": round(fit.power / 1e3, 1),
        "identified_power_ci_kw": [round(c / 1e3, 1) for c in fit.power_ci],
        "identified_cda_m2": round(fit.cda, 3),
        "identified_cda_ci_m2": [round(c, 3) for c in fit.cda_ci],
        "identification_samples": fit.n_samples,
    }
    summary["qss_centreline_lap_time_s"] = round(centre.lap_time, 3)
    plots.track_map(sol, dest / "track_map.png")
    plots.speed_trace(sol, dest / "speed_trace.png", comparison=cmp_, qss_centre=None)
    plots.gg_diagram(sol, dest / "gg_diagram.png")
    plots.controls(sol, dest / "controls.png")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def sensitivities(
    track: str = typer.Argument(...),
    config: Path | None = typer.Option(None),
    ds: float = typer.Option(5.0),
    out: Path = typer.Option(Path("results")),
    no_fd: bool = typer.Option(False, help="skip the finite-difference cross-check"),
) -> None:
    """Lap-time sensitivities to mass, power, downforce, drag, grip and aero balance."""
    tr, veh = _track(track), _vehicle(config)
    ocp = LapTimeOCP(tr, veh, OCPOptions(ds=ds))
    lap, rows = sensitivity.lap_time_sensitivities(ocp, finite_differences=not no_fd)
    dest = out / tr.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sensitivities.json").write_text(
        json.dumps({"lap_time_s": lap, "rows": rows}, indent=2, default=float)
    )
    if not no_fd:
        plots.sensitivity_bars(rows, dest / "sensitivities.png")
    for r in rows:
        fd = f"{r['finite_diff_s']:+.4f}" if "finite_diff_s" in r else "   n/a"
        typer.echo(f"{r['label']:<28} envelope {r['envelope_s']:+.4f} s   finite diff {fd} s")


@app.command(name="validate")
def validate_cmd(out: Path = typer.Option(Path("results/validation"))) -> None:
    """Run the verification suite: skidpad, re-integration and mesh convergence."""
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {}
    veh = validate.skidpad_vehicle(Vehicle())
    skid = []
    for radius in (30.0, 50.0, 80.0):
        sol = LapTimeOCP(circle(radius, width=veh.width + 0.02), veh, OCPOptions(ds=4.0)).solve()
        skid.append(
            {
                "radius_m": radius,
                "ocp_speed": float(sol.v.mean()),
                "steady_state_nlp_speed": validate.steady_state_speed(veh, radius),
                "point_mass_bound": validate.skidpad_speed(veh, radius),
            }
        )
    report["skidpad"] = skid
    tr, car = oval(), Vehicle()
    sol = LapTimeOCP(tr, car, OCPOptions(ds=5.0)).solve()
    chk = validate.integration_error(sol)
    report["reintegration"] = {
        "max_scaled_state_error": chk.max_state_error.tolist(),
        "lap_time_collocation_s": chk.lap_time_collocation,
        "lap_time_integrated_s": chk.lap_time_integrated,
    }
    mesh = validate.mesh_study(tr, car, [10.0, 5.0, 2.5, 1.25])
    report["mesh"] = [{"ds": d, "lap_time_s": t, "iterations": i} for d, t, i in mesh]
    plots.mesh_convergence(mesh, out / "mesh_convergence.png")
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    typer.echo(json.dumps(report, indent=2))


if __name__ == "__main__":  # pragma: no cover
    app()
