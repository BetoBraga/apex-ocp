"""Solve several circuits with one generic car and compare with 2024 qualifying.

Usage: python scripts/benchmark.py [--ds 5] [--out docs/results]
Writes ``benchmark.json`` and ``benchmark.md`` and per-track speed-trace figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lapopt import LapTimeOCP, OCPOptions, Vehicle, load_tum, plots, telemetry

CIRCUITS = {
    "Monza": "Italian Grand Prix",
    "Silverstone": "British Grand Prix",
    "Suzuka": "Japanese Grand Prix",
    "Budapest": "Hungarian Grand Prix",
    "Spielberg": "Austrian Grand Prix",
    "Sakhir": "Bahrain Grand Prix",
}


def write_tables(rows: list[dict[str, object]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(rows, indent=2))
    head = (
        "| Track | Sim [s] | Fastest 2024 Q [s] | Error | Speed RMSE [km/h] | r | "
        "Top speed sim/real [km/h] | Min speed sim/real [km/h] |"
    )
    lines = [head, "|" + "---|" * 8]
    for r in rows:
        lines.append(
            f"| {r['track']} | {r['lap_time_sim_s']:.2f} | {r['lap_time_real_s']:.3f} "
            f"({r['pole_driver']}) | {r['error_pct']:+.1f} % | {r['speed_rmse_kph']:.1f} | "
            f"{r['speed_corr']:.3f} | {r['top_speed_sim_kph']:.0f} / {r['top_speed_real_kph']:.0f}"
            f" | {r['min_speed_sim_kph']:.0f} / {r['min_speed_real_kph']:.0f} |"
        )
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=float, default=5.0)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    ap.add_argument("--tracks", nargs="*", default=list(CIRCUITS))
    args = ap.parse_args()
    veh = Vehicle()
    rows = []
    for name in args.tracks:
        event = CIRCUITS[name]
        tr = load_tum(name)
        sol = LapTimeOCP(tr, veh, OCPOptions(ds=args.ds)).solve()
        drv, lap, t_real = telemetry.fastest_lap(args.year, event)
        tel = telemetry.fetch(args.year, event, "Qualifying", drv, lap)
        c = telemetry.compare(sol, tel)
        plots.speed_trace(sol, args.out / name / "speed_trace.png", comparison=c)
        plots.track_map(sol, args.out / name / "track_map.png")
        row = {
            "track": name,
            "length_m": round(tr.length, 1),
            "lap_time_sim_s": round(sol.lap_time, 3),
            "pole_driver": drv,
            "lap_time_real_s": t_real,
            "error_pct": round(100 * (sol.lap_time - t_real) / t_real, 2),
            "speed_rmse_kph": round(c.rmse_kph, 1),
            "speed_corr": round(c.corr, 3),
            "top_speed_sim_kph": round(c.top_speed_sim_kph, 1),
            "top_speed_real_kph": round(c.top_speed_real_kph, 1),
            "min_speed_sim_kph": round(c.min_speed_sim_kph, 1),
            "min_speed_real_kph": round(c.min_speed_real_kph, 1),
            "iterations": sol.iterations,
            "solve_time_s": round(sol.solve_time, 1),
            "status": sol.status,
        }
        print(json.dumps(row))
        rows.append(row)
    write_tables(rows, args.out)


if __name__ == "__main__":
    main()
