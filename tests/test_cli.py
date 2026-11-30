import json

from typer.testing import CliRunner

from lapopt.cli import app

runner = CliRunner()


def test_tracks_lists_monza():
    r = runner.invoke(app, ["tracks"])
    assert r.exit_code == 0 and "Monza" in r.stdout


def test_solve_circle_writes_outputs(tmp_path):
    r = runner.invoke(app, ["solve", "circle40", "--ds", "6", "--out", str(tmp_path)])
    assert r.exit_code == 0, r.stdout
    dest = tmp_path / "circle_R40"
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["solver_status"] == "Solve_Succeeded"
    for f in (
        "trajectory.csv",
        "racing_line.csv",
        "track_map.png",
        "speed_trace.png",
        "gg_diagram.png",
        "controls.png",
    ):
        assert (dest / f).exists()


def test_sensitivities_without_fd(tmp_path):
    r = runner.invoke(
        app, ["sensitivities", "circle40", "--ds", "6", "--no-fd", "--out", str(tmp_path)]
    )
    assert r.exit_code == 0, r.stdout
    data = json.loads((tmp_path / "circle_R40" / "sensitivities.json").read_text())
    assert data["lap_time_s"] > 0
