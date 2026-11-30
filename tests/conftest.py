import pytest

from lapopt import LapTimeOCP, OCPOptions, Vehicle, oval


@pytest.fixture(scope="session")
def oval_ocp():
    ocp = LapTimeOCP(oval(straight=300.0, radius=50.0), Vehicle(), OCPOptions(ds=6.0))
    sol = ocp.solve()
    assert sol.success, sol.status
    return ocp, sol
