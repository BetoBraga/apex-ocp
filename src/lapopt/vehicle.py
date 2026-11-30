"""Vehicle and tyre parameters.

Default numbers describe a *generic* ground-effect era F1 car assembled from public sources
(FIA technical regulations for mass and wheelbase envelope, published estimates for power,
aero coefficients and tyre grip). They are not any team's data. Every value can be overridden
from a JSON file, see ``configs/``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

G = 9.81


@dataclass(frozen=True)
class Tyre:
    """Pacejka Magic Formula (lateral) with linear load sensitivity of the friction coefficient.

    ``Fy = D sin(C atan(B a - E (B a - atan(B a))))`` with ``D = mu(Fz) Fz`` and
    ``mu(Fz) = mu0 * (1 + dmu * (Fz - Fz0) / Fz0)``.
    """

    B: float = 10.0
    C: float = 1.9
    E: float = 0.6
    mu0: float = 1.75
    Fz0: float = 4000.0  # nominal load [N]
    dmu: float = -0.10  # relative friction change per nominal load (load sensitivity)


@dataclass(frozen=True)
class Vehicle:
    mass: float = 805.0  # kg, minimum mass 798 kg + qualifying fuel
    Iz: float = 1200.0  # yaw inertia [kg m^2]
    lf: float = 1.98  # CoG to front axle [m]
    lr: float = 1.62  # CoG to rear axle [m] (wheelbase 3.6 m, ~45 % front weight)
    h_cg: float = 0.28  # CoG height [m]
    track_f: float = 1.60  # front track width [m]
    track_r: float = 1.55  # rear track width [m]
    width: float = 2.0  # overall car width [m], used for the track-limit constraint
    roll_f: float = 0.52  # front share of lateral load transfer (roll stiffness distribution)
    rho: float = 1.2  # air density [kg/m^3]
    ClA: float = 4.6  # downforce coefficient x area [m^2]
    CdA: float = 1.25  # drag coefficient x area [m^2]
    aero_f: float = 0.44  # front share of downforce (aero balance)
    power: float = 700e3  # power at the wheels [W] (ICE + MGU-K, after losses)
    brake_bias: float = 0.58  # front share of braking force
    brake_max: float = 60e3  # maximum total brake force [N] (tyres limit first in practice)
    c_rr: float = 0.015  # rolling resistance coefficient
    delta_max: float = 0.30  # steering angle limit at the wheels [rad]
    tyre_f: Tyre = field(default_factory=Tyre)
    tyre_r: Tyre = field(default_factory=Tyre)

    @property
    def wheelbase(self) -> float:
        return self.lf + self.lr

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Vehicle:
        d = dict(d)
        tf = Tyre(**d.pop("tyre_f", {}))
        tr = Tyre(**d.pop("tyre_r", {}))
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown vehicle parameters: {sorted(unknown)}")
        return cls(tyre_f=tf, tyre_r=tr, **d)

    @classmethod
    def from_json(cls, path: str | Path) -> Vehicle:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_(self, **changes: Any) -> Vehicle:
        """Return a copy with parameters changed; ``mu_scale`` scales both tyres' mu0."""
        mu_scale = changes.pop("mu_scale", None)
        v = replace(self, **changes)
        if mu_scale is not None:
            v = replace(
                v,
                tyre_f=replace(v.tyre_f, mu0=v.tyre_f.mu0 * mu_scale),
                tyre_r=replace(v.tyre_r, mu0=v.tyre_r.mu0 * mu_scale),
            )
        return v
