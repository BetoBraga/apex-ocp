# apex-ocp

**Minimum-lap-time optimal control for a Formula 1 car: the fastest possible lap on a real
circuit, solved as one large nonlinear program.**

[![CI](https://github.com/BetoBraga/apex-ocp/actions/workflows/ci.yml/badge.svg)](https://github.com/BetoBraga/apex-ocp/actions/workflows/ci.yml)

Given a circuit and a car, `lapopt` finds the racing line, the speed profile and the
steering, throttle and brake inputs that minimise lap time, subject to the vehicle dynamics,
the tyres' friction limits, the engine's power and the track limits. This is the same class of
problem that F1 performance groups solve every day to evaluate setups and upgrades before the
car runs. The model and solver here are deliberately compact, but the method is the real one:
a dynamic vehicle model with a Pacejka tyre and load transfer, transcribed by direct
collocation and solved with CasADi + IPOPT. The result is then checked against analytical
solutions, an independent integrator and real 2024 qualifying telemetry.

![Monza: optimal racing line and the slowest corner](docs/figures/monza_track_map.png)

## Headline results

**Monza, generic 2024-style car, 1157 collocation intervals
(5 m), about 29 000 variables, solved in about two minutes on one CPU core:**

| | Optimal control | Real pole lap (NOR, 2024 Q3) |
|---|---|---|
| Lap time | **81.99 s** | 79.33 s |
| Top speed | 342 km/h | 347 km/h |
| Slowest point (first chicane) | 76 km/h | 73 km/h |
| Speed trace correlation | r = 0.984, RMSE 13.5 km/h | |

![Speed trace: optimal control vs Norris' 2024 pole lap](docs/figures/monza_speed_trace.png)

The car is a *generic* one built from public numbers, not a model of the McLaren, so the
3.4 % gap is a statement about the parameters, not the method. The trace tells you exactly
which parameters: braking points, top speeds and the slow chicanes line up, while the real car
is clearly quicker through the medium and high-speed corners (Lesmo 1 and 2, Ascari,
Parabolica). That is the signature of too little downforce, or too much tyre load
sensitivity, in the generic car, and it is the kind of reading a performance engineer does
with these plots.

### Six circuits, one car

The same car (no per-track setup) against the fastest lap of 2024 qualifying at each track,
run with `python scripts/benchmark.py`:

| Track | Sim [s] | Fastest 2024 Q [s] | Error | Speed RMSE [km/h] | r | Top speed sim/real [km/h] | Min speed sim/real [km/h] |
|---|---|---|---|---|---|---|---|
| Monza | 81.99 | 79.327 (NOR) | +3.4 % | 13.5 | 0.984 | 342 / 347 | 76 / 73 |
| Silverstone | 88.24 | 85.819 (RUS) | +2.8 % | 19.8 | 0.969 | 335 / 325 | 90 / 90 |
| Suzuka | 90.71 | 88.197 (VER) | +2.9 % | 22.0 | 0.962 | 335 / 324 | 62 / 74 |
| Budapest | 81.89 | 75.227 (NOR) | +8.9 % | 21.7 | 0.971 | 330 / 313 | 92 / 95 |
| Spielberg | 68.22 | 64.314 (VER) | +6.1 % | 21.5 | 0.959 | 332 / 324 | 72 / 67 |
| Sakhir | 91.13 | 89.165 (LEC) | +2.2 % | 19.2 | 0.973 | 338 / 319 | 67 / 65 |

The error is 2 to 3.5 % on four circuits and 6 to 9 % at the Red Bull Ring and the
Hungaroring. The traces say why: teams bolt on far more wing at those tracks, while the
generic car has one medium-downforce aero map. At the Hungaroring it is faster than Norris on
the straights (330 vs 313 km/h) and slower through every corner:

![Hungaroring speed trace](docs/figures/budapest_speed_trace.png)

That is a parameter problem, not a modelling one, and the sensitivity table below puts a
price on it: 5 % more downforce is worth more than half a second at Monza, where downforce
matters least.

## Lap-time sensitivities

One solve also gives the derivative of the lap time with respect to every car parameter, from
the Lagrange multipliers (envelope theorem, see below). Each one is cross-checked by
re-solving the problem with the parameter nudged up and down:

| Change (Monza) | Envelope theorem | Finite difference | |
|---|---|---|---|
| +10 kg mass | **+0.245 s** | +0.248 s | |
| +10 kW power | **-0.211 s** | -0.211 s | |
| +5 % downforce (C<sub>L</sub>A) | **-0.564 s** | -0.565 s | |
| +5 % drag (C<sub>D</sub>A) | **+0.477 s** | +0.477 s | |
| +1 % tyre grip | **-0.280 s** | -0.280 s | |
| +1 point front aero balance | **+0.162 s** | +0.163 s | |

The two columns agree to within 1.2 %, so the first-order answer can be trusted and the
optimum does not jump to a different active set for these step sizes. The mass number is
in line with the paddock rule of thumb of roughly 0.25 to 0.35 s per 10 kg. The ranking is
what makes Monza special: drag costs almost as much as downforce gains, which is why teams
bring their thinnest rear wing there. The front-balance result says the generic car is
already slightly oversteer-limited, so moving downforce forward costs time.

![Lap-time sensitivities at Monza](docs/figures/monza_sensitivities.png)

## Data-driven calibration from telemetry

Car power and drag are the two numbers teams guard most closely, but they leave a fingerprint
in public telemetry. On full-throttle straights the longitudinal equation is linear in them:

```math
m\,\dot v + c_{rr}\left(mg + \tfrac12\rho C_LA\,v^2\right) = P\cdot\frac{1}{v} \;-\; C_DA\cdot\tfrac12\rho v^2
```

so ordinary least squares on Norris' pole lap (speed smoothed with a Savitzky-Golay filter,
190 samples above 180 km/h at full throttle) gives:

| | Estimate | 95 % CI |
|---|---|---|
| Effective wheel power | **532 kW** | 516 to 548 kW |
| Drag area C<sub>D</sub>A | **0.89 m²** | 0.85 to 0.94 m² |

Both are physically sensible for Monza: a low-drag wing with DRS open in qualifying, and
less than nominal power at the wheels because of drivetrain losses and ERS deployment limits
(the car runs out of electrical energy on long straights, "clipping"). The fit is in
`lapopt.telemetry.identify_power_drag` and is tested on synthetic data with known parameters.
`configs/monza_telemetry_calibrated.json` holds the calibrated car.

Re-solving Monza with the calibrated car is instructive:

| Monza | Generic car | Calibrated P and C<sub>D</sub>A |
|---|---|---|
| Lap time | 81.99 s | 83.20 s |
| Speed correlation with the real lap | 0.984 | **0.989** |
| Speed RMSE | 13.5 km/h | 14.3 km/h |

![Monza with the telemetry-calibrated car](docs/figures/monza_calibrated_speed_trace.png)

The straights now match better (higher correlation) but the lap gets *slower*, because the
calibration removed power and nothing gave back the corner speed. That isolates the remaining
gap: it is in the corners, so downforce and tyre grip are the next parameters to identify,
which needs lateral data (for example the envelope of $`a_y`$ against speed from car position
data). Calibrating two parameters on the straights and seeing the error move to where the
model says it should is a better validation than fitting everything at once to hit the lap
time.

## The method

### 1. Track: curvilinear coordinates

Circuits come from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(centreline plus left and right widths, about every 5 m). The car's position is described
relative to the centreline by the arc length $`s`$ and the lateral offset $`n`$ (positive to the
left); its heading relative to the centreline is $`\xi`$. Everything the dynamics need from the
track is the centreline curvature $`\kappa(s)`$ and the widths $`w_l(s), w_r(s)`$.

Curvature is a second derivative of measured points, so it is noisy. The centreline is fitted
with a periodic cubic smoothing spline (allowed RMS deviation 0.5 m), re-parametrised by arc
length, and $`\kappa = (x'y'' - y'x'')/(x'^2 + y'^2)^{3/2}`$ is evaluated on the spline. Without
this the optimiser exploits curvature noise.

### 2. Vehicle: dynamic single-track model with load transfer

States $`x = (v, \beta, \omega, n, \xi)`$: speed, side-slip angle, yaw rate, lateral offset and
relative heading. Controls $`u = (\delta, F_d, F_b)`$: steering angle, rear drive force
$`\ge 0`$ and total brake force $`\le 0`$, split by the brake bias $`b`$. With body-frame force
resultants

```math
\begin{aligned}
F_X &= F_{x,r} + F_{x,f}\cos\delta - F_{y,f}\sin\delta - F_{\text{drag}} \\
F_Y &= F_{y,r} + F_{x,f}\sin\delta + F_{y,f}\cos\delta \\
M_Z &= l_f\,(F_{x,f}\sin\delta + F_{y,f}\cos\delta) - l_r\,F_{y,r}
\end{aligned}
```

the equations of motion are

```math
\dot v = \frac{F_X\cos\beta + F_Y\sin\beta}{m},\qquad
\dot\beta = \frac{-F_X\sin\beta + F_Y\cos\beta}{m v} - \omega,\qquad
\dot\omega = \frac{M_Z}{I_z}
```

```math
\dot s = \frac{v\cos(\xi+\beta)}{1 - n\kappa(s)},\qquad
\dot n = v\sin(\xi+\beta),\qquad
\dot\xi = \omega - \kappa(s)\,\dot s .
```

Aerodynamics: downforce $`C_LA\,q`$ split by the aero balance, drag $`C_DA\,q`$ with
$`q = \tfrac12\rho v^2`$, plus rolling resistance.

**Wheel loads.** Each axle is a pair of wheels that share the axle's slip angle but carry
their own load:

```math
F_{z,f} = mg\frac{l_r}{L} - m a_x\frac{h}{L} + a_f\,C_LA\,q,\qquad
\Delta F_{z,f} = \lambda_f\,\frac{m a_y h}{t_f}
```

(and the same at the rear with $`1-\lambda_f`$), where $`\lambda_f`$ is the front share of roll
stiffness. Inner and outer wheels get $`F_{z}/2 \mp \Delta F_z`$. Because the tyre's friction
coefficient drops with load (below), lateral load transfer costs axle grip, which is the main
effect a full two-track model adds for lap-time purposes.

Wheel loads depend on the accelerations, which depend on the tyre forces, which depend on the
wheel loads. Rather than iterating, $`a_x, a_y`$ are added to the NLP as **algebraic variables**
$`z`$ with the consistency constraint $`z = (F_X, F_Y)/m`$. The model is a semi-explicit DAE and
the solver resolves the loop.

### 3. Tyres: Pacejka Magic Formula with load sensitivity

```math
F_y = D\sin\!\Big(C\arctan\big(B\alpha - E\,(B\alpha - \arctan B\alpha)\big)\Big),\qquad
D = \mu(F_z)\,F_z,\qquad
\mu(F_z) = \mu_0\Big(1 + d_\mu\frac{F_z - F_{z0}}{F_{z0}}\Big)
```

with slip angles $`\alpha_f = \delta - \arctan\frac{v\sin\beta + l_f\omega}{v\cos\beta}`$ and
$`\alpha_r = -\arctan\frac{v\sin\beta - l_r\omega}{v\cos\beta}`$. Combined slip is handled with
a friction ellipse at every wheel, $`(F_x/\mu F_z)^2 + (F_y/\mu F_z)^2 \le 1`$, so braking or
traction eats into the lateral force available.

### 4. The optimal control problem

Time is not a good independent variable when the final time is the objective, so the problem
is posed in the **spatial domain**: $`dx/ds = \dot x/\dot s`$ and the lap time is an integral.

```math
\begin{aligned}
\min_{x(\cdot),\,u(\cdot),\,z(\cdot)}\quad & T = \int_0^{S}\frac{1-n\kappa}{v\cos(\xi+\beta)}\,ds
\;+\; \text{small rate penalties on } \delta, F_d, F_b \\
\text{s.t.}\quad & \frac{dx}{ds} = f\big(x,u,z,\kappa(s)\big)/\dot s, \qquad 0 = z - a(x,u,z) \\
& \text{friction ellipse at each wheel} \le 1, \qquad F_d\,v \le P_{\max}, \qquad F_d\,F_b \approx 0 \\
& -w_r(s) + \tfrac{b}{2} \le n(s) \le w_l(s) - \tfrac{b}{2}, \qquad F_{z,ij} \ge 300\ \text{N} \\
& x(0) = x(S),\; u(0) = u(S) \qquad \text{(periodic: a flying lap)}
\end{aligned}
```

### 5. Transcription: direct collocation

The lap is split into $`N`$ intervals of length $`h`$ (5 m by default). On each interval the state
is a degree-3 polynomial through the Legendre-Gauss points $`\tau_j`$; the controls and the
algebraic variables are constant per interval. With the Lagrange basis $`\ell_r`$ the dynamics
become algebraic equations at the collocation points,

```math
\sum_{r=0}^{3}\dot\ell_r(\tau_j)\,X_{k,r} = h\,f(X_{k,j}, U_k, Z_k, \kappa_{k,j}),\qquad j = 1,2,3,
```

continuity is $`X_{k+1,0} = \sum_r \ell_r(1)X_{k,r}`$ and the lap time is the Gauss quadrature
$`\sum_k\sum_j w_j\,h\,\dot s^{-1}(X_{k,j})`$. Implementation details that matter in practice:

* every variable and constraint is **scaled** to order one (speed by 50 m/s, forces by 10 kN,
  side slip by 0.05 rad, ...); IPOPT's convergence depends on it,
* the interval is built once as a symbolic CasADi function and **mapped** over all $`N`$
  intervals, then expanded to scalar expressions, so building and differentiating a 29 000
  variable problem takes well under a minute,
* the **warm start** comes from the QSS point-mass solver below run on the centreline, so the
  NLP starts from a physically sensible speed profile,
* exact Hessians come from CasADi's algorithmic differentiation; IPOPT (interior point,
  MUMPS) does the rest.

### 6. Baseline: quasi-steady-state point mass

`lapopt.qss` is the classic lap simulator: on a fixed path compute the cornering-limited
speed $`v^2|\kappa| = a_{y,\max}(v)`$, sweep forward with the traction/power limit and backward
with the braking limit inside a g-g ellipse, take the minimum. It shares the tyre and aero
parameters. On the Monza centreline it gives 89.6 s: following the centreline instead of using
the track width costs more than 7 s, which shows how much of lap time is the racing line.

### 7. Sensitivities from the multipliers

At a KKT point $`(w^*, \lambda^*)`$ of $`\min_w f(w,p)`$ s.t. $`g(w,p)`$, the derivative of the
optimal value with respect to a parameter is

```math
\frac{dT^*}{dp} = \frac{\partial}{\partial p}\Big[f(w^*,p) + \lambda^{*\top} g(w^*,p)\Big]
```

with $`w^*`$ and $`\lambda^*`$ held fixed (envelope theorem). Mass, power, $`C_LA`$, $`C_DA`$, aero
balance and a tyre grip scale are kept **symbolic** in the NLP, so this is one extra function
evaluation, and changing them later needs no rebuild (re-solves warm start from the previous
optimum and take a few dozen iterations).

## Validation

A lap-time number is only interesting if the machinery behind it is right. `lapopt validate`
and the test suite check the solver in layers:

**1. Steady-state cornering (skidpad).** On a circle the optimal lap is a constant-speed
steady state. With an idealised car (no drag, no load sensitivity, aero balance equal to the
weight distribution) the point mass has a closed-form limit

```math
v_{\max} = \sqrt{\frac{\mu g R}{1 - \mu\rho C_LA R / 2m}}
```

and the full model's maximum steady-state speed can be found with a separate, tiny NLP that
shares the equations but none of the collocation code.

| Radius | OCP (collocation, 4 m mesh) | Steady-state NLP | Point-mass bound |
|---|---|---|---|
| 30 m | 24.341 m/s | 24.346 m/s | 25.06 m/s |
| 50 m | 33.969 m/s | 33.974 m/s | 35.02 m/s |
| 80 m | 49.476 m/s | 49.482 m/s | 51.39 m/s |

The OCP matches the steady-state solution to 0.02 %, which verifies transcription, scaling and
periodicity. Both sit about 3 to 4 % under the point-mass bound, and that gap is physics: the
steered front tyre's lateral force has a component opposing the motion, which the rear tyres
must cancel with drive force, using up part of their friction ellipse.

**2. Re-integration.** The optimal controls are fed, interval by interval, to scipy's adaptive
RK45 (relative tolerance 1e-9) and the end states compared with the collocation solution on
the test oval: the largest error is 3.5e-3 of the characteristic scale (heading), under 2e-4
for every other state, and the integrated lap time differs from the collocation quadrature by
3.4e-5 s.

**3. Mesh convergence.** Same problem, mesh halved three times:

| Mesh h | 10 m | 5 m | 2.5 m | 1.25 m |
|---|---|---|---|---|
| Lap time (oval) | 21.196 s | 21.141 s | 21.120 s | 21.110 s |
| IPOPT iterations | 122 | 239 | 504 | 1055 |

<img src="docs/figures/mesh_convergence.png" width="420" alt="Mesh convergence">

The differences halve with the mesh (0.055, 0.021, 0.010 s), so convergence is first order:
the optimal brake and throttle inputs are close to bang-bang, and piecewise-constant controls
cannot place the switching points between mesh nodes. Richardson extrapolation puts the
5 m answer within 0.2 % of the continuous optimum, about 0.15 s at Monza; small compared
with the parameter uncertainty, and the reason 5 m is the default.

**4. Sensitivities.** Envelope-theorem derivatives against central finite differences (table
above), also enforced in the tests.

**5. Unit tests** for each layer: spline curvature on a circle and an ellipse against the
analytical values, Magic Formula peak and cornering stiffness ($`BCD`$), wheel loads summing to
weight plus downforce, the QSS forward sweep against an ODE integration, collocation weights
exact for polynomials, power and drag identification recovering known parameters from
synthetic noisy telemetry, and the CLI end to end.

More figures from the Monza solution:

![Optimal controls and states at Monza](docs/figures/monza_controls.png)

<img src="docs/figures/monza_gg_diagram.png" width="460" alt="g-g diagram">

The g-g diagram shows the expected shape for a downforce car: lateral and braking limits grow
with speed (darker points reach further out), up to about 3.9 g cornering and 6.7 g braking,
while traction is power-limited, so forward acceleration never exceeds about 1.7 g.

## Limitations (on purpose)

* **Generic car.** Parameters are public-domain estimates; a team would identify them from
  its own data. The calibration section shows how that loop works for power and drag.
* **No energy management.** Power is a constant cap; real cars deploy a limited ERS energy per
  lap, which the speed traces show as clipping at the end of long straights. Adding an energy
  state with a per-lap budget is a natural next step.
* **Steady aero, no ride height.** Downforce depends on speed only, not on pitch, ride height
  or yaw, which matters a lot for ground-effect cars.
* **Lumped axles.** A full two-track model with per-wheel slip and a limited-slip differential
  would capture traction better on corner exit.
* **Tyre without temperature or wear.** One grip level for the whole lap (see the sister project
  [f1-stint-lab](https://github.com/BetoBraga/f1-stint-lab) for degradation from race data).
* **2D track.** No elevation, banking or camber.

## Usage

```bash
pip install -e ".[dev]"

lapopt tracks                         # the 25 circuits of the TUM database
lapopt solve Monza --ds 5             # optimal lap, trajectory CSV, figures, summary.json
lapopt compare Monza --year 2024 --event "Italian Grand Prix" --driver NOR --lap 11
lapopt sensitivities Monza            # envelope theorem + finite-difference check
lapopt validate                       # skidpad, re-integration and mesh convergence
lapopt solve my_track.csv --config configs/f1_generic.json   # any CSV in the TUM format

python scripts/benchmark.py           # six circuits vs 2024 qualifying
make check                            # ruff, mypy, pytest
```

Outputs per track: `trajectory.csv` (s, t, every state, control and acceleration),
`racing_line.csv` (x, y), `summary.json` and the figures shown above.

## Project layout

```
src/lapopt/
  track.py        TUM database loader, smoothing spline, curvature, synthetic tracks
  vehicle.py      vehicle and tyre parameters (JSON in/out)
  model.py        single-track DAE with load transfer and Magic Formula tyres (CasADi)
  ocp.py          spatial-domain OCP, Legendre collocation, scaling, IPOPT, sensitivities
  qss.py          quasi-steady-state point-mass lap simulator (baseline + warm start)
  validate.py     skidpad bound, steady-state NLP, re-integration, mesh study
  sensitivity.py  envelope-theorem sensitivities with finite-difference cross-check
  telemetry.py    public F1 telemetry, trace comparison, power/drag identification
  plots.py        figures
  cli.py          command line
tests/            33 tests, 95 % coverage, run on Python 3.11 to 3.13 in CI
```

## References

* M. Perantoni and D. J. N. Limebeer, "Optimal control for a Formula One car with variable
  parameters", *Vehicle System Dynamics* 52(5), 2014.
* F. Christ, A. Wischnewski, A. Heilmeier and B. Lohmann, "Time-optimal trajectory planning
  for a race car considering variable tyre-road friction coefficients", *Vehicle System
  Dynamics* 59(4), 2021.
* H. B. Pacejka, *Tire and Vehicle Dynamics*, 3rd ed., Butterworth-Heinemann, 2012.
* J. A. E. Andersson, J. Gillis, G. Horn, J. B. Rawlings and M. Diehl, "CasADi: a software
  framework for nonlinear optimization and optimal control", *Mathematical Programming
  Computation* 11, 2019.
* A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter line-search
  algorithm for large-scale nonlinear programming", *Mathematical Programming* 106, 2006.
* L. T. Biegler, *Nonlinear Programming: Concepts, Algorithms, and Applications to Chemical
  Processes*, SIAM, 2010 (collocation).

## Data and licence

Code: MIT. Circuit geometry is downloaded at run time from the TUMFTM racetrack-database
(LGPL-3.0) and is not redistributed here. Telemetry is downloaded from the public
TracingInsights mirror of F1 live-timing data. This project is unofficial and not associated
with Formula 1 or any team; F1 and related marks are trademarks of Formula One Licensing B.V.
