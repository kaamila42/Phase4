# SCE 672 Phase 4 - EKF localisation of a RoboMaster EP passing a fixed AprilTag

Kalman filter for robot localisation: the robot drives in a straight line past a tag placed beside
the path.  Wheel odometry and the motion model predict the pose; the camera bearing to the tag
corrects it.  The robot stops when its ToF sensor reads below 0.20 m.  Eight runs (r1-r8) were
recorded; all numbers and figures below are regenerated from the raw logs with

```bash
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true
```

---

## 1. Experimental setup

| Item | Value | Source |
|---|---|---|
| Arena frame | origin = centre of the robot's **front guard** at the start; x along the tape towards the end box; y to the left of the tape line | operator survey |
| Tag (tag36h11, id 3, 0.15 m) | centre at (2.0, 0.5) m | taped from the front guard at the start |
| End box face (ToF target) | x = 3.5 m | taped from the front guard at the start |
| Start pose | (0.0, 0.0) m, heading 0 | front-guard centre on the tape, side panel parallel to it |
| Motion | straight line, open loop, 0.14 m/s, ramp 0.20 m/s^2, commanded turn rate 0 | `config/phase4_params.yaml` |
| Stop | ToF below 0.20 m on 2 consecutive valid readings; one reading below 0.12 m = hard stop | ToF sensor 0.20 m behind the front guard (measured) |
| Camera | Phase 3 calibration (640x360, fx = 315.091 px, cx = 317.518 px) | `config/camera_calibration.yaml` |
| Final position (truth) | y: tape, front-guard centre to the tape line.  x: tape, front guard to the box face (0.30-0.31 m), x = 3.5 - gap | operator |

The robot does **not** steer towards the tag.  The tag only changes the *estimate*; the motion is
the same with or without the filter.  This is also why the optional investigation can replay one
recorded run instead of driving a new one.

## 2. Software

One ROS 2 package, `rm_phase4_ekf`, one command per run (driver included):

```bash
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1        # moving run r1 ... r10
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true   # table + figures
ros2 launch rm_phase4_ekf phase4.launch.py mode:=2 run:=r1 gain:=theta   # optional investigation
```

| Module | Role |
|---|---|
| `ekf.py` | pure-numpy EKF: motion model, Jacobians, bearing model, predict / update |
| `runner.py` | event-driven wrapper shared by the live node and every replay |
| `live_trial.py` | ROS 2 node: drive, log, ToF stop, safety checks, live camera window |
| `vision.py` | AprilTag detection, undistorted pixel -> bearing |
| `odometry.py` | mecanum wheel rates -> forward speed and yaw rate |
| `analysis.py`, `plots.py` | results table, consistency check, all figures |
| `tools/worked_example.py` | the one-step example of section 5 and its figure |
| `investigation.py` | optional investigation (no covariance propagation) |

Each run writes `events.csv` (raw odometry, bearings, ToF, commands, stop) and `trajectory.csv`
(one row per filter step).  The report replays `events.csv` through the **same** `FilterRunner`
code the robot ran, so results can be recomputed after correcting a survey value.  "Odometry
alone" is the same filter with the camera correction switched off.

## 3. The filter

State `mu = [x, y, theta, v, omega]` (m, m, rad, m/s, rad/s).  Bearing sign convention (Lecture
13C step 4): negative bearing = tag to the right of the nose.

### 3.1 Prediction: motion model + odometry

Forward-Euler unicycle step over `dt` (time between wheel messages, about 0.1 s), using the speeds
held in the state, then re-seeding the speeds from the newest odometry reading `u = (v_odo,
omega_odo - b)`:

```
x_bar     = x + v cos(theta) dt
y_bar     = y + v sin(theta) dt
theta_bar = theta + omega dt
v_bar, omega_bar = u
```

Covariance propagation (13B.3):

```
P_bar = F P F^T + G Qu G^T + Q dt

F = [[1, 0, -v sin(theta) dt, cos(theta) dt, 0 ],
     [0, 1,  v cos(theta) dt, sin(theta) dt, 0 ],
     [0, 0,  1,               0,             dt],
     [0, 0,  0,               0,             0 ],
     [0, 0,  0,               0,             0 ]]
G maps u into the v and omega rows.
```

**Wheel yaw-rate offset b = -0.022 rad/s.**  The wheels report a turn rate even when the robot
cannot be turning: -0.024 and -0.019 rad/s in two stationary recordings, and -0.022 on average
just before the start of r1-r8 (per-run values -0.045 ... +0.003).  Uncorrected, it alone adds
about -0.5 rad of heading over a 25 s run.  It is subtracted from the raw yaw rate inside the
prediction, for the EKF and the odometry-alone baseline alike; `events.csv` keeps the raw values.

### 3.2 Correction: camera bearing to the tag

```
dx = x_tag - x,   dy = y_tag - y,   q = dx^2 + dy^2
h  = atan2(dy, dx) - theta                       predicted bearing
H  = [ dy/q, -dx/q, -1, 0, 0 ]
e  = wrap(z - h)                                 innovation
S  = H P_bar H^T + R
K  = P_bar H^T S^-1                              (13A.4)
mu = mu_bar + K e,   theta wrapped
P  = P_bar - K H P_bar                           (13A.5)
```

A reading is rejected if its normalised innovation squared `NIS = e^2 / S` exceeds 3.84 (95 %
point of chi-square, one degree of freedom).  No reading was rejected in r1-r8.

### 3.3 Noise settings and how they were chosen

| Quantity | Value | Reason |
|---|---|---|
| R (bearing) | 0.02^2 rad^2 (sigma 0.02 rad, about 6 px) | Stationary recordings gave a pixel-level spread of 5e-5 rad, which leaves out what matters while driving: motion blur, the 0.1-0.2 s image delay, tag-corner error and the unmeasured camera offset.  0.02 rad is a conservative budget for those. |
| Qu (odometry speeds) | diag(0.0025, 0.01): sigma 0.05 m/s, 0.1 rad/s | Phase 3 wheel variances.  Measured at rest: 0.009-0.010 m/s and 0.043-0.052 rad/s per sample (two stationary recordings); the extra margin covers wheel slip on carpet. |
| Q (per second) | diag(1e-4, 1e-4, 1e-4, 2.5e-3, 1e-2) | Phase 3 process densities, for effects the model omits. |
| P0 | sigma 0.03 m (x, y), 3 deg (heading), 0.05 (v, omega) | How well the robot can be placed by hand. |

These were fixed before the runs and are not tuned to the measured end positions.  The innovation
statistics show the bearing noise to be **conservative** (mean NIS 0.08 against an expected 1; section 6.3).

## 4. Procedure

Eight runs from the same start pose, each started with one launch command: sensor check, tag
check, 3 s countdown, drive, ToF stop, about 1 s settle, files written.  After each run the
lateral position of the front-guard centre was taped.

All eight runs ended on the ToF stop (stop readings 0.156-0.182 m, final readings 0.125-0.157 m).
Three earlier attempts were discarded: one stopped on a false "odometry stale" fault (the 0.3 s
timeout was shorter than the wheel stream's real pauses; raised to 1 s), one predates the
yaw-offset correction, and one was repeated by the operator.

## 5. How prediction and correction work on real data (run r3)

![r3](results/figures/r3_prediction_correction.png)

One prediction step (t = 3.469 s, dt = 0.120 s, v = 0.134 m/s, omega = 0.035 rad/s from the
state): x 0.388 -> 0.404, y -0.009 -> -0.010, theta -0.030 -> -0.026 rad; one-sigma of (x, y,
theta) grows from (0.046, 0.030, 0.023) to (0.047, 0.030, 0.026).

One correction (reading 9 of 17, t = 3.544 s): dx = 1.586, dy = 0.510, h = 0.333 rad, camera
z = 0.340 rad, e = +0.007 rad, H = [0.184, -0.571, -1, 0, 0], S = 0.0009, NIS = 0.058,
K = [0.043, -0.060, -0.519, 0, 0].  The heading moves by -0.004 rad and sigma_theta falls from
0.028 to 0.023 rad.  The heading entry of K is by far the largest and the x entry the smallest:
one bearing mostly says which way the robot points, hardly how far along the path it is.

The odometry heading drifts to the left while the tag is in view; each bearing pulls the EKF
heading back, so when the tag leaves the view (x = 1.36 m) the EKF heading is
-0.3 deg against +3.5 deg for odometry.  After that both follow the same wheel data, so the
difference carries to the end: EKF y = -0.268 m, odometry -0.061 m, measured -0.280 m.

## 6. Results

### 6.1 Table

| Run | Meas. x | Meas. y | EKF x | EKF y | Odo x | Odo y | EKF err x | EKF err y | Odo err x | Odo err y | EKF pos err | Odo pos err | EKF sigma x | EKF sigma y | ToF final | Readings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 3.190 | -0.150 | 3.393 | -0.130 | 3.402 | -0.241 | 0.203 | 0.020 | 0.212 | -0.091 | 0.204 | 0.231 | 0.102 | 0.179 | 0.138 | 78 |
| r2 | 3.200 | -0.200 | 3.395 | -0.137 | 3.407 | -0.136 | 0.195 | 0.063 | 0.207 | 0.064 | 0.204 | 0.217 | 0.104 | 0.182 | 0.139 | 13 |
| r3 | 3.190 | -0.280 | 3.390 | -0.268 | 3.398 | -0.061 | 0.200 | 0.012 | 0.208 | 0.219 | 0.200 | 0.302 | 0.109 | 0.187 | 0.156 | 17 |
| r4 | 3.200 | -0.240 | 3.407 | -0.191 | 3.403 | -0.258 | 0.207 | 0.049 | 0.203 | -0.018 | 0.212 | 0.204 | 0.105 | 0.180 | 0.145 | 39 |
| r5 | 3.200 | -0.220 | 3.446 | -0.109 | 3.447 | -0.065 | 0.246 | 0.111 | 0.247 | 0.155 | 0.271 | 0.292 | 0.104 | 0.187 | 0.126 | 32 |
| r6 | 3.200 | -0.205 | 3.383 | -0.174 | 3.388 | -0.347 | 0.183 | 0.031 | 0.188 | -0.142 | 0.185 | 0.235 | 0.108 | 0.183 | 0.136 | 11 |
| r7 | 3.200 | -0.220 | 3.389 | -0.165 | 3.392 | -0.055 | 0.189 | 0.055 | 0.192 | 0.165 | 0.196 | 0.254 | 0.108 | 0.220 | 0.141 | 28 |
| r8 | 3.200 | -0.180 | 3.381 | -0.141 | 3.385 | -0.139 | 0.181 | 0.039 | 0.185 | 0.041 | 0.185 | 0.189 | 0.104 | 0.180 | 0.134 | 63 |
| **mean abs** | | | | | | | **0.200** | **0.048** | **0.205** | **0.112** | **0.207** | **0.240** | | | | |

Metres.  Errors are estimate minus measurement.  Measured y: tape.  Measured x: 3.5 m minus the
guard-to-box gap measured with the tape.  Full table with
|error|/sigma: `results/report/results_table.csv`.

| Mean absolute error | EKF | Odometry alone |
|---|---|---|
| y | 0.048 m | 0.112 m |
| x | 0.200 m | 0.205 m |
| position | 0.207 m | 0.240 m |

### 6.2 Figures

| Figure | File |
|---|---|
| Final positions of all runs (scatter) | ![scatter](results/report/final_positions_scatter.png) |
| All trajectories | ![trajectories](results/report/trajectories.png) |
| Error per run | ![errors](results/report/error_comparison.png) |
| Error vs one-sigma | ![consistency](results/report/consistency.png) |
| Uncertainty and NIS (r1) | ![sawtooth](results/report/uncertainty_sawtooth_r1.png) |

Per run, `results/rN/plots/` holds the six figures that match the Phase 3 set:
`estimator_validation.png` (3x3: estimates with one-sigma bands, z vs h, innovation with
+-2 sqrt(S), NIS, gains, sigma, ToF), `path.png`, `position.png`, `heading.png`, `velocity.png`
(commanded vs measured; raw vs corrected yaw rate) and `corrections.png` (EKF minus odometry).

### 6.3 Each coordinate error against its one-sigma

| | within 1 sigma | within 2 sigma | RMS of abs(error)/sigma |
|---|---|---|---|
| y | 8/8 | 8/8 | 0.297 |
| x | 0/8 | 7/8 | 1.911 |

Mean NIS over the accepted readings is 0.082 against an expected 1 for one bearing.  In y the
reported uncertainty is **larger** than the errors (conservative).  In x it is **too small**:
the errors (0.181-0.246 m) are about twice sigma_x (0.102-0.109 m).  The reason is a distance
scale error in the odometry (section 7), which is a bias, not the zero-mean noise that Q and
the odometry variance describe, so the filter does not account for it.  With 8 runs only a
gross mismatch can be detected, and this one is clear.

## 7. Discussion

**Role of the bearing measurement (y and heading).**  The robot drifted right in every run
(measured y -0.15 to -0.28 m), mostly from wheel slip on carpet, which the encoders cannot
see.  Odometry alone ended between -0.347 and -0.055 m, wrong by up to 0.219 m.  While the tag
is in view (the first ~1.4 m) each bearing measures the heading error, and the EKF carries the
corrected heading to the end: mean |y error| 0.048 m against 0.112 m.  The EKF ends 0.012-0.111 m
left of the measurement in every run; a consistent sign points to a small systematic error
(tag survey, the unmeasured camera position or the lever arm below) rather than noise.

**Why the EKF does not fix x.**  A single tag beside the path constrains heading and y well and
x weakly: H's x entry (dy/q, about 0.18 in the example) is small, so K[x] is small (0.043), and
after the tag leaves the view nothing corrects x at all.  The EKF x therefore follows odometry
(mean |x error| 0.200 m vs 0.205 m).

**Odometry distance scale.**  Odometry distance divided by the taped distance is 1.058-1.077
(mean 1.064) in all 8 runs: the wheels report about 6 % more distance than was driven, probably
from mecanum-roller slip on carpet.  Like the yaw-rate offset it is repeatable, so it could be
calibrated out with a separate straight-line calibration run (a scale factor on v); it was not
applied here because it would have to be estimated from these same test runs.

**ToF sensor.**  The ToF only triggers the stop; the filter does not use it.  It read 3.665-3.713 m
at the start (true 3.70 m from the sensor) but 0.125-0.157 m at the stop, when the sensor was
really 0.50-0.51 m from the box.  Over each run it falls in a straight line against odometry
(residual below 0.025 m) and covers 1.106-1.115 times the taped distance, so its error grows
steadily with distance rather than jumping near the box.  The stop threshold (0.20 m, i.e. the
guard touching the box if the reading were right) therefore fired with the guard about 0.33 m
from the box, and the robot coasted to 0.30-0.31 m.  This is why x was taken from the tape.

**Role of the gain.**  K splits each innovation in proportion to the uncertainty of each state.
Heading takes most of it (K[theta] about -0.3 to -0.8 per rad), y less, x least.  The gain
spikes after gaps between camera readings, because the longer prediction has grown P.

**Role of the covariance.**  P grows in every prediction and drops at every reading (sawtooth
while the tag is visible); after the tag leaves the view it grows unchecked (sigma y 0.027-0.035 m
at the last reading, 0.179-0.220 m at the stop).  Without propagation (section 8) P only
shrinks, the gain collapses and the filter becomes over-confident.

**Other error sources.**
- Camera rate: only 1.5-7 frames/s reached the filter (the driver publishes 30), so runs got
  11-78 readings.  The EKF still worked with 11 (r6); r5 has the largest y error (0.111 m).
- Reference point: the front guard is used as the filter's reference point (all survey values
  and measurements are taken there, and the camera is at the front).  The motion model treats
  that point as the turning centre; the real centre is about 0.15 m behind, so the guard swings
  sideways by about 0.15 x (heading change), up to 2-4 cm here.  It affects EKF and odometry
  alike.
- Wheel yaw offset: varies from run to run (-0.045 to +0.003 rad/s just before the start)
  around the -0.022 used.
- Tag survey and camera position: an error here biases every bearing.  The first reading of
  each run differed from the prediction by -0.034 to +0.020 rad, with both signs, so there is no
  large survey error.

## 8. Optional investigation: covariance propagation omitted (run r1, 78 readings)

The same recorded data was replayed twice: the full EKF, and a version in which the covariance
propagation step is skipped (P frozen between readings) while the measurement correction is
kept.  The NIS gate is disabled for both so that propagation is the only difference.

![gain](results/r1/optional_investigation/gain_theta_comparison.png)

| | Full EKF | No propagation |
|---|---|---|
| K[theta], first reading | -0.818 | -0.818 |
| K[theta], last reading | -0.255 | -0.005 |
| mean abs K[theta] | 0.334 | 0.079 |
| sigma_theta, first -> last reading | 0.052 -> 0.039 rad | 0.052 -> 0.011 rad |
| final sigma x, y | 0.102, 0.179 m | 0.019, 0.022 m |
| final position | (3.393, -0.130) | (3.416, -0.115) |
| position error vs tape | 0.204 m | 0.228 m |

Both start from the same P0, so the first gain is identical.  In the full EKF, prediction
(13B.3) adds uncertainty while the robot drives, so every new bearing still carries weight
(13A.4) and the gain stays around -0.25 to -0.35, with spikes after gaps.  Without propagation
nothing adds uncertainty back; each correction (13A.5) only removes it, so sigma_theta falls
monotonically and the gain collapses towards zero: after about 20 readings the camera is
effectively ignored.  The version without propagation ends with a larger error (0.228 vs
0.204 m) yet reports +-0.02 m: it is over-confident.

## 9. Limitations

1. Camera lens position relative to the front guard not measured (`camera.offset_xy_m` = 0).
2. Odometry distance scale (about +6 %) not modelled: the x estimate and sigma_x are not
   consistent (section 6.3).
3. 8 runs: enough to show the size of the errors, too few to estimate Q and R from data.

After editing `config/phase4_params.yaml`, `mode:=1 report:=true` recomputes the table and all
figures from the recorded data.

## 10. Reproducing

```bash
cd ~/ros2_ws && colcon build --packages-select rm_phase4_ekf --symlink-install && source install/setup.bash
python3 -m pytest -q src/phase4/tests                                     # unit tests, no robot needed
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true           # table + all figures
ros2 launch rm_phase4_ekf phase4.launch.py mode:=2 run:=r1 gain:=theta    # optional investigation
python3 src/phase4/tools/worked_example.py r3 9                           # section 5 example
```

`README.md` covers installation, the run procedure and the safety design.
