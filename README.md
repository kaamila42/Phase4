# SCE 672 Phase 4 - EKF localisation of a RoboMaster EP past a fixed AprilTag

An Extended Kalman Filter estimates the position and heading of a RoboMaster EP Core while it drives in a
straight line past an AprilTag placed beside the path.

* **Prediction**: unicycle motion model driven by wheel odometry; covariance propagation as Lecture 13B.3.
* **Correction**: camera bearing to the tag, whose position is surveyed; gain and covariance update as 13A.4 / 13A.5.
* **Stop**: the robot stops when its ToF sensor reads below 0.20 m (the filter does not use the ToF).

Results over 8 runs (r1-r8), against tape measurements of the final position:

| mean absolute error | EKF | odometry alone |
|---|---|---|
| y (sideways) | 0.048 m | 0.112 m |
| x (along the path) | 0.200 m | 0.205 m |
| position | 0.207 m | 0.240 m |

The full write-up (equations, Q and R, results table, figures, discussion, optional investigation) is in
[REPORT.md](REPORT.md). Video: `[link]`

## 1. Requirements and build

Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, OpenCV 4.6 with `cv2.aruco`, NumPy, PyYAML, matplotlib, cv_bridge and
the RoboMaster EP ROS 2 driver used in Phase 3.

```bash
cd ~/ros2_ws/src && git clone <this repository> phase4
cd ~/ros2_ws && colcon build --packages-select rm_phase4_ekf --symlink-install
source install/setup.bash
```

## 2. Running

One launch command per run. It starts the driver, checks the sensors and the tag view, counts down 3 s, drives,
stops on the ToF, writes the files and exits. Nothing has to be pressed.

```bash
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1                       # one run (r1 ... r10)
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1 truth:='3.19 -0.15'   # store the taped end position
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true                  # table and all figures
ros2 launch rm_phase4_ekf phase4.launch.py mode:=2 run:=r1 gain:=theta           # optional investigation
ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 static:=15                    # robot still: bearing noise
```

| argument | meaning |
|---|---|
| `mode` | `1` = required work, `2` = optional investigation |
| `run` | run label `r1` ... `r10`; results go to `results/rN/` (a repeated label moves the old attempt to `results/superseded/`) |
| `truth` | taped final position of the front guard, `'X Y'` in metres |
| `report` | `true`: rebuild the results table and every figure from the recorded logs |
| `gain` | mode 2: gain component to plot (`x`, `y`, `theta`, `v`, `omega`) |
| `static` | record N seconds with the robot still (saved in `results/static/`, never a trial) |
| `view` | `false`: no camera window |
| `start_driver` | `false`: the driver is already running elsewhere |

The same functions are available without the launch file as `python3 -m rm_phase4_ekf 1 r1`,
`python3 -m rm_phase4_ekf 1 --report`, `python3 -m rm_phase4_ekf 2 r1 --gain-component theta` and
`python3 -m rm_phase4_ekf 1 r3 --set-truth X Y`.

## 3. Setup (`config/phase4_params.yaml`)

All lengths in metres, in the arena frame: origin at the centre of the robot's **front guard** at the start,
x along the tape towards the end box, y to the left of the tape. All survey values and all final measurements
are taken at the front guard.

| item | value used | how it was obtained |
|---|---|---|
| `experiment.start_xy_m`, `start_heading_deg` | (0, 0), 0 deg | guard centre placed on the tape, side parallel to it |
| `experiment.tag_xy_m` | (2.0, 0.5) | tape, to the tag centre |
| `experiment.barrier_x_m` | 3.5 | tape, to the end-box face |
| `experiment.tof_offset_x_m` | -0.20 | ToF sensor 0.20 m behind the front guard |
| `camera.offset_xy_m` | (0, 0) | camera taken at the reference point (not measured) |
| `filter.bearing_sigma_rad` (R) | 0.02 | see REPORT.md section 3.3 |
| `filter.process_density`, `filter.odometry_variance` (Q) | Phase 3 values | see REPORT.md section 3.3 |
| `filter.odometry_yaw_bias_radps` | -0.022 | wheel yaw rate measured with the robot still |
| `experiment.setup_verified` | true | the node refuses to move while this is false |

Keep the arm in the Phase 3 pose: the camera and ToF geometry depend on it.

## 4. Safety

The node moves only with `setup_verified: true`. It stops on stale odometry or ToF (1 s), on the odometry travel
limit (`max_travel_m`), on the time limit (`max_duration_s`), on q or Esc in the camera window, and when the wheels
disagree with the command. One ToF reading below 0.12 m is an emergency stop. It always commands zero velocity on
exit or Ctrl-C; the driver's own chassis timeout is a second layer.

## 5. Live camera window

Every live run opens a window with the camera feed (`view:=false` turns it off). Only the newest frame is shown,
drawing happens on the main thread and tag detection on its own thread, so neither can delay the ToF stop.
Overlay: green = tag as detected (measured bearing z), yellow = where the filter expects it (predicted bearing h);
the gap is the innovation. The top line shows the state and the ToF range, the bottom line the camera and
detection rates. q or Esc aborts the run.

## 6. Output files

Per run, `results/rN/`:

* `events.csv`: raw record of odometry, bearings, ToF, commands and the stop.
* `trajectory.csv`: one row per filter step as computed live (EKF and odometry-only estimates, sigma, ToF; on
  camera rows z, h, innovation, NIS and the gain).
* `summary.json`, `metadata.json`, `ground_truth.json` (taped final position).
* `plots/`: six figures per run, the same set as Phase 3 (estimator validation, path, position, heading,
  velocity, corrections).

`results/report/` holds `results_table.csv` / `.md`, `summary.json`, `final_positions_scatter.png`,
`trajectories.png`, `error_comparison.png`, `consistency.png` and `uncertainty_sawtooth_r1.png`.
`results/r1/optional_investigation/` holds the mode 2 output, and `results/figures/` the worked example of
REPORT.md section 5 (`python3 tools/worked_example.py r3 9`). `results/static/` holds the still recordings.

The report replays `events.csv` through the same `FilterRunner` the live node used, so every number can be
recomputed after changing a setting. "Odometry alone" is the same filter with the camera correction switched off.

## 7. Files

```
config/phase4_params.yaml       all settings (survey, filter noise, motion, safety)
config/camera_calibration.yaml  Phase 3 camera calibration
rm_phase4_ekf/ekf.py            pure-NumPy EKF: models, Jacobians, predict, update (no ROS)
rm_phase4_ekf/runner.py         event-driven filter wrapper shared by live runs and replays
rm_phase4_ekf/live_trial.py     ROS 2 node: drive, log, ToF stop, safety checks
rm_phase4_ekf/live_view.py      live camera window and overlay
rm_phase4_ekf/vision.py         AprilTag detection and pixel -> bearing (undistorted)
rm_phase4_ekf/odometry.py       mecanum wheel speeds -> forward speed and yaw rate
rm_phase4_ekf/stop_logic.py     ToF stop debounce
rm_phase4_ekf/trial_log.py      events.csv writer and reader, run folders
rm_phase4_ekf/analysis.py       results table, mean errors, consistency check
rm_phase4_ekf/plots.py          all figures
rm_phase4_ekf/investigation.py  optional investigation (mode 2)
rm_phase4_ekf/simulate.py       synthetic data for the unit tests and dry runs (never in the report)
rm_phase4_ekf/phase4.py         command-line entry point (modes 1 and 2)
tools/worked_example.py         one prediction and one correction step of a run, with every number
launch/phase4.launch.py         one command per run (driver included)
launch/phase4_driver.launch.py  driver only
tests/                          pytest suite, runs without ROS or a robot
results/                        runs r1-r8, still recordings, report outputs
REPORT.md                       write-up
```

## 8. Tests

```bash
python3 -m pytest -q tests
```

The tests cover the EKF against the Lecture 13C worked numbers and a numerical Jacobian check, the wheel
kinematics, the ToF stop rule, the tag detector and bearing sign, the replay and logging, the run labels, the
yaw-rate offset, and the live node's state machine against stubbed ROS modules.

## 9. Known limitations

* A single tag beside the path corrects heading and y well but x only weakly, so the EKF x follows odometry.
* The wheel odometry over-reports distance by about 6 % (1.058-1.077 times the taped distance); this bias is not
  in the noise model, so the x error is about twice sigma_x.
* The ToF range shrinks faster than the distance driven, so the stop fires early (guard 0.30-0.31 m from the box).
* The camera position relative to the front guard was not measured.
