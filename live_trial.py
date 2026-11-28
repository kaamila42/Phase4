"""Live run on the RoboMaster EP (ROS 2): drive straight, run the EKF, stop on the ToF.

This is the ONLY module that needs ROS 2, cv_bridge and a running driver.  It is imported lazily
by the launcher, so replay, analysis and the simulator work on any machine.

What one run does (state machine)
---------------------------------
    WAITING    sensors are checked, the live camera window opens, the tag's measured bearing
               is compared with the bearing predicted from the surveyed setup, then a short
               countdown (motion.start_countdown_s) - no key press is needed
    DRIVING    open-loop straight line: forward speed ramps up, turn rate is commanded to zero.
               The robot does NOT steer towards the tag (that would be control, not estimation).
               Odometry -> EKF prediction, tag bearing -> EKF correction, ToF -> stop decision.
    OBSERVING  (--static, or motion not enabled) the robot stands still and the bearings are
               recorded: the data behind the choice of R
    STOPPING   zero velocity is commanded (ToF below the stop distance, or a safety stop)
    SETTLING   zero velocity held until the wheels confirm the robot is at rest
    DONE       the run is over: window closed, files written, the process exits

The run ends by itself.  The ToF stop (or a safety stop) is followed by a short settle, so the
estimate includes the last few centimetres the robot coasts after the stop command, then DONE.
Nothing is asked at the terminal (the launch file cannot forward keyboard input anyway); the
tape-measured final position is stored afterwards with --set-truth (launch argument truth:=).

Files written to the run folder
-------------------------------
    events.csv         raw record: every odometry, bearing, ToF, command and stop event
    trajectory.csv     one row per filter step: EKF estimate and one-sigma, odometry-only
                       estimate, latest ToF, and on bearing rows z, h, innovation, NIS and gain
    summary.json       final estimates, stop reason, counts (metadata.json: parameters used)
    ground_truth.json  the tape-measured final position (stored later with --set-truth)

Threads, and why
----------------
    control thread     its own node and single-threaded executor: odometry, ToF and the 20 Hz
                       control loop.  Nothing camera-related ever runs on it.
    camera thread      a second node with its own executor: the image callback, which only
                       stores the newest frame.  Two independent executors mean a burst of large
                       images can never hold up the odometry, the ToF or the stop logic.
    detection thread   runs the tag detector on the NEWEST frame, at most once every
                       camera.min_interval_s (Phase 3 throttle), then corrects the filter.
                       It never queues frames, so a slow detection cannot build up latency.
    main thread        the live camera window (GUI calls must stay on one thread).
One re-entrant lock (``_lock``) protects the filter, the log and the state machine.

Time base: odometry and ToF are stamped with the node clock when they ARRIVE (driver header
stamps are receipt times anyway, Phase 3 finding).  A bearing is stamped when it is APPLIED to
the filter, i.e. after detection, so the logged event order is exactly the order the filter saw
and an offline replay of events.csv reproduces the live result.  The image delay (transport plus
detection, shown in the window) is absorbed in the R budget: at 0.14 m/s 0.1 s is 1.4 cm.

Safety (values in the YAML): motion is refused unless ``experiment.setup_verified`` is true and
``--enable-motion`` is given, and when the travel limit is shorter than the drive the ToF predicts.
The robot stops on a stale odometry or ToF stream, the travel or time limit, an odometry
sign/stall check, a ToF reading below the hard-stop distance, or q/Esc in the camera window.
The wheel and ToF streams pause together now and then (0.3-0.6 s measured), so during a ToF
pause the range is PREDICTED from the last reading and the commanded speed, and the robot stops
as soon as the prediction drops below the stop distance.
Ctrl-C and every exit path command zero velocity.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, Range

from .ekf import bearing_model
from .live_view import LiveView
from .odometry import is_stationary, wheel_velocity
from .params import Params
from .runner import FilterRunner, write_trajectory_csv
from .stop_logic import HARD_STOP, STOP, TofStopMonitor
from .trial_log import EventLog, named_trial_dir, new_trial_dir, read_events, write_json
from .vision import TagBearingDetector, load_calibration

RECORDING = ("DRIVING", "OBSERVING", "STOPPING", "SETTLING")   # states in which events are logged
ABORT_KEYS = (ord("q"), 27)                                    # 'q' or Esc in the camera window


def _rate(times) -> float:
    """Events per second over the timestamps kept in a short deque."""
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


def _rounded(obj, nd: int = 3):
    """Copy of a JSON-like object with floats rounded - for printing only (files keep full
    precision)."""
    if isinstance(obj, float):
        return round(obj, nd) if math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v, nd) for v in obj]
    return obj


class LiveTrial(Node):
    """One run: sensors in, filter updated, velocity command out, everything logged."""

    def __init__(self, params: Params, enable_motion: bool, static_seconds: Optional[float],
                 run_label: Optional[str] = None):
        super().__init__("phase4_ekf")
        self.p = params
        self.run_label = run_label                   # "r1" ... "r10": folder results/<label>
        # --static always means "observe only": the robot never moves during an R recording.
        self.enable_motion = bool(enable_motion) and not static_seconds
        # No motion -> an observation-only recording (tag/sensor check, or the R measurement).
        self.observe_seconds = (static_seconds or 10.0) if not self.enable_motion else None
        self.state = "WAITING"
        self.fault_reason: Optional[str] = None
        self.stop_reason: Optional[str] = None
        self.stop_tof: Optional[float] = None

        calib = load_calibration(params.calibration_path)
        self.fx, self.cx, self.cy = calib.fx, float(calib.K[0, 2]), float(calib.K[1, 2])
        self.yaw_offset = math.radians(params.camera.yaw_offset_deg)
        self.detector = TagBearingDetector(calib, params.experiment.tag_family,
                                           params.experiment.tag_id, self.yaw_offset)
        self.monitor = TofStopMonitor(params.stop.stop_distance_m, params.stop.hard_stop_distance_m,
                                      params.stop.consecutive_readings)
        self.bridge = CvBridge()

        # filter and its "odometry alone" twin (same prediction, no camera correction)
        self.runner = FilterRunner(params)
        self.runner_odo = FilterRunner(params, use_camera=False)

        # latest sensor values (node-clock times)
        self.v = self.w = 0.0
        self.last_odom_t = self.last_tof_t = self.last_image_t = -1e9
        self.last_tof: Optional[float] = None
        self.last_tof_valid = False
        self.pre_bearings: list = []                 # bearings seen while WAITING (setup check)
        self.bearings: list = []                     # bearings recorded during the run
        self.detections = self.frames = 0
        self.travel = 0.0
        self.t_begin = self.t_stop = 0.0
        self.last_cmd_v = None
        self.stationary_since: Optional[float] = None
        self.log: Optional[EventLog] = None
        self.trial_dir: Optional[Path] = None

        # Newest camera frame: written by the camera callback, read by the detection thread and
        # by the window.  One slot, no queue (see the module docstring).
        self._frame_cond = threading.Condition()
        self._frame = None
        self._frame_seq = 0
        self._frame_t = -1e9
        self._frame_delay_ms: Optional[float] = None
        self._detect_async = False                   # True once the detection thread runs
        self._worker: Optional[threading.Thread] = None
        self._worker_stop = threading.Event()
        self.last_obs = None                         # latest detection, for the window
        self.last_obs_t = -1e9

        # diagnostics (window, tag check and static recording)
        self.images_received = 0                     # every image message
        self.detect_ms: list = []                    # detection time per processed frame
        self._rx_times: deque = deque(maxlen=60)
        self._proc_times: deque = deque(maxlen=30)
        self._begin_counts = (0, 0, time.time())
        self.odom_hist: deque = deque()              # (t, v, w) of the last 1.5 s, for "at rest"
        self.static_odom: list = []                  # (v, w) logged during an observation run
        self.static_tof: list = []
        self.rest_yaw_rate: Optional[float] = None   # mean wheel yaw rate just before the start

        # operator interaction
        self.view: Optional[LiveView] = None
        self.abort_requested = False
        self._halted = False                         # once set, only zero velocity is sent

        # Control (odometry, ToF, 20 Hz loop) lives on this node; the camera subscription on a
        # separate node that gets its own executor and thread (see the module docstring).
        # _lock serialises access to the shared state between the threads.
        self._lock = threading.RLock()
        t = params.topics
        self.cmd_pub = self.create_publisher(Twist, t.cmd_topic, 10) if self.enable_motion else None
        self.create_subscription(JointState, t.wheel_topic, self.on_wheels, qos_profile_sensor_data)
        self.create_subscription(Range, t.tof_topic, self.on_tof, qos_profile_sensor_data)
        self.create_timer(1.0 / params.motion.control_rate_hz, self.tick)
        self.camera_node = Node("phase4_camera")
        # depth 1 + best effort: only the newest image is ever delivered (lowest latency)
        self.camera_node.create_subscription(
            Image, t.image_topic, self.on_image,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def at_rest(self, now: float) -> bool:
        """Robot at rest = MEAN wheel speeds over the last second below the thresholds.

        Single wheel samples are too noisy for this: on the first static recording the yaw rate
        from the wheels had a std of ~0.05 rad/s per sample at rest, so a per-sample test almost
        never passes.  Averaging ~10 samples fixes that.
        """
        recent = [(v, w) for (t, v, w) in self.odom_hist if now - t <= 1.0]
        if len(recent) < 5:
            return False
        v_mean = float(np.mean([r[0] for r in recent]))
        w_mean = float(np.mean([r[1] for r in recent]))
        m = self.p.motion
        return is_stationary(v_mean, w_mean, m.stationary_linear_mps, m.stationary_angular_radps)

    def publish_cmd(self, v: float):
        """Straight-line command: forward speed v, zero lateral speed, zero turn rate."""
        if self.cmd_pub is None:
            return
        msg = Twist()
        msg.linear.x = 0.0 if self._halted else float(v)
        self.cmd_pub.publish(msg)

    def emergency_stop(self):
        """Zero velocity, repeated, regardless of state."""
        for _ in range(5):
            self.publish_cmd(0.0)
            time.sleep(0.02)

    def halt(self):
        """From now on only zero velocity is ever published (every exit path calls this)."""
        self._halted = True
        self.emergency_stop()

    def fault(self, reason: str):
        """Safety stop: command zero immediately, remember why, then settle like a normal stop.

        The run is NOT abandoned: odometry keeps being logged while the robot coasts to rest,
        so the final position of an aborted run is still recorded (it is flagged FAULT in
        summary.json and must not be counted as a valid trial).
        """
        if self.state in ("STOPPING", "SETTLING", "DONE"):
            self.fault_reason = self.fault_reason or reason       # already stopping: just note it
            return
        self.publish_cmd(0.0)
        self.fault_reason = reason
        self.get_logger().error(f"FAULT: {reason}")
        if self.log is not None and self.state in ("DRIVING", "OBSERVING"):
            self.begin_stop(self.now(), f"fault:{reason}")

    def request_abort(self, reason: str = "operator_abort"):
        """q/Esc in the window (or Ctrl-C): stop now; before the start, cancel the run."""
        self.abort_requested = True
        with self._lock:
            if self.state in ("DRIVING", "OBSERVING"):
                self.fault(reason)

    def travel_budget_ok(self) -> bool:
        """The odometry travel limit must exceed the distance the ToF says the robot will drive.

        Expected travel = ToF range at the start - stop distance.  If max_travel_m were smaller,
        the travel fault would fire before the ToF stop on every run (a false fault).
        """
        if not self.last_tof_valid or self.last_tof is None:
            return True                                          # cannot judge: no valid range
        return self.p.motion.max_travel_m >= self.last_tof - self.p.stop.stop_distance_m + 0.10

    # ------------------------------------------------------------------ callbacks
    def on_wheels(self, msg: JointState):
        """Wheel rates -> body speeds -> EKF prediction."""
        try:
            speeds = wheel_velocity(msg.name, msg.velocity)
        except ValueError as exc:
            self.get_logger().warn(f"wheel message rejected: {exc}", throttle_duration_sec=2.0)
            return
        if speeds is None:                                       # arm joint states: not ours
            return
        vx, vy, wz = speeds
        with self._lock:
            t = self.now()
            dt = t - self.last_odom_t
            self.last_odom_t, self.v, self.w = t, vx, wz
            self.odom_hist.append((t, vx, wz))
            while self.odom_hist and t - self.odom_hist[0][0] > 1.5:
                self.odom_hist.popleft()
            if self.state not in RECORDING:
                return
            if self.state == "OBSERVING":
                self.static_odom.append((vx, wz))
            if 0.0 < dt < 1.0:
                self.travel += abs(vx) * dt                      # odometry path length (safety)
            self.log.write(t, "odom", v_odo=vx, w_odo=wz, vy_odo=vy)
            try:
                self.runner.odom(t, vx, wz)
                self.runner_odo.odom(t, vx, wz)
            except Exception as exc:                             # FilterError etc.
                self.fault(f"filter_error:{exc}")

    def on_image(self, msg: Image):
        """Camera callback: convert and store the NEWEST frame.  Nothing slow happens here.

        The window shows this frame at once; the detection thread takes it when it is free.
        Without the detection thread (unit tests) detection runs inline, throttled.
        """
        t_arrive = self.now()
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as exc:
            self.get_logger().warn(f"image conversion error: {exc}", throttle_duration_sec=2.0)
            return
        delay = None                                             # driver stamp -> arrival here
        stamp = getattr(getattr(msg, "header", None), "stamp", None)
        if stamp is not None:
            ts = stamp.sec + stamp.nanosec * 1e-9
            if ts > 0 and 0.0 <= t_arrive - ts < 5.0:
                delay = 1000.0 * (t_arrive - ts)
        with self._frame_cond:
            self._frame, self._frame_t, self._frame_delay_ms = frame, t_arrive, delay
            self._frame_seq += 1
            self.images_received += 1
            self._rx_times.append(t_arrive)
            self._frame_cond.notify_all()
        if not self._detect_async and t_arrive - self.last_image_t >= self.p.camera.min_interval_s:
            self.last_image_t = t_arrive
            self.process_frame(frame, t_arrive)

    def process_frame(self, frame, t_arrive: float):
        """Detect the tag in one frame and, during a run, correct the filter with its bearing.

        Detection runs OUTSIDE the lock (it is the slow part); only the bookkeeping and the filter
        update take the lock.  The bearing is stamped when it is applied (see the module docstring).
        """
        if self.state not in ("WAITING",) + RECORDING:
            return
        tic = time.perf_counter()
        try:
            obs = self.detector.observe(frame)
        except Exception as exc:
            self.get_logger().warn(f"tag detection error: {exc}", throttle_duration_sec=2.0)
            return
        with self._lock:
            self.detect_ms.append(1000.0 * (time.perf_counter() - tic))
            self.frames += 1
            self._proc_times.append(t_arrive)
            if obs is None:
                return
            self.detections += 1
            self.last_obs, self.last_obs_t = obs, t_arrive
            if self.state == "WAITING":
                self.pre_bearings.append(obs.bearing)
                return
            if self.state not in RECORDING:                      # run ended during detection
                return
            t = self.now()
            self.bearings.append(obs.bearing)
            self.log.write(t, "bearing", bearing=obs.bearing, tag_width_px=obs.width_px)
            try:
                self.runner.bearing(t, obs.bearing)              # the camera correction
            except Exception as exc:
                self.fault(f"filter_error:{exc}")

    def on_tof(self, msg: Range):
        """ToF range -> stop decision (the ToF is NOT an EKF input)."""
        with self._lock:
            t = self.now()
            r = float(msg.range)
            self.last_tof_t, self.last_tof = t, r
            # same validity rule as Phase 3: the driver reports max_range for "nothing in range"
            self.last_tof_valid = (math.isfinite(r) and 0.0 < msg.min_range <= r < msg.max_range)
            if self.state not in RECORDING:
                return
            if self.state == "OBSERVING":
                self.static_tof.append(r)
            self.log.write(t, "tof", tof=r)
            if self.state == "DRIVING":
                verdict = self.monitor.update(r, msg.min_range, msg.max_range)
                if verdict in (STOP, HARD_STOP):
                    self.begin_stop(t, "tof_stop" if verdict == STOP else "tof_hard_stop", r)

    # ------------------------------------------------------------------ detection thread
    def start_detection_thread(self):
        self._detect_async = True
        self._worker = threading.Thread(target=self._detection_loop, name="tag_detection",
                                        daemon=True)
        self._worker.start()

    def stop_detection_thread(self):
        self._worker_stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def _detection_loop(self):
        """Always detect on the NEWEST frame and never queue frames, so latency cannot build up."""
        seq_done = 0
        while not self._worker_stop.is_set():
            with self._frame_cond:
                self._frame_cond.wait_for(
                    lambda: self._frame_seq != seq_done or self._worker_stop.is_set(), timeout=0.5)
                if self._worker_stop.is_set():
                    return
                if self._frame_seq == seq_done:
                    continue
                seq_done, frame, t_arrive = self._frame_seq, self._frame, self._frame_t
            self.last_image_t = t_arrive
            self.process_frame(frame, t_arrive)
            # Phase 3 pacing: at most one detection per camera.min_interval_s
            wait = self.p.camera.min_interval_s - (self.now() - t_arrive)
            if wait > 0:
                self._worker_stop.wait(wait)

    # ------------------------------------------------------------------ state machine
    def begin_stop(self, t: float, reason: str, tof: Optional[float] = None):
        self.publish_cmd(0.0)
        self.stop_reason, self.stop_tof, self.t_stop = reason, tof, t
        self.log.write(t, "stop", tof=tof, note=reason)
        self.state = "STOPPING"
        self.get_logger().info(f"stop commanded ({reason}), ToF = {tof}")

    def tick(self):
        """Control loop (control_rate_hz): command, safety checks, stop/settle bookkeeping."""
        with self._lock:
            self._tick()

    def _tick(self):
        t, m = self.now(), self.p.motion
        if self.state == "DRIVING":
            elapsed = t - self.t_begin
            if t - self.last_odom_t > m.odom_timeout_s:
                return self.fault("odometry_stale")
            if t - self.last_tof_t > self.p.stop.tof_timeout_s:
                return self.fault("tof_stale")                   # cannot see the barrier: stop
            if self.travel > m.max_travel_m:
                return self.fault("max_travel")
            if elapsed > m.max_duration_s:
                return self.fault("max_duration")
            v_cmd = min(m.forward_speed_mps, m.ramp_accel_mps2 * elapsed)   # gentle ramp-up
            if elapsed > 1.5 and v_cmd >= 0.5 * m.forward_speed_mps and self.v < 0.5 * v_cmd:
                return self.fault("odometry_sign_or_stall")      # wheels disagree with the command
            # ToF pause (missed readings): predict the range from the last valid reading and the
            # commanded speed, so a pause next to the box cannot carry the robot past the limit.
            tof_age = t - self.last_tof_t
            if self.last_tof_valid and tof_age > 0.15:
                r_pred = self.last_tof - v_cmd * tof_age
                if r_pred < self.p.stop.stop_distance_m:
                    return self.begin_stop(t, "tof_stop_predicted", r_pred)
            self.publish_cmd(v_cmd)
            if self.last_cmd_v is None or abs(v_cmd - self.last_cmd_v) > 1e-6:
                self.log.write(t, "cmd", cmd_v=v_cmd, cmd_w=0.0)
                self.last_cmd_v = v_cmd
        elif self.state == "OBSERVING":
            if t - self.t_begin >= self.observe_seconds:
                self.finish_motion_phase(t)
        elif self.state == "STOPPING":
            self.publish_cmd(0.0)                                # keep commanding zero
            if t - self.t_stop > 0.3:
                self.state, self.stationary_since = "SETTLING", None
        elif self.state == "SETTLING":
            self.publish_cmd(0.0)
            if self.at_rest(t):                                  # 1 s mean, see at_rest()
                self.stationary_since = self.stationary_since or t
                if t - self.stationary_since >= m.settle_s:
                    self.finish_motion_phase(t)
            else:
                self.stationary_since = None
            if t - self.t_stop > m.settle_timeout_s + 0.3:
                self.finish_motion_phase(t)                      # give up waiting, still finish

    def finish_motion_phase(self, t: float):
        with self._lock:
            if self.state == "DONE":
                return
            self.log.write(t, "end")
            self.log.close()
            self.state = "DONE"

    # ------------------------------------------------------------------ main thread
    def latest_frame(self):
        with self._frame_cond:
            return self._frame_seq, self._frame

    def view_info(self) -> dict:
        """Snapshot of everything the window draws, taken under the lock so it is consistent."""
        now = self.now()
        with self._lock:
            readings = self.runner.readings
            info = {"state": self.state, "fault": self.fault_reason,
                    "tof": self.last_tof,
                    "tof_valid": self.last_tof_valid and now - self.last_tof_t < 0.5,
                    "stop_distance": self.p.stop.stop_distance_m,
                    "fx": self.fx, "cx": self.cx, "cy": self.cy, "yaw_offset": self.yaw_offset,
                    "obs": self.last_obs, "obs_age": now - self.last_obs_t,
                    "rx_fps": _rate(self._rx_times), "proc_fps": _rate(self._proc_times),
                    "detect_ms": self.detect_ms[-1] if self.detect_ms else None,
                    "latency_ms": self._frame_delay_ms,
                    "frame_age": (now - self._frame_t) if self._frame is not None else None,
                    "n_readings": len(readings),
                    "n_accepted": sum(1 for r in readings if r.accepted),
                    "last_nis": readings[-1].nis if readings else None}
            if self.runner.ekf is not None:
                mu = self.runner.ekf.mu.copy()
                info.update(mu=mu, sigma=self.runner.ekf.sigma.copy(),
                            odo_mu=self.runner_odo.ekf.mu.copy())
            else:                                                # before the run: start pose
                x0, y0, th0 = self.p.start_pose
                mu = np.array([x0, y0, th0, 0.0, 0.0])
        # where the filter expects the tag (yellow line in the window)
        info["pred_bearing"] = float(bearing_model(mu, self.p.experiment.tag_xy_m,
                                                   self.p.camera.offset_xy_m)[0])
        return info

    def pump(self):
        """One main-thread step: refresh the camera window and read its keys (or just wait)."""
        if self.view is None or not self.view.enabled:
            time.sleep(0.01)
            return
        seq, frame = self.latest_frame()
        key = self.view.show(seq, frame, self.view_info)
        if key in ABORT_KEYS and not self.abort_requested:
            print("abort requested in the camera window: commanding zero velocity")
            self.request_abort()

    def spin_for(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            self.pump()

    def countdown(self, seconds: float) -> bool:
        """Short pause before driving, window live, no key press needed.

        Gives the operator time to step back; q/Esc in the window or Ctrl-C cancels the run
        before the robot moves.  Returns False if cancelled.
        """
        end = time.time() + seconds
        shown = None
        while time.time() < end:
            left = math.ceil(end - time.time())
            if left != shown:
                print(f"  starting in {left} s (q/Esc in the window or Ctrl-C cancels)")
                shown = left
            self.pump()
            if self.abort_requested:
                return False
        return True

    def wait_for_sensors(self, timeout: float = 30.0) -> bool:
        """Wait until odometry (and, when driving, the ToF) are streaming."""
        end = time.time() + timeout
        while time.time() < end:
            self.pump()
            t = self.now()
            odom_ok = t - self.last_odom_t < 0.5
            tof_ok = (not self.enable_motion) or (t - self.last_tof_t < 0.5)
            if odom_ok and tof_ok:
                return True
        return False

    def check_start_view(self, seconds: float = 3.0):
        """Compare the measured bearing with the one predicted from the surveyed setup.

        Lecture 13C ('what to code first', item 2): stand the robot still in front of the tag
        and compare h(mu) with z.  A large disagreement means the tag position, the start pose,
        the camera offset or the calibration is wrong, and nothing downstream can repair it.
        """
        self.pre_bearings.clear()
        n0, f0, t0 = self.images_received, self.frames, time.time()
        self.spin_for(seconds)
        self.print_camera_stats(self.images_received - n0, self.frames - f0, time.time() - t0)
        x0, y0, th0 = self.p.start_pose
        h, _ = bearing_model([x0, y0, th0, 0, 0], self.p.experiment.tag_xy_m,
                             self.p.camera.offset_xy_m)
        if not self.pre_bearings:
            print(f"  tag id {self.p.experiment.tag_id} NOT detected in {seconds:.0f} s "
                  f"({self.frames} frames) - check the tag is in view and lit.")
            return None
        z = float(np.median(self.pre_bearings))
        flag = "OK" if abs(z - h) < 0.05 else "CHECK SETUP (tag position / start pose / camera offset)"
        print(f"  tag seen {len(self.pre_bearings)} times.  measured bearing {z:+.3f} rad, "
              f"predicted from setup {h:+.3f} rad, difference {z - h:+.3f} rad  -> {flag}")
        return z - h

    def print_camera_stats(self, received: int, processed: int, seconds: float):
        """Camera health: messages arriving vs frames actually run through the detector.

        Expected: ~30 msg/s received (driver) and ~10-12 processed (0.08 s throttle).  Few
        received -> transport problem (driver/DDS).  Many received but few processed ->
        detection too slow (see the detection time).
        """
        ms = np.array(self.detect_ms[-max(processed, 1):]) if self.detect_ms else np.array([])
        det = (f"detection {ms.mean():.0f} ms mean, {ms.max():.0f} ms max" if ms.size
               else "no frames processed")
        print(f"  camera: {received / max(seconds, 1e-6):.1f} msg/s received, "
              f"{processed / max(seconds, 1e-6):.1f} frames/s processed, {det}")
        if processed / max(seconds, 1e-6) < 5.0:
            print("  WARNING: fewer than 5 processed frames/s - too few bearing readings for the "
                  "filter.  Send this line for diagnosis before driving.")

    def wait_until_stationary(self, timeout: float = 10.0) -> bool:
        m, since, end = self.p.motion, None, time.time() + timeout
        while time.time() < end:
            self.pump()
            if self.at_rest(self.now()):
                since = since or time.time()
                if time.time() - since >= m.settle_s:
                    return True
            else:
                since = None
        return False

    def begin(self):
        """Open the run folder, start both filters at the KNOWN start pose and start moving."""
        results = self.p.results_dir
        if not self.enable_motion:
            # Observation-only recordings (tag check, R measurement) are NOT trials: keep them
            # out of the trial numbering and out of the results table.
            results = results / "static"
        if self.run_label and self.enable_motion:
            self.trial_dir, moved = named_trial_dir(results, self.run_label)
            if moved is not None:
                print(f"{self.run_label} already existed: the previous attempt was kept in {moved}")
        else:
            self.trial_dir = new_trial_dir(results)
        self.log = EventLog(self.trial_dir / "events.csv")
        write_json(self.trial_dir / "metadata.json",
                   {"synthetic": False, "enable_motion": self.enable_motion,
                    "run_label": self.run_label,
                    "observe_seconds": self.observe_seconds, "params": self.p.snapshot()})
        with self._lock:
            t = self.now()
            self.t_begin = t
            rest = [w for (_, _, w) in self.odom_hist]
            self.rest_yaw_rate = float(np.mean(rest)) if rest else None
            self._begin_counts = (self.images_received, self.frames, time.time())
            self.log.write(t, "begin")
            self.runner.begin(t)
            self.runner_odo.begin(t)
            self.state = "DRIVING" if self.enable_motion else "OBSERVING"
        print(f"run folder: {self.trial_dir}")

    def spin_until_done(self):
        """Keep the window live until the state machine reaches DONE (after the ToF stop)."""
        m = self.p.motion
        run_s = m.max_duration_s if self.enable_motion else self.observe_seconds
        deadline = time.time() + run_s + m.settle_timeout_s + 10.0
        while self.state != "DONE":
            self.pump()
            if time.time() > deadline:                           # executor stalled: never hang
                self.get_logger().error("run did not finish in time; stopping")
                self.halt()
                with self._lock:
                    self.fault_reason = self.fault_reason or "run_timeout"
                    if self.log is not None and not self.log.closed:
                        self.log.write(self.now(), "end", note="run_timeout")
                        self.log.close()
                    self.state = "DONE"

    # ------------------------------------------------------------------ results
    def _camera_rates(self):
        n0, f0, t0 = self._begin_counts
        dur = max(time.time() - t0, 1e-6)
        return (self.images_received - n0) / dur, (self.frames - f0) / dur

    def summarise(self) -> dict:
        with self._lock:
            res, odo = self.runner.result(), self.runner_odo.result()
            rx, proc = self._camera_rates()
            summary = {"status": "FAULT" if self.fault_reason else "OK",
                       "fault_reason": self.fault_reason, "stop_reason": self.stop_reason,
                       "tof_at_stop_m": self.stop_tof, "tof_final_m": self.last_tof,
                       "tof_below_limit": (self.last_tof is not None
                                           and self.last_tof < self.p.stop.stop_distance_m),
                       "odometry_travel_m": self.travel,
                       "yaw_rate_at_rest_before_start_radps": self.rest_yaw_rate,
                       "yaw_bias_used_radps": self.p.filter.odometry_yaw_bias_radps,
                       "camera_msgs_per_s": rx, "camera_frames_processed_per_s": proc,
                       "detection_ms_mean": (float(np.mean(self.detect_ms))
                                             if self.detect_ms else None),
                       "frames": self.frames, "detections": self.detections,
                       "readings": len(res.readings), "accepted": res.n_accepted,
                       "mean_nis": res.mean_nis, "filter_gaps": res.gaps,
                       "ekf_final_xy_m": res.final_mu[:2].tolist(),
                       "ekf_final_theta_rad": float(res.final_mu[2]),
                       "ekf_final_sigma_xy_m": res.final_sigma[:2].tolist(),
                       "odometry_only_final_xy_m": odo.final_mu[:2].tolist()}
        write_json(self.trial_dir / "summary.json", summary)
        return summary

    def write_trajectory(self) -> Path:
        """trajectory.csv: one row per filter step (see runner.write_trajectory_csv)."""
        events = read_events(self.trial_dir / "events.csv")
        with self._lock:
            ekf, odo = self.runner.result(), self.runner_odo.result()
        return write_trajectory_csv(self.trial_dir / "trajectory.csv", ekf, odo, events)

    def summarise_static(self) -> dict:
        """Noise of the bearing (R), the wheel odometry and the ToF from a stationary recording."""
        x0, y0, th0 = self.p.start_pose
        h, _ = bearing_model([x0, y0, th0, 0, 0], self.p.experiment.tag_xy_m,
                             self.p.camera.offset_xy_m)
        b = np.array(self.bearings)
        out = {"n_bearings": int(b.size), "predicted_bearing_rad": h}
        if b.size >= 5:
            out.update(mean_bearing_rad=float(b.mean()), std_bearing_rad=float(b.std(ddof=1)),
                       bias_vs_prediction_rad=float(b.mean() - h),
                       std_in_pixels=float(b.std(ddof=1) * self.fx))
        rx, proc = self._camera_rates()
        out.update(camera_msgs_per_s=rx, camera_frames_processed_per_s=proc)
        if self.detect_ms:
            out["detection_ms_mean"] = float(np.mean(self.detect_ms))
        # Wheel odometry at rest: the measured noise of the prediction inputs (helps choose Q).
        if len(self.static_odom) >= 5:
            o = np.array(self.static_odom)
            out.update(odom_v_mean=float(o[:, 0].mean()), odom_v_std=float(o[:, 0].std(ddof=1)),
                       odom_w_mean=float(o[:, 1].mean()), odom_w_std=float(o[:, 1].std(ddof=1)))
        if len(self.static_tof) >= 5:
            out.update(tof_mean_m=float(np.mean(self.static_tof)),
                       tof_std_m=float(np.std(self.static_tof, ddof=1)))
        write_json(self.trial_dir / "static_bearing_noise.json", out)
        return out


# ---------------------------------------------------------------------- entry point
def _init_ros():
    """Start rclpy WITHOUT its own Ctrl-C handler.

    rclpy's handler shuts the ROS context down on Ctrl-C, after which nothing can be published,
    not even the zero-velocity command.  With Python's default handler, Ctrl-C arrives as
    KeyboardInterrupt in our code while the context is still alive, so 'finally' can stop the
    robot before ROS is shut down.
    """
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):                         # very old rclpy
        rclpy.init()


def _spin_in_thread(node, name):
    """One single-threaded executor for one node, spinning on its own daemon thread."""
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, name=name, daemon=True)
    thread.start()
    return executor, thread


def run_live_trial(params: Params, enable_motion: bool = False,
                   static_seconds: Optional[float] = None, show_feed: bool = True,
                   run_label: Optional[str] = None) -> int:
    """Run one live trial (or a stationary observation).  Returns a process exit code.

    Non-interactive: no key press to start, nothing asked at the end.  The run starts after the
    checks and a short countdown, and the process exits once the ToF stop has settled.
    """
    if enable_motion and not params.experiment.setup_verified:
        print("REFUSING TO MOVE: set experiment.setup_verified to true in the parameter file after "
              "measuring tag_xy_m, start_xy_m, start_heading_deg, barrier_x_m with a tape.")
        return 2
    _init_ros()
    node = None
    spinners = []                                          # (executor, thread) pairs
    try:
        node = LiveTrial(params, enable_motion, static_seconds, run_label)
        enable_motion = node.enable_motion                 # --static overrides motion
        # control and camera each spin on their own executor and thread (module docstring)
        spinners.append(_spin_in_thread(node, "ros_control"))
        spinners.append(_spin_in_thread(node.camera_node, "ros_camera"))
        node.start_detection_thread()
        node.view = LiveView(enabled=show_feed)
        node.view.open()

        if static_seconds and params.motion.enable_motion:
            print("note: --static records WITHOUT moving, so motion is off for this run.")
        print("waiting for wheel odometry" + (" and ToF" if enable_motion else "") + " ...")
        if not node.wait_for_sensors():
            print("sensors not streaming: is the RoboMaster driver running (topics "
                  f"{params.topics.wheel_topic}, {params.topics.tof_topic}, {params.topics.image_topic})?")
            return 1
        print("checking the tag view ...")
        node.check_start_view()
        if enable_motion:
            if not node.travel_budget_ok():
                need = node.last_tof - params.stop.stop_distance_m
                print(f"REFUSING TO MOVE: the ToF reads {node.last_tof:.3f} m, so the robot will "
                      f"drive about {need:.2f} m before the ToF stop, but motion.max_travel_m is "
                      f"{params.motion.max_travel_m:.2f} m.  Raise max_travel_m to at least "
                      f"{need + 0.10:.2f} m (it is only a backstop if the ToF stop fails).")
                return 2
            if not node.wait_until_stationary():
                print("robot is not stationary; cancelled before motion")
                return 1
            if not node.countdown(params.motion.start_countdown_s):
                print("cancelled before the start: the robot did not move")
                return 130
        node.begin()
        node.spin_until_done()                             # ends by itself after the ToF stop
        node.view.close()
        summary = node.summarise()
        traj = node.write_trajectory()

        if not enable_motion:                              # observation only: no trial output
            stats = node.summarise_static()
            print("\nStatic recording (robot did not move):", json.dumps(_rounded(stats), indent=2))
            if stats.get("std_bearing_rad") is not None:
                print(f"-> R: set filter.bearing_sigma_rad to at least "
                      f"{stats['std_bearing_rad']:.4f} (add margin for motion and latency)")
            print(f"saved in {node.trial_dir}")
            return 0

        print("\nRun finished:", json.dumps(_rounded(summary), indent=2))
        print(f"files: {node.trial_dir / 'events.csv'}\n       {traj}")
        label = run_label or node.trial_dir.name
        if summary["status"] == "OK":
            print("store the tape-measured final position (chassis centre, metres):\n"
                  f"  ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:={label} truth:='X Y'")
        else:
            print(f"FAULT run: redo it with the same label ({label}); the old attempt is kept")
        if run_label and int(run_label[1:]) < 10:
            print(f"next run: ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 "
                  f"run:=r{int(run_label[1:]) + 1}")
        elif run_label:
            print("all 10 runs recorded -> ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 "
                  "report:=true")
        return 0 if summary["status"] == "OK" else 3
    except KeyboardInterrupt:
        print("\ninterrupted: commanding zero velocity")
        return 130
    finally:
        if node is not None:
            node.halt()                                    # always leave the robot at rest
            node.stop_detection_thread()
            if node.view is not None:
                node.view.close()
            with node._lock:
                if node.log is not None and not node.log.closed:
                    node.log.close()
        for executor, _ in spinners:                       # stop spinning before destroying
            executor.shutdown(timeout_sec=1.0)
        for _, thread in spinners:
            thread.join(timeout=2.0)
        if node is not None:
            node.camera_node.destroy_node()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
