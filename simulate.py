"""Synthetic straight-line pass, for dry runs and tests (NEVER experimental data).

A simulated trial produces exactly the same ``events.csv`` the live node records, so the whole
pipeline (replay -> table -> plots -> optional investigation) can be exercised without the
robot.  Every file written here is flagged ``synthetic: true`` and every report built from it
is stamped "SYNTHETIC DATA".

What is simulated (all of it is an assumption, chosen to resemble the real robot):
    truth      unicycle driving along +x from a start pose that differs slightly from the
               pose the filter is told (placement error), with a small yaw-rate bias
    odometry   true speed * (1 + scale error) + white noise     (the dominant real error)
    camera     true bearing to the tag + Gaussian noise, only when the tag is inside the
               field of view and closer than ``max_detect_range``, detected with probability p
    ToF        barrier distance + noise; the same stop rule as the live node ends the run
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .ekf import bearing_model
from .params import Params
from .stop_logic import TofStopMonitor, STOP, HARD_STOP
from .trial_log import EventLog, new_trial_dir, read_events, write_json


@dataclass
class SimSettings:
    odo_scale_sigma: float = 0.04          # per-trial wheel-scale error (fraction of speed)
    odo_speed_noise: float = 0.01          # m/s, white
    odo_omega_noise: float = 0.01          # rad/s, white
    omega_bias_sigma: float = 0.006        # rad/s, constant per trial (true heading drift)
    start_error_xy: float = 0.015          # m, robot not exactly where the filter is told
    start_error_heading: float = math.radians(1.5)
    bearing_noise: float = 0.012           # rad, the simulated camera's real noise
    detect_prob: float = 0.9
    fov_half_angle: float = math.radians(40.0)   # slightly inside the 45 deg image edge
    max_detect_range: float = 2.8          # m, a 0.15 m tag is too small beyond this
    tof_noise: float = 0.005               # m
    odom_rate: float = 20.0                # Hz
    camera_rate: float = 12.5              # Hz (Phase 3 throttle)
    tof_rate: float = 10.0                 # Hz
    decel_time: float = 0.15               # s, chassis brakes after the stop command
    settle_time: float = 0.8               # s of stationary data after stopping


def simulate_trial(params: Params, seed: int, cfg: SimSettings = SimSettings()) -> Tuple[List[dict], dict]:
    """Return (events, truth) for one synthetic trial."""
    rng = np.random.default_rng(seed)
    ex = params.experiment
    x0, y0, th0 = params.start_pose
    # The robot's TRUE start differs a little from what the filter is told.
    x = x0 + rng.normal(0, cfg.start_error_xy)
    y = y0 + rng.normal(0, cfg.start_error_xy)
    th = th0 + rng.normal(0, cfg.start_error_heading)
    scale = 1.0 + rng.normal(0, cfg.odo_scale_sigma)
    w_bias = rng.normal(0, cfg.omega_bias_sigma)
    barrier = ex.barrier_x_m if ex.barrier_x_m is not None else ex.tag_xy_m[0] + 0.4
    monitor = TofStopMonitor(params.stop.stop_distance_m, params.stop.hard_stop_distance_m,
                             params.stop.consecutive_readings)
    v_max, accel = params.motion.forward_speed_mps, params.motion.ramp_accel_mps2

    dt = 0.005
    events = [{"kind": "begin", "t": 0.0}]
    next_odom = next_cam = next_tof = 0.0
    t, v_true, stop_time, stopped = 0.0, 0.0, None, False
    v_at_stop = 0.0
    while True:
        # ---- command: ramp up, then (after the ToF trigger) ramp down -------------------
        if stop_time is None:
            v_true = min(v_max, accel * t)
        else:
            v_true = max(0.0, v_at_stop * (1.0 - (t - stop_time) / cfg.decel_time))
            if v_true == 0.0 and t - stop_time > cfg.decel_time + cfg.settle_time:
                break
        w_true = w_bias if v_true > 0 else 0.0
        # ---- truth integration ----------------------------------------------------------
        x += v_true * math.cos(th) * dt
        y += v_true * math.sin(th) * dt
        th += w_true * dt
        t += dt
        if t > 60.0:
            raise RuntimeError("simulation did not stop: check barrier_x_m and tag geometry")
        # ---- sensors --------------------------------------------------------------------
        if t >= next_odom:
            next_odom += 1.0 / cfg.odom_rate
            events.append({"kind": "odom", "t": t,
                           "v_odo": v_true * scale + rng.normal(0, cfg.odo_speed_noise) * (v_true > 0),
                           "w_odo": w_true + rng.normal(0, cfg.odo_omega_noise) * (v_true > 0),
                           "vy_odo": rng.normal(0, 0.003)})
        if t >= next_cam:
            next_cam += 1.0 / cfg.camera_rate
            h, _ = bearing_model([x, y, th, 0, 0], ex.tag_xy_m, params.camera.offset_xy_m)
            rng_to_tag = math.hypot(ex.tag_xy_m[0] - x, ex.tag_xy_m[1] - y)
            if (abs(h) < cfg.fov_half_angle and rng_to_tag < cfg.max_detect_range
                    and rng.random() < cfg.detect_prob):
                events.append({"kind": "bearing", "t": t,
                               "bearing": h + rng.normal(0, cfg.bearing_noise),
                               "tag_width_px": 315.0 * ex.tag_size_m / rng_to_tag})
        if t >= next_tof:
            next_tof += 1.0 / cfg.tof_rate
            sensor_x = x + ex.tof_offset_x_m * math.cos(th)
            r = (barrier - sensor_x) / max(math.cos(th), 1e-3) + rng.normal(0, cfg.tof_noise)
            events.append({"kind": "tof", "t": t, "tof": r})
            if stop_time is None and monitor.update(r, 0.03, 1.2) in (STOP, HARD_STOP):
                stop_time, v_at_stop = t, v_true
                events.append({"kind": "stop", "t": t, "tof": r, "note": "tof_stop"})
    events.append({"kind": "end", "t": t})
    truth = {"x": x, "y": y, "theta_deg": math.degrees(th), "source": "synthetic",
             "odometry_scale": scale}
    return events, truth


def write_sim_trial(params: Params, results_dir: Path, seed: int) -> Path:
    """Simulate one trial and store it in the same layout as a live trial."""
    events, truth = simulate_trial(params, seed)
    trial_dir = new_trial_dir(results_dir, synthetic=True)
    log = EventLog(trial_dir / "events.csv")
    for ev in events:
        ev = dict(ev)
        t, kind = ev.pop("t"), ev.pop("kind")
        log.write(t, kind, **ev)
    log.close()
    write_json(trial_dir / "metadata.json", {"synthetic": True, "seed": seed,
                                             "params": params.snapshot(),
                                             "warning": "SYNTHETIC DATA - not an experiment"})
    write_json(trial_dir / "ground_truth.json", truth)
    return trial_dir
