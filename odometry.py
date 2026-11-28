"""Wheel odometry: convert the driver's wheel joint rates into body speeds.

The RoboMaster EP has four mecanum wheels.  The ROS driver publishes their rolling rates on
``/joint_states_p`` (rad/s).  The kinematics below are the ones verified in the Phase 3
package (``rm_phase3_odometry/sensor_measurements.py``, Lecture 11B mecanum arrangement) and
are re-implemented here so that Phase 4 is self-contained:

    wheel order FR, FL, RL, RR ;  radius r = 0.05 m ;  lx + ly = 0.20 m
    vx = r/4 (q1 + q2 + q3 + q4)             forward speed        -> v_odo  (used by the EKF)
    vy = r/4 (q1 - q2 + q3 - q4)             lateral speed        -> logged only (should be ~0)
    wz = r/(4*0.20) (q1 - q2 - q3 + q4)      yaw rate             -> w_odo  (used by the EKF)

The driver has already flipped the left-side wheel signs so that "forward" is positive for
all four joints; they must NOT be flipped again.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

WHEEL_NAMES = ("front_right_wheel_joint", "front_left_wheel_joint",
               "rear_left_wheel_joint", "rear_right_wheel_joint")


def wheel_velocity(names: Sequence[str], velocities: Sequence[float],
                   radius: float = 0.05, axis: float = 0.20) -> Optional[Tuple[float, float, float]]:
    """Return (vx m/s, vy m/s, wz rad/s) from a JointState name/velocity pair of lists,
    or None when the message carries no wheel joints at all (e.g. the arm's joint states).

    Joint order in the message is irrelevant (looked up by name); the message may also carry
    non-wheel joints (arm, gripper), which are ignored.  Raises ValueError on a malformed or
    implausible message so that the caller can refuse to use it.
    """
    names = list(names)
    if not any(n in names for n in WHEEL_NAMES):
        # The driver also publishes the ARM servo states on the same topic (5 Hz, positions
        # only, no velocities).  Those are not wheel messages: ignore them, not an error.
        return None
    if len(names) != len(velocities) or len(set(names)) != len(names):
        raise ValueError("WHEEL_NAMES_INVALID")
    try:
        raw = np.array([velocities[names.index(n)] for n in WHEEL_NAMES], dtype=float)
    except ValueError as exc:
        raise ValueError("WHEEL_JOINTS_MISSING") from exc
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 100.0:
        raise ValueError("WHEEL_SPEED_INVALID")
    fr, fl, rl, rr = raw * radius
    return (float((fr + fl + rl + rr) / 4.0),
            float((fr - fl + rl - rr) / 4.0),
            float((fr - fl - rl + rr) / (4.0 * axis)))


def is_stationary(v: float, w: float, linear: float = 0.005, angular: float = 0.03) -> bool:
    """True when both speeds are below the 'robot is at rest' thresholds (Phase 3 values)."""
    return math.isfinite(v) and math.isfinite(w) and abs(v) < linear and abs(w) < angular
