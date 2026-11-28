"""Time-of-flight (ToF) stop logic: end each run when the barrier is closer than 20 cm.

The assignment requires the robot to stop at less than 20 cm from the ToF-measured target.
The ToF only decides *when to stop*.  It is deliberately NOT an input to the EKF: the
filter's correction is the camera bearing (assignment), and feeding the ToF into the filter
would make the final position almost known, hiding the odometry-versus-EKF comparison.

Rules (all in metres, from ``sensor_msgs/Range``):
    * a reading is VALID when it is finite and ``min_range <= r < max_range``
      (the driver reports max_range for "nothing seen", which must not count as a distance);
    * ``stop_distance``: STOP after ``consecutive`` valid readings below it (debounce against
      a single spurious sample);
    * ``hard_stop_distance``: HARD_STOP on ONE reading below it, and on a finite reading
      below ``min_range`` (the barrier is closer than the sensor can resolve);
    * invalid readings neither count nor reset the debounce; the caller separately enforces
      freshness (no new ToF message for ``tof_timeout`` seconds while moving is a fault).
"""
from __future__ import annotations

import math

CLEAR, INVALID, STOP, HARD_STOP = "CLEAR", "INVALID", "STOP", "HARD_STOP"


class TofStopMonitor:
    def __init__(self, stop_distance: float = 0.20, hard_stop_distance: float = 0.12,
                 consecutive: int = 2):
        if not 0.0 < hard_stop_distance < stop_distance:
            raise ValueError("need 0 < hard_stop_distance < stop_distance")
        if consecutive < 1:
            raise ValueError("consecutive must be >= 1")
        self.stop_distance = stop_distance
        self.hard_stop_distance = hard_stop_distance
        self.consecutive = consecutive
        self.count = 0                                   # consecutive valid readings < stop_distance

    def update(self, rng: float, min_range: float, max_range: float) -> str:
        """Feed one Range message; returns CLEAR, INVALID, STOP or HARD_STOP."""
        if not all(map(math.isfinite, (rng, min_range, max_range))) or rng < 0.0:
            return INVALID
        if rng < min_range:                              # closer than the sensor can measure
            return HARD_STOP
        if rng >= max_range:                             # driver's "nothing in range" value
            return INVALID
        if rng < self.hard_stop_distance:
            return HARD_STOP
        if rng < self.stop_distance:
            self.count += 1
            return STOP if self.count >= self.consecutive else CLEAR
        self.count = 0                                   # back above the threshold: restart
        return CLEAR
