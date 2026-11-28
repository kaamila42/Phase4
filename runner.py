"""Event-driven filter runner shared by the live robot node and the offline replay.

Why this module exists
----------------------
The assignment's optional investigation must be run "using the same recorded data from one
trial".  That is only meaningful if the offline filter is *the same code path* as the live one.
``FilterRunner`` is that single code path:

    live node  --(callbacks)-->  FilterRunner.odom / .bearing   (events arrive in real time)
    replay()   --(events.csv)-->  FilterRunner.odom / .bearing   (same events, later)

Three kinds of event drive the filter (everything else in the log is bookkeeping):

    begin    the operator-confirmed start of the trial; fixes t0 and the known start pose
    odom     wheel-odometry speeds (v_odo, w_odo)  -> prediction step
    bearing  AprilTag bearing z                    -> measurement update

Odometry arrives at its own rate and the camera at another, so a bearing reading first
advances the filter to the camera time (holding the latest odometry speeds, i.e. a
zero-order hold) and then corrects.  The next odometry sample continues from there.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .ekf import ExtendedKalmanFilter, bearing_model
from .params import Params


@dataclass
class Reading:
    """One bearing reading and what the filter did with it (the 'reading number' of the
    optional investigation is ``index``)."""
    index: int
    t: float
    z: float                    # measured bearing, rad
    h: float                    # bearing the filter expected
    innovation: float           # e = wrap(z - h), rad
    S: float                    # innovation variance, rad^2
    nis: float                  # e^2 / S, expected mean 1 for ONE degree of freedom
    accepted: bool
    K: np.ndarray               # Kalman gain column (5,)  [x, y, theta, v, omega]
    sigma_before: np.ndarray    # one-sigma of each state just before the correction
    sigma_after: np.ndarray     # ... and just after (equal if the reading was rejected)


@dataclass
class ReplayResult:
    t: np.ndarray               # time of every filter step (s)
    mu: np.ndarray              # (N, 5) state history
    sigma: np.ndarray           # (N, 5) one-sigma history
    readings: List[Reading]
    final_mu: np.ndarray
    final_sigma: np.ndarray
    final_P: np.ndarray
    gaps: int = 0               # steps longer than max_dt (diagnostic)
    kinds: List[str] = field(default_factory=list)   # "begin" / "odom" / "bearing" per step

    @property
    def n_accepted(self) -> int:
        return sum(r.accepted for r in self.readings)

    @property
    def mean_nis(self) -> float:
        """Average NIS over accepted readings; about 1 means Q and R are about right (1 dof)."""
        vals = [r.nis for r in self.readings if r.accepted]
        return float(np.mean(vals)) if vals else float("nan")


class FilterRunner:
    """Feeds timestamped events to the EKF and records the full history."""

    def __init__(self, params: Params, *, use_camera: bool = True,
                 propagate_covariance: bool = True, gate="config"):
        self.p = params
        self.use_camera = use_camera
        self.propagate_covariance = propagate_covariance
        # gate="config" -> use the YAML value; gate=None -> disabled (used by the optional
        # investigation so that covariance propagation is the ONLY difference).
        self.gate = params.filter.gate_nis if gate == "config" else gate
        self.ekf: Optional[ExtendedKalmanFilter] = None
        self.last_u = (0.0, 0.0)
        self._seeded = False
        self._t: List[float] = []
        self._mu: List[np.ndarray] = []
        self._sigma: List[np.ndarray] = []
        self._kinds: List[str] = []
        self.readings: List[Reading] = []

    # -- helpers ------------------------------------------------------------------------
    def _record(self, t, kind):
        self._kinds.append(kind)
        self._t.append(t)
        self._mu.append(self.ekf.mu.copy())
        self._sigma.append(self.ekf.sigma.copy())

    # -- events -------------------------------------------------------------------------
    def begin(self, t: float):
        """Start the filter at the KNOWN start pose with the starting covariance P0.

        P0 states how well the operator placed the robot.  Too small is the dangerous error
        (the filter would reject the very readings that could correct it), so the defaults in
        the YAML are modest (13C, Choice 5).
        """
        f = self.p.filter
        x0, y0, th0 = self.p.start_pose
        P0 = np.diag([f.start_sigma_xy_m ** 2, f.start_sigma_xy_m ** 2,
                      np.radians(f.start_sigma_heading_deg) ** 2,
                      f.start_sigma_speed_mps ** 2, f.start_sigma_omega_radps ** 2])
        self.ekf = ExtendedKalmanFilter([x0, y0, th0, 0.0, 0.0], P0, f.to_filter_config(), t,
                                        propagate_covariance=self.propagate_covariance)
        self._record(t, "begin")

    def odom(self, t: float, v: float, w: float):
        """Prediction step driven by the wheel-odometry speeds.

        The wheel yaw rate carries a constant offset (measured at rest, where the true rate is
        zero); it is removed here, so the live run and every replay use the same corrected input.
        events.csv keeps the raw value.
        """
        if self.ekf is None:
            return
        w = w - self.p.filter.odometry_yaw_bias_radps
        if self.p.filter.speed_model == "lecture":
            # Literal 13C: speeds are states; odometry only seeds them once, afterwards the
            # model coasts with zero commanded acceleration.
            if not self._seeded:
                self.ekf.mu[3], self.ekf.mu[4] = v, w
                self._seeded = True
            self.ekf.predict(t, (0.0, 0.0))
        else:
            self.ekf.predict(t, (v, w))
        self.last_u = (v, w)
        self._record(t, "odom")

    def bearing(self, t: float, z: float) -> Optional[Reading]:
        """Measurement update with one AprilTag bearing (the camera correction)."""
        if self.ekf is None or not self.use_camera:
            return None
        u = (0.0, 0.0) if self.p.filter.speed_model == "lecture" else self.last_u
        self.ekf.predict(t, u)                          # bring the estimate to the camera time
        sigma_before = self.ekf.sigma.copy()
        h, H = bearing_model(self.ekf.mu, self.p.experiment.tag_xy_m, self.p.camera.offset_xy_m)
        R = np.array([[self.p.filter.bearing_sigma_rad ** 2]])
        res = self.ekf.update(z, h, H, R, wrap_rows=(0,), gate=self.gate)
        reading = Reading(index=len(self.readings) + 1, t=t, z=float(z), h=float(h),
                          innovation=float(res.innovation[0]), S=float(res.S[0, 0]),
                          nis=res.nis, accepted=res.accepted, K=res.K[:, 0].copy(),
                          sigma_before=sigma_before, sigma_after=self.ekf.sigma.copy())
        self.readings.append(reading)
        self._record(t, "bearing")
        return reading

    # -- results ------------------------------------------------------------------------
    def result(self) -> ReplayResult:
        if self.ekf is None:
            raise RuntimeError("filter never started: no 'begin' event")
        return ReplayResult(t=np.array(self._t), mu=np.array(self._mu),
                            sigma=np.array(self._sigma), readings=list(self.readings),
                            final_mu=self.ekf.mu.copy(), final_sigma=self.ekf.sigma.copy(),
                            final_P=self.ekf.P.copy(), gaps=self.ekf.gaps,
                            kinds=list(self._kinds))


def replay(events: list, params: Params, **runner_kwargs) -> ReplayResult:
    """Re-run the filter over a recorded event list (see ``trial_log.read_events``).

    Keyword options select the variant being compared:
        use_camera=False             -> "odometry alone" baseline (prediction only)
        propagate_covariance=False   -> optional investigation (no F P F^T + Q)
        gate=None                    -> disable the NIS gate
    """
    runner = FilterRunner(params, **runner_kwargs)
    for ev in events:
        kind = ev["kind"]
        if kind == "begin":
            runner.begin(ev["t"])
        elif kind == "odom":
            runner.odom(ev["t"], ev["v_odo"], ev["w_odo"])
        elif kind == "bearing":
            runner.bearing(ev["t"], ev["bearing"])
    return runner.result()


# --------------------------------------------------------------------------------------
# Per-step CSV of one run
# --------------------------------------------------------------------------------------
TRAJECTORY_COLUMNS = [
    "t_s", "t_rel_s", "step",
    "ekf_x_m", "ekf_y_m", "ekf_theta_rad", "ekf_v_mps", "ekf_omega_radps",
    "sigma_x_m", "sigma_y_m", "sigma_theta_rad",
    "odo_x_m", "odo_y_m", "odo_theta_rad", "tof_m",
    "z_rad", "h_rad", "innovation_rad", "nis", "accepted", "K_x", "K_y", "K_theta"]


def write_trajectory_csv(path: Path, ekf: ReplayResult, odo: Optional[ReplayResult] = None,
                         events: Optional[list] = None) -> Path:
    """One row per filter step: estimate, one-sigma, odometry-only estimate, latest ToF and,
    on bearing rows, the measurement, prediction, innovation, NIS and Kalman gain.

    ``events.csv`` stays the raw record (what the sensors said); this file is what the filter
    made of it, ready for plotting.  Three decimals: millimetres and milliradians.
    """
    def f3(v):
        return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.3f}"

    odo_t = odo.t if odo is not None and len(odo.t) else None
    tof = [(e["t"], e["tof"]) for e in (events or []) if e.get("kind") == "tof" and "tof" in e]
    tof_t = np.array([t for t, _ in tof]) if tof else None
    readings = iter(ekf.readings)
    kinds = ekf.kinds or ["odom"] * len(ekf.t)
    t0 = float(ekf.t[0]) if len(ekf.t) else 0.0
    path = Path(path)
    with open(path, "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(TRAJECTORY_COLUMNS)
        for t, mu, sig, kind in zip(ekf.t, ekf.mu, ekf.sigma, kinds):
            row = [f3(float(t)), f3(float(t) - t0), kind,
                   *(f3(float(v)) for v in mu), *(f3(float(v)) for v in sig[:3])]
            if odo_t is not None:                         # odometry-only estimate at time t
                k = max(int(np.searchsorted(odo_t, t, side="right")) - 1, 0)
                row += [f3(float(v)) for v in odo.mu[k][:3]]
            else:
                row += ["", "", ""]
            if tof_t is not None and t >= tof_t[0]:       # latest ToF reading at time t
                row.append(f3(float(tof[int(np.searchsorted(tof_t, t, side="right")) - 1][1])))
            else:
                row.append("")
            if kind == "bearing":
                r = next(readings)
                row += [f3(r.z), f3(r.h), f3(r.innovation), f3(r.nis), int(r.accepted),
                        f3(float(r.K[0])), f3(float(r.K[1])), f3(float(r.K[2]))]
            else:
                row += [""] * 8
            out.writerow(row)
    return path
