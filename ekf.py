"""Five-state Extended Kalman Filter for straight-line localisation against one AprilTag.

This module is deliberately free of ROS, OpenCV and file I/O, so that exactly the same
filter code runs (a) live on the robot, (b) offline when a recorded trial is replayed,
and (c) inside the unit tests that reproduce the worked numbers of Lecture 13C.

Notation (Lecture 13C)
----------------------
    state      mu = [x, y, theta, v, omega]   m, m, rad, m/s, rad/s   (world frame)
    input      u                              see ``speed_model`` below
    reading    z  = bearing to the tag        rad, positive = tag to the LEFT of the nose

Filter loop, per step
---------------------
    predict :  mu_bar = g(mu, u)              push the estimate forward        (13C step 1)
               F      = dg/dmu                the slope of the motion          (13C step 2)
               P_bar  = F P F^T + Q           push the uncertainty forward     (13B.3)
    correct :  e      = wrap(z - h(mu_bar))   innovation: how wrong were we    (13C step 5)
               H      = dh/dmu                the slope of the measurement     (13C step 6)
               S      = H P_bar H^T + R       how big a disagreement is normal (13A)
               K      = P_bar H^T S^-1        Kalman gain                      (13A.4)
               mu     = mu_bar + K e,  theta <- wrap(theta)
               P      = P_bar - K H P_bar     covariance correction            (13A.5)

Two ways odometry can enter the prediction (``FilterConfig.speed_model``)
------------------------------------------------------------------------
``"odometry"`` (default, assignment wording "use the motion model and odometry for prediction"):
    The measured wheel speeds (v_odo, w_odo) are the *input*.  The pose is advanced with the
    speeds of the previous step (forward Euler, as in 13C) and the speed states are then
    overwritten by the newest odometry reading.  Rows 4 and 5 of F are therefore zero and the
    odometry noise enters through G.  Consequence: the camera can correct pose but cannot
    persistently correct the speed estimate (the speed is re-seeded every step).

``"lecture"`` (literal Lecture 13C):
    The input is a commanded acceleration (a, alpha); v and omega are carried as states and
    can be corrected through the x-v correlation.  Odometry only seeds the initial speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

STATE_NAMES = ("x", "y", "theta", "v", "omega")
STATE_INDEX = {name: i for i, name in enumerate(STATE_NAMES)}


class FilterError(RuntimeError):
    """Raised when the covariance loses symmetry/positive-definiteness or inputs are invalid."""


def wrap_angle(angle):
    """Fold an angle (rad) into (-pi, pi].

    Uses atan2(sin, cos) exactly as Lecture 13C ("Why the wrap"): sin and cos are blind to
    multiples of 2*pi, so no conditional or language-dependent modulo is needed.
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class FilterConfig:
    """Tunable filter settings.  Q and R are *statements about the world* (Lecture 13C,
    "K is not a tuning parameter"): they are the only knobs, and each must be defended."""

    speed_model: str = "odometry"                      # "odometry" or "lecture"
    # Process noise Q, expressed as variance GROWTH PER SECOND for [x, y, theta, v, omega].
    # The per-step matrix is Q = diag(density) * dt, so halving dt halves Q (13C, Choice 7).
    process_density: Tuple[float, ...] = (1e-4, 1e-4, 1e-4, 2.5e-3, 1e-2)
    # Odometry speed noise (m/s)^2, (rad/s)^2 -> enters through G ("odometry" model only).
    odometry_variance: Tuple[float, float] = (0.0025, 0.01)
    # Commanded-acceleration noise (m/s^2)^2, (rad/s^2)^2 -> G Qu G^T ("lecture" model only).
    input_variance: Tuple[float, float] = (0.25, 1.0)
    covariance_update: str = "short"                   # "short" = 13A.5, "joseph" = stable form
    max_dt: float = 0.25                               # steps longer than this are counted as gaps


@dataclass
class UpdateResult:
    """Everything worth logging about one measurement update."""

    accepted: bool            # False -> gated out, state and P untouched
    innovation: np.ndarray    # e  (wrapped where the component is an angle)
    S: np.ndarray             # innovation covariance
    K: np.ndarray             # Kalman gain, shape (5, m), computed even when gated out
    nis: float                # normalised innovation squared  e^T S^-1 e


# --------------------------------------------------------------------------------------
# Motion models (prediction)
# --------------------------------------------------------------------------------------
def motion_model_odometry(mu, u, dt):
    """g for the odometry-input model.  u = (v_odo, w_odo) in m/s, rad/s.

    The pose uses the speeds carried in the state (i.e. the previous odometry reading),
    which is the forward-Euler step of Lecture 13C; the speed states are then re-seeded
    from the newest odometry reading.
    """
    x, y, th, v, w = mu
    return np.array([x + v * math.cos(th) * dt,
                     y + v * math.sin(th) * dt,
                     wrap_angle(th + w * dt),
                     u[0],
                     u[1]])


def motion_jacobians_odometry(mu, dt):
    """F = dg/dmu (5x5) and G = dg/du (5x2) for the odometry-input model."""
    th, v = mu[2], mu[3]
    c, s = math.cos(th), math.sin(th)
    F = np.zeros((5, 5))
    F[0, 0] = F[1, 1] = F[2, 2] = 1.0
    F[0, 2], F[1, 2] = -v * s * dt, v * c * dt          # heading error leaks into position
    F[0, 3], F[1, 3] = c * dt, s * dt                   # speed error leaks into position
    F[2, 4] = dt                                        # turn-rate error leaks into heading
    # Rows 3 and 4 (v, omega) stay zero: they are overwritten by the odometry input.
    G = np.zeros((5, 2))
    G[3, 0] = G[4, 1] = 1.0
    return F, G


def motion_model_lecture(mu, u, dt):
    """g of Lecture 13C step 1: Euler unicycle with acceleration inputs u = (a, alpha)."""
    x, y, th, v, w = mu
    return np.array([x + v * math.cos(th) * dt,
                     y + v * math.sin(th) * dt,
                     wrap_angle(th + w * dt),
                     v + u[0] * dt,
                     w + u[1] * dt])


def motion_jacobians_lecture(mu, dt):
    """F (5x5) exactly as printed in Lecture 13C ("F assembled") and G = dg/du (5x2).

    a and alpha are *inputs*, not states, so they get no column in F (13C, Choice 2).
    G is only used to turn command noise into covariance (G Qu G^T).
    """
    th, v = mu[2], mu[3]
    c, s = math.cos(th), math.sin(th)
    F = np.eye(5)
    F[0, 2], F[1, 2] = -v * s * dt, v * c * dt
    F[0, 3], F[1, 3] = c * dt, s * dt
    F[2, 4] = dt
    G = np.zeros((5, 2))
    G[3, 0] = G[4, 1] = dt
    return F, G


# --------------------------------------------------------------------------------------
# Measurement models (correction)
# --------------------------------------------------------------------------------------
def bearing_model(mu, tag_xy, cam_offset=(0.0, 0.0)):
    """Predicted bearing h and its 1x5 Jacobian H.

    h = atan2(dy, dx) - theta, with (dx, dy) the vector from the *camera* to the tag.
    Sign convention (Lecture 13C step 4): negative bearing = tag to the right of the nose.

    With ``cam_offset = (0, 0)`` the camera sits at the robot reference point and
        H = [ dy/q, -dx/q, -1, 0, 0 ],   q = dx^2 + dy^2            (13C, "H assembled")
    A non-zero offset (camera ahead of / beside the reference point) is an *extension* of the
    lecture model: the camera position is p + R(theta) * offset, which only changes the theta
    entry of H.  It is verified against a numerical Jacobian in tests/test_ekf_lecture.py.
    """
    x, y, th = mu[0], mu[1], mu[2]
    ox, oy = cam_offset
    c, s = math.cos(th), math.sin(th)
    pcx = x + ox * c - oy * s                           # camera position in the world frame
    pcy = y + ox * s + oy * c
    dx, dy = tag_xy[0] - pcx, tag_xy[1] - pcy
    q = dx * dx + dy * dy
    h = float(wrap_angle(math.atan2(dy, dx) - th))
    dpx_dth = -ox * s - oy * c                          # d(camera position)/d(theta)
    dpy_dth = ox * c - oy * s
    H = np.zeros((1, 5))
    H[0, 0] = dy / q
    H[0, 1] = -dx / q
    H[0, 2] = (dy * dpx_dth - dx * dpy_dth) / q - 1.0
    return h, H


def range_model(mu, tag_xy):
    """Predicted range and its 1x5 Jacobian (13C "H, row 1").  Not used by the bearing-only
    experiment; kept so the lecture's range+bearing worked example can be regression-tested."""
    dx, dy = tag_xy[0] - mu[0], tag_xy[1] - mu[1]
    r = math.hypot(dx, dy)
    H = np.zeros((1, 5))
    H[0, 0], H[0, 1] = -dx / r, -dy / r
    return r, H


# --------------------------------------------------------------------------------------
# The filter
# --------------------------------------------------------------------------------------
class ExtendedKalmanFilter:
    """Time-stamped EKF.  ``predict`` advances to an absolute time; ``update`` fuses a reading.

    ``propagate_covariance=False`` implements the *optional investigation*: the state still
    moves with the motion model, but P is NOT pushed through F P F^T + Q.  Measurement
    corrections (K, 13A.5) are kept, so P can only ever shrink.
    """

    def __init__(self, mu0: Sequence[float], P0: np.ndarray, cfg: FilterConfig, t0: float,
                 propagate_covariance: bool = True):
        self.mu = np.array(mu0, dtype=float)
        self.P = np.array(P0, dtype=float)
        self.cfg = cfg
        self.t = float(t0)
        self.propagate_covariance = propagate_covariance
        self.gaps = 0                                  # steps longer than cfg.max_dt
        self._check_covariance()

    # -- helpers ------------------------------------------------------------------------
    def _check_covariance(self):
        """A covariance must be finite, symmetric and positive semi-definite (13C, 'legal P').
        A broken P does not crash the filter, it silently makes the gain push the wrong way,
        so we fail loudly instead."""
        if (self.mu.shape != (5,) or self.P.shape != (5, 5)
                or not np.isfinite(self.mu).all() or not np.isfinite(self.P).all()
                or not np.allclose(self.P, self.P.T, atol=1e-10)
                or np.linalg.eigvalsh(self.P).min() < -1e-9):
            raise FilterError("covariance is not finite / symmetric / positive semi-definite")

    @property
    def sigma(self) -> np.ndarray:
        """One-sigma uncertainty of each state: sqrt of the diagonal of P (report quantity)."""
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))

    # -- prediction ---------------------------------------------------------------------
    def predict(self, t: float, u: Sequence[float]) -> float:
        """Advance the filter to absolute time ``t`` using input ``u``; returns the step dt."""
        dt = t - self.t
        if dt <= 0.0:
            return 0.0                                  # duplicate / reversed stamp: ignore
        if dt > self.cfg.max_dt:
            self.gaps += 1                              # still integrated, but flagged
        if self.cfg.speed_model == "odometry":
            F, G = motion_jacobians_odometry(self.mu, dt)
            mu_new = motion_model_odometry(self.mu, u, dt)
            Qu = np.diag(self.cfg.odometry_variance)
        elif self.cfg.speed_model == "lecture":
            F, G = motion_jacobians_lecture(self.mu, dt)
            mu_new = motion_model_lecture(self.mu, u, dt)
            Qu = np.diag(self.cfg.input_variance)
        else:
            raise FilterError(f"unknown speed_model {self.cfg.speed_model!r}")
        if self.propagate_covariance:
            # 13B.3: reshape the old uncertainty (F P F^T), add the input noise (G Qu G^T)
            # and the budget for everything the model does not contain (Q * dt).
            Q = np.diag(self.cfg.process_density) * dt
            self.P = F @ self.P @ F.T + G @ Qu @ G.T + Q
            self.P = 0.5 * (self.P + self.P.T)          # force symmetry, removes rounding bugs
        self.mu = mu_new
        self.t = t
        self._check_covariance()
        return dt

    # -- correction ---------------------------------------------------------------------
    def update(self, z, h, H, R, wrap_rows: Sequence[int] = (),
               gate: Optional[float] = None) -> UpdateResult:
        """Generic EKF correction for an m-dimensional reading.

        ``wrap_rows`` lists the readings that are angles; their innovation is folded into
        (-pi, pi] (13C step 5).  ``gate`` is a limit on the normalised innovation squared
        (3.84 = 95 % point of chi-square with ONE degree of freedom, i.e. one bearing).
        The gain K is computed and returned even if the reading is rejected, so it can be
        plotted for the optional investigation.
        """
        z, h = np.atleast_1d(np.asarray(z, float)), np.atleast_1d(np.asarray(h, float))
        H, R = np.atleast_2d(H), np.atleast_2d(R)
        e = z - h
        for i in wrap_rows:
            e[i] = wrap_angle(e[i])
        S = H @ self.P @ H.T + R                        # how big a disagreement is normal
        K = np.linalg.solve(S, H @ self.P).T            # K = P H^T S^-1   (13A.4), shape 5 x m
        nis = float(e @ np.linalg.solve(S, e))
        accepted = gate is None or nis <= gate
        if accepted:
            self.mu = self.mu + K @ e                   # move the estimate by K e
            self.mu[2] = wrap_angle(self.mu[2])         # second wrap: on theta itself (13C step 9)
            if self.cfg.covariance_update == "joseph":
                A = np.eye(5) - K @ H
                self.P = A @ self.P @ A.T + K @ R @ K.T
            else:
                self.P = self.P - K @ H @ self.P        # 13A.5: P = P_bar - K H P_bar
            self.P = 0.5 * (self.P + self.P.T)
            self._check_covariance()
        return UpdateResult(accepted, e, S, K, nis)
