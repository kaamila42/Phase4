"""Live camera window for robot runs: the newest frame, the tag detection and the filter state.

Why it is built this way (low latency)
--------------------------------------
* Only the NEWEST frame is ever drawn.  The camera subscription keeps a queue of one, its
  callback only stores the frame, and the window draws whatever is newest when it refreshes.
  There is no queue anywhere, so a slow moment can never build up a backlog of old frames.
* Drawing and ``cv2.imshow`` run on the main thread (GUI toolkits require that).  ROS callbacks
  run on the executor's threads and tag detection on its own thread, so the window can never
  delay the ToF stop, and the detector can never hold up the window.
* The window shows every frame the driver publishes (about 30 per second); the detector only
  runs on the newest frame every ``camera.min_interval_s`` (as in Phase 3), so the outline of
  the tag is refreshed less often than the picture.

What the overlay means
----------------------
    green outline + green line   the tag as DETECTED in the latest processed frame: the
                                 measured bearing z
    yellow line                  where the FILTER expects the tag: the predicted bearing h(mu)
                                 from the current estimate (or from the start pose before the
                                 run).  The gap between the two lines is the innovation that
                                 the Kalman gain turns into a correction.
    top line                     run state and the ToF range (red at or below the stop distance)
    text lines                   EKF estimate with one-sigma, odometry-only estimate, readings,
                                 camera rates and the driver-to-node delay of the image

The two vertical lines use the pinhole model without lens distortion, so near the image edges
they are approximate; the filter itself always uses the undistorted bearing.
"""
from __future__ import annotations

import math
import os
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

GREEN, YELLOW, RED, ORANGE, WHITE, GREY = ((60, 220, 60), (0, 220, 255), (40, 40, 230),
                                           (0, 150, 255), (255, 255, 255), (170, 170, 170))
FONT = cv2.FONT_HERSHEY_SIMPLEX


def bearing_to_column(bearing: float, fx: float, cx: float, yaw_offset: float = 0.0) -> Optional[float]:
    """Image column of a bearing (left positive), pinhole model, distortion ignored."""
    b = bearing - yaw_offset
    if not math.isfinite(b) or abs(b) > 1.3:                     # behind / far outside the view
        return None
    return cx - fx * math.tan(b)


def _shade(img, x0, y0, x1, y1, alpha=0.6):
    """Darken a rectangle in place so text on top of it is readable on any background."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1.0 - alpha)).astype(np.uint8)


def _text(img, txt, org, color=WHITE, scale=0.45, thick=1, shade=True):
    """Text on a darkened box (cheaper and cleaner than outlined text)."""
    if shade:
        (tw, th), base = cv2.getTextSize(txt, FONT, scale, thick)
        _shade(img, org[0] - 3, org[1] - th - 3, org[0] + tw + 3, org[1] + base + 1)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def _vline(img, u, color, label, label_y):
    if u is None:
        return
    h, w = img.shape[:2]
    x = int(round(u))
    if 0 <= x < w:
        cv2.line(img, (x, 80), (x, h - 30), color, 1, cv2.LINE_AA)
        _text(img, label, (min(max(x + 4, 0), w - 70), label_y), color, 0.4)


def draw_overlay(frame: np.ndarray, info: dict) -> np.ndarray:
    """Return a copy of ``frame`` with the detection and filter state drawn on it.

    ``info`` keys (all optional): state, fault, tof, tof_valid, stop_distance, mu, sigma,
    odo_mu, n_readings, n_accepted, last_nis, obs, obs_age, pred_bearing, fx, cx, cy,
    yaw_offset, rx_fps, proc_fps, latency_ms, detect_ms, view_fps, frame_age.
    """
    img = frame.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    fx, cx, cy = info.get("fx", 315.0), info.get("cx", w / 2), info.get("cy", h / 2)
    yaw = info.get("yaw_offset", 0.0)

    # optical centre
    cv2.drawMarker(img, (int(cx), int(cy)), GREY, cv2.MARKER_CROSS, 12, 1)

    # detection (green) - only if recent, so a stale outline never looks like a live one
    obs, age = info.get("obs"), info.get("obs_age")
    if obs is not None and age is not None and age < 0.3:
        corners = getattr(obs, "corners", None)
        if corners is not None:
            cv2.polylines(img, [np.round(corners).astype(np.int32).reshape(-1, 1, 2)], True,
                          GREEN, 2, cv2.LINE_AA)
        _vline(img, bearing_to_column(obs.bearing, fx, cx, yaw), GREEN,
               f"z {obs.bearing:+.3f}", h - 58)
    # prediction (yellow)
    pred = info.get("pred_bearing")
    if pred is not None:
        _vline(img, bearing_to_column(pred, fx, cx, yaw), YELLOW, f"h {pred:+.3f}", h - 38)

    # state + ToF (top line)
    state = info.get("state", "?")
    if info.get("fault"):
        state = f"{state}  FAULT: {info['fault']}"
    tof, stop_d = info.get("tof"), info.get("stop_distance", 0.20)
    if tof is None or not info.get("tof_valid", False):
        tof_txt, tof_col = "ToF  --", GREY
    else:
        tof_col = RED if tof <= stop_d else (ORANGE if tof < 0.5 else GREEN)
        tof_txt = f"ToF {tof:.3f} m  (stop < {stop_d:.2f})"
    cv2.rectangle(img, (0, 0), (w, 22), (0, 0, 0), -1)
    _text(img, state, (6, 16), RED if info.get("fault") else WHITE, 0.5, shade=False)
    _text(img, tof_txt, (w - 250, 16), tof_col, 0.5, shade=False)

    # filter lines
    y = 40
    mu, sig = info.get("mu"), info.get("sigma")
    if mu is not None and sig is not None:
        _text(img, f"EKF  x {mu[0]:.3f}  y {mu[1]:.3f} m  th {math.degrees(mu[2]):+.1f} deg   "
                   f"sx {sig[0]:.3f}  sy {sig[1]:.3f}", (6, y))
        y += 18
    odo = info.get("odo_mu")
    if odo is not None:
        _text(img, f"odo  x {odo[0]:.3f}  y {odo[1]:.3f} m  th {math.degrees(odo[2]):+.1f} deg",
              (6, y), GREY)
        y += 18
    nis = info.get("last_nis")
    _text(img, f"readings {info.get('n_readings', 0)} (accepted {info.get('n_accepted', 0)})"
               + (f"  NIS {nis:.2f}" if nis is not None and math.isfinite(nis) else ""), (6, y))

    # camera health (bottom line)
    parts = [f"cam {info.get('rx_fps', 0):.0f} fps", f"det {info.get('proc_fps', 0):.0f}/s"]
    if info.get("detect_ms") is not None:
        parts.append(f"{info['detect_ms']:.0f} ms")
    if info.get("latency_ms") is not None:
        parts.append(f"delay {info['latency_ms']:.0f} ms")
    if info.get("view_fps") is not None:
        parts.append(f"view {info['view_fps']:.0f} fps")
    cv2.rectangle(img, (0, h - 22), (w, h), (0, 0, 0), -1)
    _text(img, "  ".join(parts) + "    q/Esc: abort", (6, h - 7), GREY, 0.42, shade=False)
    if info.get("frame_age") is not None and info["frame_age"] > 0.5:
        _text(img, f"CAMERA STALLED {info['frame_age']:.1f} s", (w // 2 - 120, h // 2), RED, 0.7, 2)
    return img


class LiveView:
    """The OpenCV window.  Every method must be called from the MAIN thread."""

    WINDOW = "phase4 live camera"

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last_seq = -1
        self._shown = deque(maxlen=30)
        self._placeholder = False

    def open(self) -> bool:
        if not self.enabled:
            return False
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            print("live camera window disabled: no display (e.g. an SSH session without -X)")
            self.enabled = False
            return False
        try:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)      # resizable by the user
            cv2.resizeWindow(self.WINDOW, 960, 540)
        except cv2.error as exc:
            print(f"live camera window unavailable ({exc}); the run continues without it")
            self.enabled = False
        return self.enabled

    def fps(self) -> Optional[float]:
        if len(self._shown) < 2 or self._shown[-1] <= self._shown[0]:
            return None
        return (len(self._shown) - 1) / (self._shown[-1] - self._shown[0])

    def show(self, seq: int, frame: Optional[np.ndarray], info) -> int:
        """Draw the newest frame if it is new; always service the GUI.  Returns the key (-1).

        ``info`` is the overlay data, or a function returning it: it is only evaluated when a new
        frame is actually drawn, so an idle refresh costs almost nothing.
        """
        if not self.enabled:
            return -1
        drew = False
        try:
            if frame is not None and seq != self._last_seq:
                self._last_seq = seq
                self._shown.append(time.monotonic())
                data = dict(info() if callable(info) else info)
                data["view_fps"] = self.fps()
                cv2.imshow(self.WINDOW, draw_overlay(frame, data))
                drew = True
            elif frame is None and not self._placeholder:
                self._placeholder = True
                blank = np.zeros((360, 640, 3), np.uint8)
                _text(blank, "waiting for camera images ...", (170, 180), WHITE, 0.6)
                cv2.imshow(self.WINDOW, blank)
        except cv2.error as exc:
            print(f"live camera window failed ({exc}); continuing without it")
            self.enabled = False
            return -1
        if not self.enabled:
            return -1
        # Also lets the GUI repaint.  When nothing new was drawn, wait a little longer: a tight
        # loop here would compete with the ROS and detection threads for Python's lock (GIL).
        key = cv2.waitKey(1 if drew else 8)
        return -1 if key < 0 else key & 0xFF

    def close(self):
        if self.enabled:
            try:
                cv2.destroyWindow(self.WINDOW)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self.enabled = False
