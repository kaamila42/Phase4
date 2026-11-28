"""Camera side: load the calibration, find the AprilTag, turn it into a bearing.

Calibration
-----------
The intrinsics come from ``config/camera_calibration.yaml``, an exact copy of the Phase 3
calibration (640x360, fx = 315.091, fy = 315.364, cx = 317.518, cy = 180.345, plumb-bob
distortion).  Phase 3's detector steered with ``atan2(width/2 - u, fx)``, i.e. it assumed the
optical centre is the image centre (320 px).  Here the calibrated principal point cx is used
and the corner is undistorted first, so the bearing is the true angle of the tag ray.

Bearing convention (identical to Lecture 13C and to ``ekf.bearing_model``)
--------------------------------------------------------------------
    bearing > 0 : tag LEFT of the robot's nose,    bearing < 0 : tag RIGHT of the nose.
In the camera optical frame x points right, so  bearing = atan2(-x_n, 1)  with
(x_n, y_n) the undistorted normalised image coordinates of the tag centre.

Only the horizontal angle is used.  Vertical offset (tag height vs. camera height) does not
change the horizontal bearing for a level camera; a pitched camera would add a small error
that belongs to R.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

FAMILIES = {"tag16h5": "DICT_APRILTAG_16h5", "tag25h9": "DICT_APRILTAG_25h9",
            "tag36h10": "DICT_APRILTAG_36h10", "tag36h11": "DICT_APRILTAG_36h11"}


@dataclass
class Calibration:
    K: np.ndarray            # 3x3 camera matrix
    dist: np.ndarray         # distortion coefficients (k1 k2 p1 p2 k3)
    width: int
    height: int

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])


def load_calibration(path) -> Calibration:
    """Read a ROS camera-calibration YAML (as written by camera_calibration / used by the driver)."""
    with open(Path(path).expanduser()) as stream:
        d = yaml.safe_load(stream)
    K = np.array(d["camera_matrix"]["data"], dtype=float).reshape(3, 3)
    dist = np.array(d["distortion_coefficients"]["data"], dtype=float)
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.isfinite(K).all():
        raise ValueError(f"invalid camera matrix in {path}")
    return Calibration(K, dist, int(d["image_width"]), int(d["image_height"]))


@dataclass
class TagObservation:
    bearing: float           # rad, left positive, in the robot frame (yaw offset applied)
    center_px: np.ndarray    # (u, v) tag centre in the image
    width_px: float          # horizontal extent of the tag, a proxy for range / reliability
    corners: Optional[np.ndarray] = None   # 4x2 image corners, for drawing in the live window


def quad_center(corners: np.ndarray) -> np.ndarray:
    """Image of the tag's true centre = intersection of the quad's two diagonals.

    For a tag seen obliquely, the plain mean of the four corners is biased; the diagonal
    intersection is the projection of the centre of the square.  Falls back to the mean if
    the diagonals are (numerically) parallel.
    """
    c0, c1, c2, c3 = corners.astype(float)
    d1, d2 = c2 - c0, c3 - c1
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return corners.mean(axis=0)
    t, _ = np.linalg.solve(A, c1 - c0)
    return c0 + t * d1


def bearing_from_pixel(center_px, calib: Calibration, yaw_offset_rad: float = 0.0) -> float:
    """Horizontal bearing of an image point, left positive, after undistortion."""
    pts = np.array([[[float(center_px[0]), float(center_px[1])]]], dtype=np.float64)
    xn, _ = cv2.undistortPoints(pts, calib.K, calib.dist)[0, 0]
    return math.atan2(-xn, 1.0) + yaw_offset_rad


class TagBearingDetector:
    """OpenCV AprilTag detector returning the bearing of ONE target tag id."""

    def __init__(self, calib: Calibration, family: str = "tag36h11", tag_id: int = 3,
                 yaw_offset_rad: float = 0.0):
        if family not in FAMILIES:
            raise ValueError(f"unsupported AprilTag family {family!r}")
        self.calib, self.tag_id, self.yaw_offset = calib, int(tag_id), yaw_offset_rad
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILIES[family]))
        # The detector classes were renamed across OpenCV releases; support both (as Phase 3).
        params = (cv2.aruco.DetectorParameters_create()
                  if hasattr(cv2.aruco, "DetectorParameters_create")
                  else cv2.aruco.DetectorParameters())
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG   # sub-pixel corners
        self._dictionary, self._params = dictionary, params
        self._detector = (cv2.aruco.ArucoDetector(dictionary, params)
                          if hasattr(cv2.aruco, "ArucoDetector") else None)

    def _detect(self, gray):
        if self._detector is not None:
            return self._detector.detectMarkers(gray)[:2]
        return cv2.aruco.detectMarkers(gray, self._dictionary, parameters=self._params)[:2]

    def observe(self, frame: np.ndarray) -> Optional[TagObservation]:
        """Return the target tag's bearing, or None when it is not seen this frame."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for scale in (1.0, 2.0):                         # retry upscaled for small/far tags
            img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                       interpolation=cv2.INTER_CUBIC)
            polygons, ids = self._detect(img)
            if ids is None:
                continue
            for poly, ident in zip(polygons, ids.flatten()):
                if int(ident) != self.tag_id:
                    continue
                corners = poly.reshape(4, 2) / scale
                center = quad_center(corners)
                return TagObservation(
                    bearing=bearing_from_pixel(center, self.calib, self.yaw_offset),
                    center_px=center,
                    width_px=float(corners[:, 0].max() - corners[:, 0].min()),
                    corners=corners)
        return None
