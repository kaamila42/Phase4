"""Experiment parameters, loaded from ``config/phase4_params.yaml``.

Everything an operator may need to change lives in the YAML file, never in the code.  The
dataclasses below give every value a type, a unit and a default, and ``load_params`` ignores
unknown keys so an old parameter file never crashes a newer release.

Only PyYAML is required, so this module (and everything that depends on it: the filter runner,
the replay, the analysis and the simulator) runs on any machine, with or without ROS.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Optional, Tuple

import yaml

from .ekf import FilterConfig


@dataclass
class ExperimentCfg:
    """Geometry of the experiment, all in ONE arena frame (metres, radians).

    The ground-truth tape measurement of the final position MUST be taken in this same frame.
    """
    setup_verified: bool = False                 # operator confirms tag + start were measured
    start_xy_m: Tuple[float, float] = (0.0, 0.0)  # robot reference point at the start
    start_heading_deg: float = 0.0               # 0 deg = along +x (the path direction)
    tag_id: int = 3
    tag_family: str = "tag36h11"
    tag_size_m: float = 0.15
    tag_xy_m: Tuple[float, float] = (2.0, 0.6)   # fixed tag, "provided to the filter"
    barrier_x_m: Optional[float] = 2.4           # end barrier the ToF sees (plots + simulator)
    tof_offset_x_m: float = 0.10                 # ToF sensor ahead of the reference point


@dataclass
class FilterParams:
    """Q, R, P0 and the gate.  See README 'Choosing Q and R' for how to defend each value."""
    speed_model: str = "odometry"
    start_sigma_xy_m: float = 0.03               # how well the robot was placed (x and y)
    start_sigma_heading_deg: float = 3.0         # how well the heading was set
    start_sigma_speed_mps: float = 0.05          # robot is at rest, speed nearly known
    start_sigma_omega_radps: float = 0.05
    process_density: Tuple[float, ...] = (1e-4, 1e-4, 1e-4, 2.5e-3, 1e-2)
    odometry_variance: Tuple[float, float] = (0.0025, 0.01)
    odometry_yaw_bias_radps: float = 0.0          # subtracted from the wheel yaw rate
    input_variance: Tuple[float, float] = (0.25, 1.0)
    bearing_sigma_rad: float = 0.02              # R = sigma^2 (bearing only)
    gate_nis: Optional[float] = 3.84             # None disables gating
    covariance_update: str = "short"
    max_dt_s: float = 0.25

    def to_filter_config(self) -> FilterConfig:
        return FilterConfig(speed_model=self.speed_model,
                            process_density=tuple(self.process_density),
                            odometry_variance=tuple(self.odometry_variance),
                            input_variance=tuple(self.input_variance),
                            covariance_update=self.covariance_update,
                            max_dt=self.max_dt_s)


@dataclass
class CameraCfg:
    calibration_file: str = "config/camera_calibration.yaml"   # copy of the Phase 3 file
    offset_xy_m: Tuple[float, float] = (0.0, 0.0)  # camera relative to the reference point
    yaw_offset_deg: float = 0.0                    # camera optical axis vs robot x axis
    min_interval_s: float = 0.08                   # same throttle as Phase 3 (<= 12.5 Hz)
    show_feed: bool = True                         # live camera window during robot runs


@dataclass
class MotionCfg:
    enable_motion: bool = False                    # observation-only unless explicitly enabled
    forward_speed_mps: float = 0.14                # Phase 3 forward speed
    ramp_accel_mps2: float = 0.20                  # gentle start, no wheel slip
    control_rate_hz: float = 20.0
    max_travel_m: float = 3.5                      # odometry travel limit (safety)
    max_duration_s: float = 40.0                   # wall-clock limit (safety)
    start_countdown_s: float = 3.0                 # pause before driving (no key press needed)
    odom_timeout_s: float = 0.3
    settle_s: float = 0.5
    settle_timeout_s: float = 3.0
    stationary_linear_mps: float = 0.005
    stationary_angular_radps: float = 0.03


@dataclass
class StopCfg:
    stop_distance_m: float = 0.20                  # stop when the ToF reads below this
    hard_stop_distance_m: float = 0.12             # emergency: one reading below this stops
    consecutive_readings: int = 2                  # debounce against a single bad sample
    tof_timeout_s: float = 0.5                     # no fresh ToF while moving -> fault


@dataclass
class TopicsCfg:
    wheel_topic: str = "joint_states_p"
    image_topic: str = "camera/image_color"
    tof_topic: str = "range_0"
    cmd_topic: str = "cmd_vel"


@dataclass
class OutputCfg:
    results_dir: str = "~/ros2_ws/src/phase4/results"


@dataclass
class Params:
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    filter: FilterParams = field(default_factory=FilterParams)
    camera: CameraCfg = field(default_factory=CameraCfg)
    motion: MotionCfg = field(default_factory=MotionCfg)
    stop: StopCfg = field(default_factory=StopCfg)
    topics: TopicsCfg = field(default_factory=TopicsCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    package_root: str = "."                        # used to resolve relative file names

    # -- derived quantities used all over the code --------------------------------------
    @property
    def start_pose(self):
        """(x0, y0, theta0) with theta0 in radians."""
        return (self.experiment.start_xy_m[0], self.experiment.start_xy_m[1],
                math.radians(self.experiment.start_heading_deg))

    @property
    def results_dir(self) -> Path:
        return Path(os.path.expanduser(self.output.results_dir))

    @property
    def calibration_path(self) -> Path:
        p = Path(os.path.expanduser(self.camera.calibration_file))
        return p if p.is_absolute() else Path(self.package_root) / p

    def snapshot(self) -> dict:
        """Plain-dict copy stored next to each trial so results stay reproducible."""
        d = asdict(self)
        d.pop("package_root", None)
        return d


def _section(cls, data):
    """Build a dataclass from a dict, ignoring unknown keys and converting lists to tuples."""
    data = data or {}
    names = {f.name for f in fields(cls)}
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in names}
    return cls(**kwargs)


def params_from_dict(data: dict, package_root: str = ".") -> Params:
    data = data or {}
    return Params(experiment=_section(ExperimentCfg, data.get("experiment")),
                  filter=_section(FilterParams, data.get("filter")),
                  camera=_section(CameraCfg, data.get("camera")),
                  motion=_section(MotionCfg, data.get("motion")),
                  stop=_section(StopCfg, data.get("stop")),
                  topics=_section(TopicsCfg, data.get("topics")),
                  output=_section(OutputCfg, data.get("output")),
                  package_root=package_root)


def default_config_path() -> Path:
    """Locate config/phase4_params.yaml.

    Search order:
      1. next to the package (source tree, or a ``colcon build --symlink-install`` workspace -
         the recommended mode, because edits to the YAML then take effect without rebuilding);
      2. the installed share directory of a regular ``colcon build``
         (<prefix>/share/rm_phase4_ekf/config).
    """
    source_tree = Path(__file__).resolve().parent.parent / "config" / "phase4_params.yaml"
    if source_tree.is_file():
        return source_tree
    try:                                                   # installed package: ask ament
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory("rm_phase4_ekf")) / "config" / "phase4_params.yaml"
        if installed.is_file():
            return installed
    except Exception:                                      # not a ROS environment
        pass
    return source_tree                                     # let the caller report the missing file


def load_params(path: Optional[str] = None) -> Params:
    """Load the YAML parameter file (default: ``config/phase4_params.yaml``)."""
    cfg_path = Path(path).expanduser() if path else default_config_path()
    with open(cfg_path, "r") as stream:
        data = yaml.safe_load(stream) or {}
    root = cfg_path.resolve().parent.parent          # <package>/config/x.yaml -> <package>
    return params_from_dict(data, package_root=str(root))
