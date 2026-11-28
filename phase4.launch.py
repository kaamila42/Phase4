"""Phase 4 in ONE command: choose the mode and the run on the command line.

    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1          a moving run (r1 ... r10)
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1 truth:='3.21 0.11'
                                                                         tape-measured end of r1
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true     table + plots, all runs
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=2 run:=r1          optional investigation
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 static:=15       robot still: measure R

What a moving run does: starts the RoboMaster driver, waits for the sensors, checks the tag
view, counts down (motion.start_countdown_s), drives, stops when the ToF reads below the stop
distance, waits until the wheels are at rest, writes the files and exits.  When the Phase 4
process exits, this launch shuts everything down (driver included), so each run is one command
and nothing has to be typed.  q/Esc in the camera window or Ctrl-C stops the robot at any time.

Only moving and static runs need the robot; truth, report and mode 2 work offline and do not
start the driver.  Arguments:
    mode          1 = required work, 2 = optional investigation
    run           r1 ... r10
    truth         'X Y' or 'X Y HEADING_DEG' (metres, degrees) for the given run
    report        true -> build the results report from all recorded runs
    static        SECONDS -> stationary recording (no motion), for R
    gain          Kalman-gain component plotted in mode 2 (x, y, theta, v, omega)
    view          false -> no camera window
    start_driver  false -> the driver is already running elsewhere (never run two)
"""
import os
import re
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

RUN_RE = re.compile(r"^[rR]([1-9][0-9]?)$")


def _plan(context):
    """Turn the launch arguments into the Phase 4 command (and the driver, if needed)."""
    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    def flag(name):
        return arg(name).lower() in ("true", "1", "yes")

    mode, run, truth, static, gain = arg("mode"), arg("run"), arg("truth"), arg("static"), arg("gain")
    if mode not in ("1", "2"):
        raise RuntimeError(f"mode must be 1 or 2 (got {mode!r})")
    if run and not RUN_RE.match(run):
        raise RuntimeError(f"run must be r1 ... r10 (got {run!r})")

    cmd = [arg("python"), "-u", "-m", "rm_phase4_ekf", mode]
    needs_robot = False
    if mode == "1":
        if flag("report"):
            cmd += ["--report"]
        elif truth:
            if not run:
                raise RuntimeError("truth:= needs run:= (which run was measured)")
            values = truth.replace(",", " ").split()
            if len(values) not in (2, 3):
                raise RuntimeError(f"truth must be 'X Y' or 'X Y HEADING_DEG' (got {truth!r})")
            cmd += [run, "--set-truth", *values]
        elif static:
            cmd += ["--static", static]
            needs_robot = True
        elif run:
            cmd += [run]                                 # a run label means a MOVING run
            needs_robot = True
        else:
            raise RuntimeError("mode:=1 needs run:=rN (moving run), truth:=, report:=true or static:=")
    else:
        cmd += ([run] if run else []) + ["--gain-component", gain or "x"]
    if not flag("view"):
        cmd += ["--no-view"]

    phase4 = ExecuteProcess(cmd=cmd, name="phase4", output="screen", emulate_tty=True)
    actions = []
    if needs_robot and flag("start_driver"):
        driver = os.path.join(get_package_share_directory("rm_phase4_ekf"), "launch",
                              "phase4_driver.launch.py")
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(driver)))
    actions += [
        phase4,
        # when the Phase 4 process ends (ToF stop settled, report written, ...) end the launch,
        # which also stops the driver: one command = one run
        RegisterEventHandler(OnProcessExit(
            target_action=phase4,
            on_exit=[EmitEvent(event=Shutdown(reason="phase4 finished"))])),
    ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="1", description="1 = required, 2 = optional"),
        DeclareLaunchArgument("run", default_value="", description="r1 ... r10"),
        DeclareLaunchArgument("truth", default_value="", description="'X Y [HEADING_DEG]' of run"),
        DeclareLaunchArgument("report", default_value="false", description="true: build report"),
        DeclareLaunchArgument("static", default_value="", description="SECONDS: still recording"),
        DeclareLaunchArgument("gain", default_value="x", description="mode 2 gain component"),
        DeclareLaunchArgument("view", default_value="true", description="camera window"),
        DeclareLaunchArgument("start_driver", default_value="true",
                              description="false if the driver already runs elsewhere"),
        DeclareLaunchArgument("python", default_value=sys.executable,
                              description="interpreter for the Phase 4 process (same as ros2 run)"),
        OpaqueFunction(function=_plan),
    ])
