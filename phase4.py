"""Phase 4 launcher.  One entry point, two modes:

    phase4 1      REQUIRED WORK    run one live trial (robot + ROS 2), or build the results
                                   table and plots from the recorded trials (--report)
    phase4 2      OPTIONAL WORK    replay ONE recorded trial with the full EKF and with
                                   covariance propagation omitted; plot a Kalman gain component

The usual way (one command per run; it starts the driver, runs, stops on the ToF and exits):
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1        ... run:=r10
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 run:=r1 truth:='3.21 0.11'
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=1 report:=true
    ros2 launch rm_phase4_ekf phase4.launch.py mode:=2 run:=r1

Direct ways to start it (identical arguments; the driver must already be running):
    ros2 run rm_phase4_ekf phase4 1 [options]
    python3 -m rm_phase4_ekf 1 [options]          (e.g. ~/rm_venv/bin/python3 -m rm_phase4_ekf 1)

The experiment is interactive (Enter to start, tape measurement typed in), and ``ros2 launch``
does not forward keyboard input, so the driver is started separately in another terminal:
    ros2 launch rm_phase4_ekf phase4_driver.launch.py

Typical session
---------------
    1. phase4 1 --static 15                 record a stationary tag view -> measure bearing noise (R)
    2. phase4 1 r1                          run 1: robot DRIVES, stops on the ToF, asks for the
       phase4 1 r2  ...  phase4 1 r10       tape measurement.  Same start every run.  Re-running a
                                            label redoes it (old attempt kept in results/superseded)
    3. phase4 1 r3 --set-truth X Y          tape-measured final position of run 3, if skipped
    4. phase4 1 --report                    table, mean errors, trajectories, consistency check
    5. phase4 2 r1 --gain-component x       optional investigation on run 1

Dry run without the robot (clearly marked SYNTHETIC, never mix with real results):
    phase4 1 --sim 8        and        phase4 2 --sim
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .params import load_params
from .trial_log import list_trials, new_trial_dir, read_json, run_label, write_json

BANNER_SIM = "SYNTHETIC DATA - dry run of the pipeline, NOT experimental results"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="phase4", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["1", "2"],
                   help="1 = required work (live trial / results report), 2 = optional investigation")
    p.add_argument("run", nargs="?", metavar="rN",
                   help="run label r1 ... r10 (put it right after the mode).  Mode 1: record a MOVING "
                        "run into results/rN (re-running a label keeps the old attempt in "
                        "results/superseded/); with --set-truth: that run.  Mode 2: that run.")
    p.add_argument("--config", help="parameter file (default: config/phase4_params.yaml)")
    p.add_argument("--results-dir", help="override output.results_dir from the parameter file")
    p.add_argument("--trial", help="trial folder (path or name) for --set-truth and mode 2; "
                                   "default: the most recent recorded trial")
    # mode 1 options
    p.add_argument("--report", action="store_true",
                   help="[1] build table, means, trajectories and plots from all recorded trials")
    p.add_argument("--static", type=float, metavar="SECONDS",
                   help="[1] record the tag for SECONDS with the robot at rest and estimate the bearing noise (R)")
    p.add_argument("--start", nargs="+", type=float, metavar=("X", "Y"),
                   help="[1] override the start pose X Y [heading_deg] for this run only, e.g. a "
                        "second --static check with the robot placed further along the path")
    p.add_argument("--no-view", action="store_true",
                   help="[1] do not open the live camera window (e.g. over SSH)")
    p.add_argument("--enable-motion", action="store_true",
                   help="[1] allow the robot to drive (default: observation only)")
    p.add_argument("--set-truth", nargs="+", type=float, metavar=("X", "Y"),
                   help="[1] store the tape-measured final position X Y [heading_deg] of --trial")
    # simulator
    p.add_argument("--sim", nargs="?", type=int, const=8, metavar="N",
                   help="[1,2] use N synthetic trials (default 8) instead of the robot")
    p.add_argument("--seed", type=int, default=1, help="[sim] random seed")
    # mode 2 options
    p.add_argument("--gain-component", default="x", choices=["x", "y", "theta", "v", "omega"],
                   help="[2] Kalman gain component to plot (default x)")
    p.add_argument("--keep-gate", action="store_true",
                   help="[2] keep the NIS gate (default: disabled so propagation is the only difference)")
    return p


def _resolve_trial(arg, params, synthetic=False):
    """Trial folder from --trial (path or name) or the newest recorded one."""
    if arg:
        for cand in (Path(arg).expanduser(), params.results_dir / arg,
                     params.results_dir / "synthetic" / arg):
            if (cand / "events.csv").exists():
                return cand
        raise SystemExit(f"trial {arg!r} not found (no events.csv)")
    trials = list_trials(params.results_dir / "synthetic" if synthetic else params.results_dir,
                         synthetic)
    if not trials:
        raise SystemExit("no recorded trials found; run mode 1 first (or use --sim for a dry run)")
    # most recently RECORDED (r3 re-run after r10 counts as the latest), not the highest label
    return max(trials, key=lambda p: (p / "events.csv").stat().st_mtime)


def _make_sim_trials(params, n, seed):
    from .simulate import write_sim_trial
    synth_dir = params.results_dir / "synthetic"
    return [write_sim_trial(params, synth_dir, seed + i) for i in range(n)]


def run_required(args, params) -> int:
    from .analysis import build_report

    if args.set_truth:                                   # store ground truth for a trial
        vals = args.set_truth
        if len(vals) not in (2, 3):
            raise SystemExit("--set-truth needs X Y [heading_deg]")
        trial = _resolve_trial(args.trial, params)
        truth = {"x": vals[0], "y": vals[1], "source": "tape measurement"}
        if len(vals) == 3:
            truth["theta_deg"] = vals[2]
        write_json(trial / "ground_truth.json", truth)
        print(f"ground truth stored for {trial.name}: x = {vals[0]:.3f} m, y = {vals[1]:.3f} m")
        return 0

    if args.sim is not None:                             # dry run of the whole mode-1 pipeline
        print(BANNER_SIM)
        dirs = _make_sim_trials(params, args.sim, args.seed)
        build_report(dirs, params, params.results_dir / "synthetic" / "report", synthetic=True)
        print(f"output: {params.results_dir / 'synthetic' / 'report'}")
        return 0

    if args.report:
        trials = list_trials(params.results_dir)
        if not trials:
            raise SystemExit(f"no trials in {params.results_dir}; run 'phase4 1' on the robot first")
        build_report(trials, params, params.results_dir / "report")
        print(f"output: {params.results_dir / 'report'}")
        return 0

    from .live_trial import run_live_trial               # imports ROS only when needed
    if args.run and args.static:
        print(f"note: --static never moves the robot; the label {args.run} is ignored")
    # A run label means a MOVING run (still refused unless experiment.setup_verified is true).
    return run_live_trial(params,
                          enable_motion=args.enable_motion or params.motion.enable_motion
                          or bool(args.run),
                          static_seconds=args.static,
                          show_feed=params.camera.show_feed and not args.no_view,
                          run_label=None if args.static else args.run)


def run_optional(args, params) -> int:
    from .investigation import run_investigation

    if args.sim is not None:
        print(BANNER_SIM)
        trial = _make_sim_trials(params, 1, args.seed)[0]
        synthetic = True
    else:
        trial = _resolve_trial(args.trial, params)
        synthetic = False
    run_investigation(trial, params, component=args.gain_component,
                      keep_gate=args.keep_gate, synthetic=synthetic)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--ros-args" in argv:                    # added by ROS tooling; not ours
        argv = argv[:argv.index("--ros-args")]
    args = build_parser().parse_args(argv)
    if args.run:
        try:
            args.run = run_label(args.run)
        except ValueError as exc:
            raise SystemExit(str(exc))
        if not args.trial:                  # --set-truth and mode 2 act on that run
            args.trial = args.run
    params = load_params(args.config)
    if args.results_dir:
        params.output.results_dir = args.results_dir
    if args.start:
        if len(args.start) not in (2, 3):
            raise SystemExit("--start needs X Y [heading_deg]")
        params.experiment.start_xy_m = (args.start[0], args.start[1])
        if len(args.start) == 3:
            params.experiment.start_heading_deg = args.start[2]
        print(f"start pose overridden for this run: {params.experiment.start_xy_m}, "
              f"{params.experiment.start_heading_deg:.1f} deg")
    return run_required(args, params) if args.mode == "1" else run_optional(args, params)


if __name__ == "__main__":
    sys.exit(main())
