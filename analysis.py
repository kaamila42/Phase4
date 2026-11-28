"""Mode 1 results: the per-trial table, mean errors, consistency check and every figure.

Everything here is computed by *replaying the raw events* of each trial through the same
``FilterRunner`` the robot used, so:
  * the table can be rebuilt after changing Q, R or a survey value without re-running the robot;
  * "odometry alone" and "EKF" come from the same data and the same prediction step; the only
    difference between them is the camera correction.

What the assignment asks for, and where it comes from
-----------------------------------------------------
  per trial   final position by odometry alone and by the EKF     -> ``evaluate_trial``
              position error of both against the independent measurement
              EKF final one-sigma uncertainty of x and y (sqrt of diag P)
  overall     mean position error of each method                  -> ``write_table``
              plotted trajectories and final positions            -> ``plots``
              each coordinate error compared with its sigma       -> ``consistency``

The reference ("true") final position of a trial
------------------------------------------------
``ground_truth.json`` in the trial folder.  y is the tape measurement (front-guard centre to the
tape line).  If no tape x was recorded, x is taken from the final ToF range to the end box:

    x_ref = barrier_x_m - ToF_final - tof_offset_x_m      (tof_offset_x_m: ToF ahead of the
                                                           reference point; negative if behind)

The ToF is independent of both estimates (neither the EKF nor odometry uses it), but it is a
robot sensor, not a tape measurement, so every table and plot labels such x values "ToF".
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .params import Params
from .runner import replay
from .trial_log import read_events, read_json

# Validated categorical palette (dataviz reference instance, light mode): EKF and odometry keep
# the same colour in every figure.  Measured values use the text ink, not a series colour.
EKF_COLOR, ODO_COLOR, TRUTH_COLOR = "#257de0", "#f47230", "#191919"


# --------------------------------------------------------------------------------------
# Loading and evaluating one trial
# --------------------------------------------------------------------------------------
class Trial:
    """One trial folder: raw events + optional metadata and ground truth."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.name = self.path.name
        self.events = read_events(self.path / "events.csv")
        self.meta = read_json(self.path / "metadata.json") or {}
        self.truth = read_json(self.path / "ground_truth.json")
        self.synthetic = bool(self.meta.get("synthetic", False))

    def final_tof(self) -> Optional[float]:
        """Median of the last three ToF readings (robot is at rest by then)."""
        vals = [e["tof"] for e in self.events if e["kind"] == "tof"]
        return float(np.median(vals[-3:])) if vals else None


def reference_position(trial: Trial, params: Params) -> Tuple[Optional[float], Optional[float], str]:
    """(x, y, source of x) of the measured final position, or None where not available."""
    truth = trial.truth or {}
    tx, ty = truth.get("x"), truth.get("y")
    source = truth.get("x_source", "tape") if tx is not None else ""
    if tx is None and ty is not None:                     # no tape x: use the ToF range
        tof, ex = trial.final_tof(), params.experiment
        if tof is not None and ex.barrier_x_m is not None:
            tx, source = ex.barrier_x_m - tof - ex.tof_offset_x_m, "ToF"
    return tx, ty, source


def evaluate_trial(trial: Trial, params: Params, gate="config") -> dict:
    """Replay one trial twice (EKF, odometry only) and compare with the reference position."""
    ekf = replay(trial.events, params, gate=gate)
    odo = replay(trial.events, params, use_camera=False)
    nan = math.nan
    row = {"trial": trial.name, "ekf": ekf, "odo": odo, "events": trial.events,
           "odo_x": odo.final_mu[0], "odo_y": odo.final_mu[1], "odo_th": odo.final_mu[2],
           "ekf_x": ekf.final_mu[0], "ekf_y": ekf.final_mu[1], "ekf_th": ekf.final_mu[2],
           "sigma_x": ekf.final_sigma[0], "sigma_y": ekf.final_sigma[1],
           "sigma_th": ekf.final_sigma[2],
           "n_readings": len(ekf.readings), "n_accepted": ekf.n_accepted,
           "mean_nis": ekf.mean_nis, "tof_final": trial.final_tof(),
           "true_x": nan, "true_y": nan, "x_source": "",
           "ex": nan, "ey": nan, "ex_odo": nan, "ey_odo": nan,
           "err_odo": nan, "err_ekf": nan}
    tof = row["tof_final"]
    row["tof_ok"] = (tof is not None) and tof < params.stop.stop_distance_m
    tx, ty, source = reference_position(trial, params)
    if ty is not None:
        row.update(true_y=ty, ey=row["ekf_y"] - ty, ey_odo=row["odo_y"] - ty)
    if tx is not None:
        row.update(true_x=tx, x_source=source, ex=row["ekf_x"] - tx, ex_odo=row["odo_x"] - tx)
    if tx is not None and ty is not None:
        row.update(err_ekf=math.hypot(row["ex"], row["ey"]),
                   err_odo=math.hypot(row["ex_odo"], row["ey_odo"]))
    return row


# --------------------------------------------------------------------------------------
# Table, means and consistency
# --------------------------------------------------------------------------------------
TABLE_COLUMNS = [("trial", "Run"), ("true_x", "Meas. x"), ("true_y", "Meas. y"),
                 ("ekf_x", "EKF x"), ("ekf_y", "EKF y"), ("odo_x", "Odo x"), ("odo_y", "Odo y"),
                 ("ex", "EKF err x"), ("ey", "EKF err y"),
                 ("ex_odo", "Odo err x"), ("ey_odo", "Odo err y"),
                 ("err_ekf", "EKF pos err"), ("err_odo", "Odo pos err"),
                 ("sigma_x", "EKF sigma x"), ("sigma_y", "EKF sigma y"),
                 ("tof_final", "ToF final"), ("n_readings", "Readings")]


def _fmt(v) -> str:
    """Three decimals (millimetre resolution in metres), 'n/a' for missing values."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.3f}"


def _mean_abs(rows, key):
    vals = [abs(r[key]) for r in rows if not math.isnan(r[key])]
    return (float(np.mean(vals)) if vals else math.nan), len(vals)


def mean_errors(rows: List[dict]) -> dict:
    """Mean error of each method: position (needs x and y) and each coordinate on its own."""
    out = {}
    out["ekf"], out["n"] = _mean_abs(rows, "err_ekf")
    out["odo"], _ = _mean_abs(rows, "err_odo")
    out["ekf_y"], out["n_y"] = _mean_abs(rows, "ey")
    out["odo_y"], _ = _mean_abs(rows, "ey_odo")
    out["ekf_x"], out["n_x"] = _mean_abs(rows, "ex")
    out["odo_x"], _ = _mean_abs(rows, "ex_odo")
    return out


def consistency(rows: List[dict]) -> dict:
    """Compare each coordinate error with its own one-sigma (assignment: 'discuss whether the
    reported uncertainty is consistent with the observed errors').

    If sigma were exact, |error| <= 1 sigma about 68 % of the time and <= 2 sigma about 95 %.
    With 8-10 trials only gross inconsistency can be detected, so this reports counts, not a
    verdict.
    """
    out = {}
    for axis in ("x", "y"):
        have = [r for r in rows if not math.isnan(r["e" + axis])]
        ratios = [abs(r["e" + axis]) / r["sigma_" + axis] for r in have]
        out[axis] = {"n": len(have), "ratios": ratios,
                     "within_1": sum(q <= 1.0 for q in ratios),
                     "within_2": sum(q <= 2.0 for q in ratios),
                     "rms_ratio": float(np.sqrt(np.mean(np.square(ratios)))) if ratios else math.nan}
    out["n"] = max(out["x"]["n"], out["y"]["n"])
    nis = [r["mean_nis"] for r in rows if not math.isnan(r["mean_nis"])]
    out["mean_nis"] = float(np.mean(nis)) if nis else math.nan
    return out


def write_table(rows: List[dict], out_dir: Path, banner: str = "") -> Path:
    """Write results_table.csv / .md and return the markdown path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m, cons = mean_errors(rows), consistency(rows)
    sources = sorted({r["x_source"] for r in rows if r["x_source"]})
    with open(out_dir / "results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([h for _, h in TABLE_COLUMNS] + ["x source", "|ex|/sigma_x", "|ey|/sigma_y",
                                                    "ToF<limit"])
        for r in rows:
            w.writerow([_fmt(r[k]) for k, _ in TABLE_COLUMNS]
                       + [r["x_source"] or "n/a",
                          _fmt(abs(r["ex"]) / r["sigma_x"]) if not math.isnan(r["ex"]) else "n/a",
                          _fmt(abs(r["ey"]) / r["sigma_y"]) if not math.isnan(r["ey"]) else "n/a",
                          "yes" if r["tof_ok"] else "NO"])
        w.writerow(["MEAN |error|"] + [""] * 6
                   + [_fmt(m["ekf_x"]), _fmt(m["ekf_y"]), _fmt(m["odo_x"]), _fmt(m["odo_y"]),
                      _fmt(m["ekf"]), _fmt(m["odo"])])
    lines = [f"**{banner}**", ""] if banner else []
    lines += ["| " + " | ".join(h for _, h in TABLE_COLUMNS) + " |",
              "|" + "---|" * len(TABLE_COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r[k]) for k, _ in TABLE_COLUMNS) + " |")
    lines.append("| **mean abs** | | | | | | | " + " | ".join(
        f"**{_fmt(m[k])}**" for k in ("ekf_x", "ekf_y", "odo_x", "odo_y", "ekf", "odo"))
        + " | | | | |")
    lines += ["", "Metres, arena frame (origin: front guard at the start; x along the tape "
                  "towards the end box; y to the left).  Errors are estimate minus measurement."]
    if sources:
        lines.append(f"Measured x source: {', '.join(sources)}"
                     + (" (final ToF range to the end box; independent of both estimates, but a "
                        "robot sensor, not a tape measurement)." if "ToF" in sources else "."))
    lines += ["", f"Mean |error| over {m['n_y']} run(s): y (tape) EKF {_fmt(m['ekf_y'])} m vs "
                  f"odometry {_fmt(m['odo_y'])} m; x EKF {_fmt(m['ekf_x'])} m vs odometry "
                  f"{_fmt(m['odo_x'])} m; position EKF {_fmt(m['ekf'])} m vs odometry "
                  f"{_fmt(m['odo'])} m.", ""]
    for axis in ("x", "y"):
        c = cons[axis]
        if c["n"]:
            lines.append(f"- {axis}: {c['within_1']}/{c['n']} runs within 1 sigma "
                         f"(about 68 % expected), {c['within_2']}/{c['n']} within 2 sigma "
                         f"(about 95 %); RMS of |error|/sigma = {_fmt(c['rms_ratio'])}.")
    lines.append(f"- Mean NIS over accepted readings = {_fmt(cons['mean_nis'])} "
                 "(about 1 expected for one bearing per reading).")
    lines.append("- With so few runs only a gross mismatch between error and sigma is visible.")
    md = out_dir / "results_table.md"
    md.write_text("\n".join(lines) + "\n")
    return md


# --------------------------------------------------------------------------------------
# Whole report
# --------------------------------------------------------------------------------------
def build_report(trial_dirs: List[Path], params: Params, out_dir: Path, synthetic: bool = False,
                 per_run_plots: bool = True) -> dict:
    """Evaluate every trial and write table + figures.  Returns a summary dict.

    Cross-run figures go to ``out_dir``; the six per-run figures (the Phase 3 set, adapted to
    the EKF) go to ``<trial>/plots/``.
    """
    from . import plots                                   # matplotlib only when plotting
    out_dir.mkdir(parents=True, exist_ok=True)
    banner = "SYNTHETIC DATA - dry run, NOT experimental results" if synthetic else ""
    suffix = "  [SYNTHETIC]" if synthetic else ""
    rows = [evaluate_trial(Trial(p), params) for p in trial_dirs]
    md = write_table(rows, out_dir, banner)
    figures = plots.report_figures(rows, params, out_dir, suffix)
    if per_run_plots:
        for p, r in zip(trial_dirs, rows):
            figures += plots.run_figures(r, params, Path(p) / "plots", suffix)
    summary = {"table": str(md), "means": mean_errors(rows), "consistency": consistency(rows),
               "n_trials": len(rows), "synthetic": synthetic,
               "figures": [str(f) for f in figures]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if banner:
        print(banner)
    print(md.read_text())
    if not synthetic and len(rows) < 8:
        print(f"NOTE: the assignment asks for 8-10 trials; {len(rows)} recorded so far.")
    return summary
