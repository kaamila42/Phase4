"""Figures for the report: six per run (the Phase 3 set, adapted to the EKF) and the cross-run set.

Per run (``results/rN/plots/``), mirroring Phase 3's estimator_validation + five movement plots:
    estimator_validation.png  3x3: estimates with one-sigma bands, bearing z vs h, innovation
                              with +-2 sqrt(S), NIS, Kalman gains, sigma, ToF
    path.png                  path from above: EKF vs odometry alone, tag, camera readings
    position.png              x(t) and y(t), EKF vs odometry alone, measured end point
    heading.png               heading(t) with the EKF one-sigma band
    velocity.png              commanded vs odometry speed; wheel yaw rate raw vs as used
    corrections.png           EKF minus odometry alone: what the camera corrections added

Cross-run (``results/report/``):
    final_positions_scatter.png, trajectories.png, error_comparison.png, consistency.png,
    uncertainty_sawtooth_<run>.png

Colours (validated categorical palette, see the dataviz guidance used for this project):
EKF blue and odometry-alone orange (dashed) everywhere; state components x / y / heading in
aqua / violet / magenta; measured values in black.  Identity is never colour alone: every figure
also uses line style, markers and labels.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")                      # headless: never opens a window
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402

from .analysis import EKF_COLOR, ODO_COLOR, TRUTH_COLOR, mean_errors   # noqa: E402
from .params import Params                 # noqa: E402

INK, INK2, GRID, BAND = TRUTH_COLOR, "#666666", "#e6e6e6", "#f2f2f2"
EKF_BAND = "#cce3fd"                       # light step of the EKF blue ramp, for sigma bands
COMP = {"x": "#00b894", "y": "#6a4ce2", "theta": "#ee7fac"}   # component colours
ODO_DASH = (0, (5, 3))

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titlelocation": "left",
                     "legend.fontsize": 8.5, "legend.frameon": False})


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _times(row):
    """Common time base (s since the start) and the events of interest."""
    ekf = row["ekf"]
    t0 = float(ekf.t[0])
    ev = row["events"]
    out = {"t0": t0, "t": ekf.t - t0, "t_odo": row["odo"].t - t0}
    rd = ekf.readings
    out["t_read"] = np.array([r.t - t0 for r in rd])
    out["view"] = (out["t_read"].min(), out["t_read"].max()) if len(rd) else None
    stops = [e["t"] - t0 for e in ev if e["kind"] == "stop"]
    out["t_stop"] = stops[0] if stops else None
    return out


def _view_band(ax, tm, label=True):
    if tm["view"] is not None:
        ax.axvspan(*tm["view"], color=BAND, lw=0, label="tag in view" if label else None)


def _stop_line(ax, tm):
    if tm["t_stop"] is not None:
        ax.axvline(tm["t_stop"], color=INK2, lw=1, ls=":")


def _has(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


# --------------------------------------------------------------------------------------
# per-run figures
# --------------------------------------------------------------------------------------
def run_figures(row: dict, params: Params, out_dir: Path, suffix: str = "") -> List[Path]:
    name = row["trial"] + suffix
    return [fig_estimator_validation(row, params, out_dir / "estimator_validation.png", name),
            fig_path(row, params, out_dir / "path.png", name),
            fig_position(row, out_dir / "position.png", name),
            fig_heading(row, out_dir / "heading.png", name),
            fig_velocity(row, params, out_dir / "velocity.png", name),
            fig_corrections(row, out_dir / "corrections.png", name)]


def fig_estimator_validation(row, params, path, name):
    ekf, odo, tm = row["ekf"], row["odo"], _times(row)
    rd = ekf.readings
    fig, axs = plt.subplots(3, 3, figsize=(15, 10.5))
    fig.suptitle(f"{name}: prediction from odometry, correction from the camera bearing "
                 f"(tape / ToF are the only measurements, the EKF never sees them)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    t, to = tm["t"], tm["t_odo"]
    # row 0: the estimates with one-sigma bands
    for ax, i, label, scale, unit, truth in (
            (axs[0, 0], 0, "x", 1.0, "m", row["true_x"]),
            (axs[0, 1], 1, "y", 1.0, "m", row["true_y"]),
            (axs[0, 2], 2, "heading", 180 / math.pi, "deg", None)):
        _view_band(ax, tm, label=(i == 0))
        mu, sg = ekf.mu[:, i] * scale, ekf.sigma[:, i] * scale
        ax.fill_between(t, mu - sg, mu + sg, color=EKF_BAND, lw=0, label="EKF +-1 sigma")
        ax.plot(to, odo.mu[:, i] * scale, color=ODO_COLOR, lw=1.6, ls=ODO_DASH, label="odometry alone")
        ax.plot(t, mu, color=EKF_COLOR, lw=1.8, label="EKF")
        if _has(truth):
            ax.plot(t[-1], truth, "x", color=TRUTH_COLOR, ms=9, mew=2, label="measured end")
        _stop_line(ax, tm)
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_xlabel("time (s)")
        ax.set_title(f"{label}: odometry alone vs EKF")
        _style(ax)
    axs[0, 0].legend(loc="upper left")
    if rd:
        idx = np.array([r.index for r in rd])
        z = np.array([r.z for r in rd]); h = np.array([r.h for r in rd])
        e = np.array([r.innovation for r in rd]); S = np.array([r.S for r in rd])
        nis = np.array([r.nis for r in rd]); K = np.array([r.K for r in rd])
        acc = np.array([r.accepted for r in rd])
        ax = axs[1, 0]
        ax.plot(tm["t_read"], h, "-", color=EKF_COLOR, lw=1.4, label="h: EKF prediction")
        ax.plot(tm["t_read"], z, "o", color=TRUTH_COLOR, ms=3.5, label="z: camera bearing")
        ax.set_xlabel("time (s)"); ax.set_ylabel("bearing to tag (rad)")
        ax.set_title("bearing: measured z vs predicted h(mu)"); ax.legend(); _style(ax)
        ax = axs[1, 1]
        ax.fill_between(idx, -2 * np.sqrt(S), 2 * np.sqrt(S), color=EKF_BAND, lw=0,
                        label="+-2 sqrt(S)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.plot(idx[acc], e[acc], "o", color=EKF_COLOR, ms=3.5, label="innovation e = z - h")
        if (~acc).any():
            ax.plot(idx[~acc], e[~acc], "x", color=INK, ms=6, label="rejected by gate")
        ax.set_xlabel("reading number"); ax.set_ylabel("innovation (rad)")
        ax.set_title("innovation vs its expected spread"); ax.legend(); _style(ax)
        ax = axs[1, 2]
        ax.plot(idx, nis, "o-", color=EKF_COLOR, ms=3, lw=0.8, label="NIS = e^2 / S")
        ax.axhline(1.0, color=INK2, ls=":", lw=1, label="expected mean = 1")
        if params.filter.gate_nis is not None:
            ax.axhline(params.filter.gate_nis, color=INK2, ls="--", lw=1,
                       label=f"gate = {params.filter.gate_nis}")
        ax.set_xlabel("reading number"); ax.set_ylabel("NIS")
        ax.set_title(f"consistency per reading (mean NIS {np.mean(nis[acc]):.3f})")
        ax.legend(); _style(ax)
        ax = axs[2, 0]
        for j, comp, mk in ((0, "x", "o"), (1, "y", "s"), (2, "theta", "^")):
            ax.plot(idx, K[:, j], marker=mk, ms=3, lw=1, color=COMP[comp], label=f"K[{comp}]")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("reading number"); ax.set_ylabel("gain (state units per rad)")
        ax.set_title("Kalman gain per reading (13A.4)"); ax.legend(); _style(ax)
    else:
        for ax in (axs[1, 0], axs[1, 1], axs[1, 2], axs[2, 0]):
            ax.text(0.5, 0.5, "no camera readings", ha="center", transform=ax.transAxes)
    ax = axs[2, 1]
    _view_band(ax, tm, label=False)
    ax.plot(t, 100 * ekf.sigma[:, 0], color=COMP["x"], lw=1.6, ls=(0, (1.5, 2)), label="sigma x")
    ax.plot(t, 100 * ekf.sigma[:, 1], color=COMP["y"], lw=1.8, label="sigma y")
    _stop_line(ax, tm)
    ax.set_xlabel("time (s)"); ax.set_ylabel("EKF one-sigma (cm)")
    ax.set_title("uncertainty: grows in prediction, drops at readings"); ax.legend(); _style(ax)
    ax = axs[2, 2]
    tof = [(e["t"] - tm["t0"], e["tof"]) for e in row["events"] if e["kind"] == "tof" and "tof" in e]
    if tof:
        tt, rr = np.array(tof).T
        ax.plot(tt, rr, color=TRUTH_COLOR, lw=1.4, label="ToF range")
    ax.axhline(params.stop.stop_distance_m, color=INK2, ls="--", lw=1,
               label=f"stop distance {params.stop.stop_distance_m:.2f} m")
    _stop_line(ax, tm)
    ax.set_xlabel("time (s)"); ax.set_ylabel("range to end box (m)")
    ax.set_title("ToF: stop trigger (not used by the EKF)"); ax.legend(); _style(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, path)


def _path_axes(ax, row, params, label_end=True):
    ekf, odo = row["ekf"], row["odo"]
    ex = params.experiment
    ax.axhline(0, color=GRID, lw=1)
    ax.plot(odo.mu[:, 0], odo.mu[:, 1], color=ODO_COLOR, lw=1.8, ls=ODO_DASH, label="odometry alone")
    ax.plot(ekf.mu[:, 0], ekf.mu[:, 1], color=EKF_COLOR, lw=1.8, label="EKF")
    if ekf.readings:
        k = [i for i, kind in enumerate(ekf.kinds) if kind == "bearing"]
        ax.plot(ekf.mu[k, 0], ekf.mu[k, 1], "o", ms=3.5, color=EKF_COLOR, mec="white", mew=0.8,
                label="camera correction")
    ax.plot(*ex.tag_xy_m, "s", ms=9, color=INK, label="tag")
    ax.plot(*ex.start_xy_m, "^", ms=8, color=INK2, label="start")
    if ex.barrier_x_m is not None:
        ax.axvline(ex.barrier_x_m, color=INK2, lw=1.2, ls=":", label="end box face")
    if _has(row["true_x"]) and _has(row["true_y"]):
        ax.plot(row["true_x"], row["true_y"], "x", ms=10, mew=2, color=TRUTH_COLOR,
                label=f"measured end (x from {row['x_source']})" if label_end else None)
    ax.set_xlabel("x along the tape (m)"); ax.set_ylabel("y left of the tape (m)")


def fig_path(row, params, path, name):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    _path_axes(ax, row, params)
    ax.set_title(f"{name}: path from above (y stretched to show the drift)")
    ax.legend(loc="upper left", ncol=2)
    _style(ax)
    return _save(fig, path)


def fig_position(row, path, name):
    ekf, odo, tm = row["ekf"], row["odo"], _times(row)
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    for ax, i, label, truth in ((axs[0], 0, "x (m)", row["true_x"]), (axs[1], 1, "y (m)", row["true_y"])):
        _view_band(ax, tm, label=(i == 0))
        ax.plot(tm["t_odo"], odo.mu[:, i], color=ODO_COLOR, lw=1.6, ls=ODO_DASH, label="odometry alone")
        ax.plot(tm["t"], ekf.mu[:, i], color=EKF_COLOR, lw=1.8, label="EKF")
        if _has(truth):
            ax.plot(tm["t"][-1], truth, "x", color=TRUTH_COLOR, ms=9, mew=2, label="measured end")
        _stop_line(ax, tm)
        ax.set_ylabel(label); _style(ax)
    axs[0].legend(loc="upper left")
    axs[1].set_xlabel("time (s)")
    axs[0].set_title(f"{name}: position over time")
    return _save(fig, path)


def fig_heading(row, path, name):
    ekf, odo, tm = row["ekf"], row["odo"], _times(row)
    d = 180 / math.pi
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _view_band(ax, tm)
    ax.fill_between(tm["t"], d * (ekf.mu[:, 2] - ekf.sigma[:, 2]), d * (ekf.mu[:, 2] + ekf.sigma[:, 2]),
                    color=EKF_BAND, lw=0, label="EKF +-1 sigma")
    ax.plot(tm["t_odo"], d * odo.mu[:, 2], color=ODO_COLOR, lw=1.6, ls=ODO_DASH, label="odometry alone")
    ax.plot(tm["t"], d * ekf.mu[:, 2], color=EKF_COLOR, lw=1.8, label="EKF")
    ax.axhline(0, color=GRID, lw=1)
    _stop_line(ax, tm)
    ax.set_xlabel("time (s)"); ax.set_ylabel("heading (deg)")
    ax.set_title(f"{name}: heading - the bearings correct it while the tag is in view")
    ax.legend(loc="lower left", ncol=4); _style(ax)
    return _save(fig, path)


def fig_velocity(row, params, path, name):
    tm, ev = _times(row), row["events"]
    t0 = tm["t0"]
    od = [(e["t"] - t0, e["v_odo"], e["w_odo"]) for e in ev if e["kind"] == "odom"]
    cmd = [(e["t"] - t0, e.get("cmd_v", 0.0)) for e in ev if e["kind"] == "cmd"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    if od:
        to, v, w = np.array(od).T
        axs[0].plot(to, v, color=ODO_COLOR, lw=1.2, label="odometry (wheels)")
        bias = params.filter.odometry_yaw_bias_radps
        axs[1].plot(to, w, color=ODO_COLOR, lw=1.0, label="odometry, raw")
        axs[1].plot(to, w - bias, color=EKF_COLOR, lw=1.0,
                    label=f"as used by the filter (offset {bias:+.3f} rad/s removed)")
    if cmd:
        tc, vc = np.array(cmd).T
        end = tm["t_stop"] if tm["t_stop"] is not None else tc[-1]
        tc = np.append(tc, [end, end]); vc = np.append(vc, [vc[-1], 0.0])
        axs[0].step(tc, vc, where="post", color=INK2, lw=1.4, ls="--", label="commanded")
    axs[1].axhline(0, color=GRID, lw=1)
    axs[1].plot([], [], " ", label="commanded yaw rate: 0")
    for ax in axs:
        _stop_line(ax, tm); _style(ax); ax.legend(loc="upper right")
    axs[0].set_ylabel("forward speed (m/s)"); axs[1].set_ylabel("yaw rate (rad/s)")
    axs[1].set_xlabel("time (s)")
    axs[0].set_title(f"{name}: commanded vs measured motion (the prediction inputs)")
    return _save(fig, path)


def fig_corrections(row, path, name):
    ekf, odo, tm = row["ekf"], row["odo"], _times(row)
    # odometry-alone estimate at the EKF step times (it has no bearing steps of its own)
    k = np.clip(np.searchsorted(odo.t, ekf.t, side="right") - 1, 0, len(odo.t) - 1)
    diff = ekf.mu[:, :3] - odo.mu[k, :3]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True)
    for ax, i, label, scale, comp in ((axs[0], 0, "x (cm)", 100, "x"), (axs[1], 1, "y (cm)", 100, "y"),
                                      (axs[2], 2, "heading (deg)", 180 / math.pi, "theta")):
        _view_band(ax, tm, label=(i == 0))
        ax.axhline(0, color=GRID, lw=1)
        ax.plot(tm["t"], scale * diff[:, i], color=COMP[comp], lw=1.6, label=f"EKF - odometry, {comp}")
        _stop_line(ax, tm)
        ax.set_ylabel(label); _style(ax); ax.legend(loc="upper left")
    axs[2].set_xlabel("time (s)")
    axs[0].set_title(f"{name}: what the camera corrections added (EKF minus odometry alone)")
    return _save(fig, path)


# --------------------------------------------------------------------------------------
# cross-run figures
# --------------------------------------------------------------------------------------
def report_figures(rows: List[dict], params: Params, out_dir: Path, suffix: str = "") -> List[Path]:
    figs = [fig_final_scatter(rows, params, out_dir / "final_positions_scatter.png", suffix),
            fig_trajectories(rows, params, out_dir / "trajectories.png", suffix),
            fig_error_comparison(rows, out_dir / "error_comparison.png", suffix),
            fig_consistency(rows, out_dir / "consistency.png", suffix)]
    if rows:
        figs.append(fig_sawtooth(rows[0], params, out_dir / f"uncertainty_sawtooth_{rows[0]['trial']}.png",
                                 rows[0]["trial"] + suffix))
    return [f for f in figs if f is not None]


def fig_final_scatter(rows, params, path, suffix=""):
    """Final position of every run: measured, EKF and odometry alone, joined per run."""
    fig, ax = plt.subplots(figsize=(9, 6.2))
    src = sorted({r["x_source"] for r in rows if r["x_source"]})
    groups = {}                                       # runs sharing one measured point
    for r in rows:
        tx, ty = r["true_x"], r["true_y"]
        if _has(tx) and _has(ty):
            for ex_, ey_ in ((r["ekf_x"], r["ekf_y"]), (r["odo_x"], r["odo_y"])):
                ax.plot([tx, ex_], [ty, ey_], color=GRID, lw=1, zorder=1)
            groups.setdefault((round(tx, 3), round(ty, 3)), []).append(r["trial"])
    last_left = None                                  # y of the last label put on the left
    for (tx, ty), names in sorted(groups.items(), key=lambda g: g[0][1]):
        # label on the left; on the right if it would touch the previous left label
        right = last_left is not None and abs(ty - last_left) < 0.012
        ax.annotate(", ".join(sorted(names, key=lambda n: int(n[1:]) if n[1:].isdigit() else 0)),
                    (tx, ty), (8, 0) if right else (-8, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=8.5, color=INK2,
                    zorder=6)
        if not right:
            last_left = ty
    ax.scatter([r["odo_x"] for r in rows], [r["odo_y"] for r in rows], marker="s", s=46,
               color=ODO_COLOR, edgecolor="white", lw=1, zorder=3, label="odometry alone")
    ax.scatter([r["ekf_x"] for r in rows], [r["ekf_y"] for r in rows], marker="o", s=52,
               color=EKF_COLOR, edgecolor="white", lw=1, zorder=4, label="EKF")
    have = [r for r in rows if _has(r["true_x"]) and _has(r["true_y"])]
    if have:
        ax.scatter([r["true_x"] for r in have], [r["true_y"] for r in have], marker="X", s=70,
                   color=TRUTH_COLOR, zorder=5,
                   label="measured (y: tape" + (f", x: {'/'.join(src)}" if src else "") + ")")
    ex = params.experiment
    if ex.barrier_x_m is not None:
        ax.axvline(ex.barrier_x_m, color=INK2, lw=1.2, ls=":")
        ax.annotate("end box face", (ex.barrier_x_m, ax.get_ylim()[1]), (-4, -12),
                    textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
    ax.axhline(0, color=GRID, lw=1)
    m = mean_errors(rows)
    ax.set_title(f"Final positions of all runs{suffix}  (front guard; mean |y error| EKF "
                 f"{m['ekf_y']:.3f} m, odometry {m['odo_y']:.3f} m)")
    ax.set_xlabel("x along the tape (m)"); ax.set_ylabel("y left of the tape (m)")
    ax.legend(loc="upper left"); _style(ax)
    return _save(fig, path)


def fig_trajectories(rows, params, path, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, r in enumerate(rows):
        first = i == 0
        ax.plot(r["odo"].mu[:, 0], r["odo"].mu[:, 1], color=ODO_COLOR, lw=1.1, ls=ODO_DASH, alpha=0.8,
                label="odometry alone" if first else None)
        ax.plot(r["ekf"].mu[:, 0], r["ekf"].mu[:, 1], color=EKF_COLOR, lw=1.3, alpha=0.9,
                label="EKF" if first else None)
        if _has(r["true_x"]) and _has(r["true_y"]):
            ax.plot(r["true_x"], r["true_y"], "x", ms=8, mew=1.8, color=TRUTH_COLOR,
                    label="measured end" if first else None)
    ex = params.experiment
    ax.plot(*ex.tag_xy_m, "s", ms=9, color=INK, label="tag")
    ax.plot(*ex.start_xy_m, "^", ms=8, color=INK2, label="start")
    if ex.barrier_x_m is not None:
        ax.axvline(ex.barrier_x_m, color=INK2, lw=1.2, ls=":", label="end box face")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("x along the tape (m)"); ax.set_ylabel("y left of the tape (m)")
    ax.set_title(f"Estimated trajectories of all {len(rows)} runs{suffix} (y stretched)")
    ax.legend(loc="lower left", ncol=3); _style(ax)
    return _save(fig, path)


def fig_error_comparison(rows, path, suffix=""):
    names = [r["trial"] for r in rows]
    idx = np.arange(len(rows))
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    m = mean_errors(rows)
    for ax, key, label, src in ((axs[0], "y", "y error (m)", "tape"),
                                (axs[1], "x", "x error (m)", "/".join(sorted({r["x_source"] for r in rows
                                                                               if r["x_source"]})) or "n/a")):
        e_ekf = [r["e" + key] for r in rows]
        e_odo = [r["e" + key + "_odo"] for r in rows]
        ax.bar(idx - 0.2, e_odo, 0.38, color=ODO_COLOR, label="odometry alone", edgecolor="white")
        ax.bar(idx + 0.2, e_ekf, 0.38, color=EKF_COLOR, label="EKF", edgecolor="white")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(label)
        ax.set_title(f"final {key} error, estimate minus measurement ({src}); mean |error| "
                     f"EKF {m['ekf_' + key]:.3f} m, odometry {m['odo_' + key]:.3f} m")
        ax.legend(loc="upper right"); _style(ax)
    axs[1].set_xticks(idx); axs[1].set_xticklabels(names); axs[1].set_xlabel("run")
    fig.suptitle(f"Final error per run{suffix}", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, path)


def fig_consistency(rows, path, suffix=""):
    """|error| / sigma of the EKF per run and coordinate, against the 1 and 2 sigma lines."""
    names = [r["trial"] for r in rows]
    idx = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for key, mk, off in (("x", "o", -0.12), ("y", "s", 0.12)):
        q = [abs(r["e" + key]) / r["sigma_" + key] if _has(r["e" + key]) else np.nan for r in rows]
        ax.plot(idx + off, q, mk, ms=7, color=COMP[key], label=f"|error {key}| / sigma {key}")
    for lvl, ls in ((1, ":"), (2, "--")):
        ax.axhline(lvl, color=INK2, lw=1, ls=ls)
        ax.annotate(f"{lvl} sigma", (idx[-1] + 0.4, lvl), va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(idx); ax.set_xticklabels(names); ax.set_xlabel("run")
    ax.set_ylabel("|error| / sigma")
    ax.set_xlim(-0.6, len(rows) - 0.1)
    ax.set_title(f"Is the EKF's reported uncertainty consistent with its errors?{suffix}")
    ax.legend(loc="upper left"); _style(ax)
    return _save(fig, path)


def fig_sawtooth(row, params, path, name):
    ekf, odo, tm = row["ekf"], row["odo"], _times(row)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.4))
    _view_band(a, tm)
    a.plot(tm["t"], 100 * ekf.sigma[:, 0], color=COMP["x"], lw=1.6, ls=(0, (1.5, 2)), label="EKF sigma x")
    a.plot(tm["t"], 100 * ekf.sigma[:, 1], color=COMP["y"], lw=1.8, label="EKF sigma y")
    a.plot(tm["t_odo"], 100 * odo.sigma[:, 1], color=ODO_COLOR, lw=1.4, ls=ODO_DASH,
           label="sigma y without camera")
    _stop_line(a, tm)
    a.set_xlabel("time (s)"); a.set_ylabel("one-sigma (cm)")
    a.set_title(f"{name}: uncertainty grows in prediction and drops at each reading")
    a.legend(loc="upper left"); _style(a)
    rd = ekf.readings
    if rd:
        b.plot([r.index for r in rd], [r.nis for r in rd], "o-", ms=3, lw=0.8, color=EKF_COLOR,
               label="NIS = e^2 / S")
    b.axhline(1.0, color=INK2, ls=":", lw=1, label="expected mean = 1 (one bearing)")
    if params.filter.gate_nis is not None:
        b.axhline(params.filter.gate_nis, color=INK2, ls="--", lw=1, label=f"gate {params.filter.gate_nis}")
    b.set_xlabel("reading number"); b.set_ylabel("NIS")
    b.legend(loc="upper right"); _style(b)
    fig.tight_layout()
    return _save(fig, path)
