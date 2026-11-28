"""Mode 2 - optional investigation: what does covariance propagation do for the Kalman gain?

Assignment text: "Using the same recorded data from one trial, compare the complete EKF with a
version in which covariance propagation is omitted while measurement correction is retained.
Plot a specified Kalman gain component against the reading number for both cases, and explain
the observed differences."

Definition of the two cases (both replay the SAME events.csv of ONE trial):

    full EKF            P_bar = F P F^T + G Qu G^T + Q dt   at every prediction step (13B.3)
    no propagation      P_bar = P                           (the state still moves with the
                                                             motion model; only P is frozen
                                                             between readings)

In both cases the correction is kept:  K = P_bar H^T S^-1 (13A.4),  P = P_bar - K H P_bar (13A.5).

The NIS gate is switched OFF for this comparison (override with ``--keep-gate``) so that the
single difference between the two runs is the covariance propagation.  With the gate on, the
collapsing covariance of the no-propagation case would start rejecting readings, which is a
second, different effect.

What is guaranteed, and what is not
-----------------------------------
Guaranteed: without propagation nothing ever re-inflates P.  Every correction only removes
uncertainty, so the reported sigma is non-increasing while the real error of an
odometry-driven estimate keeps growing: the filter becomes over-confident.

NOT guaranteed: the direction of the gain.  K = P H^T S^-1 depends on how much of each
innovation is attributed to each state.  Propagation inflates ALL of P, including the heading
variance that enters S through the -1 in H.  When heading uncertainty grows, more of every
bearing innovation is attributed to heading and less to x, so K[x] can be LOWER in the full
EKF although sigma_x is larger (this happens in the synthetic dry run).  Only when a state is
strongly observed does repeated correction without re-inflation drive its gain towards zero
(Lecture 13C: "P collapses, K goes to zero").  Read the direction from the plot; the generated
markdown reports the numbers and does not assume it.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from .analysis import Trial, EKF_COLOR, ODO_COLOR   # noqa: E402
from .ekf import STATE_NAMES, STATE_INDEX           # noqa: E402
from .params import Params                          # noqa: E402
from .runner import replay                          # noqa: E402

NOPROP_COLOR = "#d62728"
UNITS = {"x": "m", "y": "m", "theta": "rad", "v": "m/s", "omega": "rad/s"}


def _series(result, idx):
    """Reading numbers and the gain component K[idx] of every reading, plus sigma before it."""
    n = np.array([r.index for r in result.readings])
    k = np.array([r.K[idx] for r in result.readings])
    s = np.array([r.sigma_before[idx] for r in result.readings])
    return n, k, s


def run_investigation(trial_path: Path, params: Params, component: str = "x",
                      keep_gate: bool = False, synthetic: bool = False,
                      out_dir: Optional[Path] = None) -> dict:
    """Replay one trial in both variants, plot K[component] vs reading number, write a summary."""
    if component not in STATE_INDEX:
        raise ValueError(f"component must be one of {STATE_NAMES}")
    idx = STATE_INDEX[component]
    trial = Trial(trial_path)
    out_dir = Path(out_dir) if out_dir else trial.path / "optional_investigation"
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = "config" if keep_gate else None

    full = replay(trial.events, params, gate=gate, propagate_covariance=True)
    nop = replay(trial.events, params, gate=gate, propagate_covariance=False)
    odo = replay(trial.events, params, use_camera=False)
    if not full.readings:
        raise RuntimeError("this trial has no bearing readings: the tag was never detected")

    n_f, k_f, s_f = _series(full, idx)
    n_n, k_n, s_n = _series(nop, idx)
    tag = "  [SYNTHETIC DATA]" if synthetic else ""

    # -- figure 1: the requested component, plus the sigma that explains it ----------------
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a.plot(n_f, k_f, "o-", ms=3, color=EKF_COLOR, label="full EKF (covariance propagated)")
    a.plot(n_n, k_n, "s-", ms=3, color=NOPROP_COLOR, label="no covariance propagation")
    a.axhline(0, color="k", lw=0.5)
    a.set_ylabel(f"Kalman gain  K[{component}]  (per rad of bearing error)")
    a.set_title(f"Kalman gain component '{component}' vs reading number{tag}")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    b.plot(n_f, s_f, "o-", ms=3, color=EKF_COLOR, label=f"sigma_{component}, full EKF")
    b.plot(n_n, s_n, "s-", ms=3, color=NOPROP_COLOR, label=f"sigma_{component}, no propagation")
    b.set_xlabel("reading number")
    b.set_ylabel(f"one-sigma of {component} before the update")
    b.legend(fontsize=8)
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"gain_{component}_comparison.png", dpi=150)
    plt.close(fig)

    # -- figure 2: all five components, so any 'specified' component is already covered ----
    fig, axes = plt.subplots(len(STATE_NAMES), 1, figsize=(8, 10), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(*_series(full, i)[:2], "o-", ms=2.5, color=EKF_COLOR, label="full EKF")
        ax.plot(*_series(nop, i)[:2], "s-", ms=2.5, color=NOPROP_COLOR, label="no propagation")
        ax.set_ylabel(f"K[{STATE_NAMES[i]}]")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"All Kalman gain components vs reading number{tag}")
    axes[-1].set_xlabel("reading number")
    fig.tight_layout()
    fig.savefig(out_dir / "gain_all_components.png", dpi=150)
    plt.close(fig)

    # -- raw numbers for the report ---------------------------------------------------------
    with open(out_dir / "gain_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reading", "t_s", f"K_{component}_full", f"K_{component}_noprop",
                    f"sigma_{component}_full", f"sigma_{component}_noprop",
                    "accepted_full", "accepted_noprop"])
        t0 = full.t[0]
        for a_, b_ in zip(full.readings, nop.readings):
            w.writerow([a_.index, f"{a_.t - t0:.3f}", f"{a_.K[idx]:.4f}", f"{b_.K[idx]:.4f}",
                        f"{a_.sigma_before[idx]:.4f}", f"{b_.sigma_before[idx]:.4f}",
                        int(a_.accepted), int(b_.accepted)])

    def stats(k):
        return {"first": float(k[0]), "last": float(k[-1]), "max_abs": float(np.max(np.abs(k))),
                "mean_abs": float(np.mean(np.abs(k)))}

    summary = {"component": component, "n_readings": len(full.readings),
               "gate_kept": keep_gate, "gain_full": stats(k_f), "gain_noprop": stats(k_n),
               "sigma_before_full": [float(s_f[0]), float(s_f[-1])],      # first, last reading
               "sigma_before_noprop": [float(s_n[0]), float(s_n[-1])],
               "final_sigma_full": full.final_sigma.tolist(),
               "final_sigma_noprop": nop.final_sigma.tolist(),
               "final_xy_full": full.final_mu[:2].tolist(),
               "final_xy_noprop": nop.final_mu[:2].tolist(),
               "final_xy_odometry": odo.final_mu[:2].tolist()}
    errors = {}
    if trial.truth:
        truth = np.array([trial.truth["x"], trial.truth["y"]])
        for name, res in (("odometry", odo), ("full", full), ("noprop", nop)):
            errors[name] = float(np.linalg.norm(res.final_mu[:2] - truth))
        summary["position_error_m"] = errors
    _write_markdown(out_dir / "optional_investigation.md", trial, summary, component, tag.strip())
    _print_summary(summary, errors, out_dir, tag.strip())
    return summary


def _write_markdown(path: Path, trial: Trial, s: dict, component: str, banner: str):
    """Numbers + the mechanism, ready to paste into the report (check against your plots)."""
    f, n = s["gain_full"], s["gain_noprop"]
    sf, sn = s["sigma_before_full"], s["sigma_before_noprop"]
    ratio = (abs(n["last"]) / abs(f["last"])) if f["last"] else math.nan
    lines = [f"# Optional investigation: covariance propagation  ({trial.name})", ""]
    if banner:
        lines += [f"**{banner} - dry run, not experimental results**", ""]
    lines += [
        f"Same recorded data, {s['n_readings']} bearing readings, gain component K[{component}], "
        f"NIS gate {'kept' if s['gate_kept'] else 'disabled for the comparison'}.", "",
        "| quantity | full EKF | no propagation |", "|---|---|---|",
        f"| K[{component}] first reading | {f['first']:.3f} | {n['first']:.3f} |",
        f"| K[{component}] last reading | {f['last']:.3f} | {n['last']:.3f} |",
        f"| largest |K[{component}]| | {f['max_abs']:.3f} | {n['max_abs']:.3f} |",
        f"| final sigma_x, sigma_y (m) | {s['final_sigma_full'][0]:.3f}, {s['final_sigma_full'][1]:.3f} "
        f"| {s['final_sigma_noprop'][0]:.3f}, {s['final_sigma_noprop'][1]:.3f} |",
        f"| final position x, y (m) | {s['final_xy_full'][0]:.3f}, {s['final_xy_full'][1]:.3f} "
        f"| {s['final_xy_noprop'][0]:.3f}, {s['final_xy_noprop'][1]:.3f} |"]
    if "position_error_m" in s:
        e = s["position_error_m"]
        lines.append(f"| position error vs tape (m) | {e['full']:.3f} | {e['noprop']:.3f} |")
        lines += ["", f"Odometry alone: {e['odometry']:.3f} m."]
    lines += ["",
              f"One-sigma of {component} before the first and last reading: full EKF "
              f"{sf[0]:.3f} -> {sf[1]:.3f} {UNITS[component]} "
              f"({'grows' if sf[1] > sf[0] else 'shrinks'}); "
              f"no propagation {sn[0]:.3f} -> {sn[1]:.3f} {UNITS[component]} "
              f"({'grows' if sn[1] > sn[0] else 'shrinks'}).",
              f"Mean |K[{component}]|: full EKF {f['mean_abs']:.3f}, no propagation "
              f"{n['mean_abs']:.3f}"
              + (f"; at the last reading the no-propagation gain is {ratio:.3f} times the "
                 f"full-EKF gain." if not math.isnan(ratio) else "."),
              "", "## Reading the result", "",
              "Prediction pushes P through P = F P F^T + Q (13B.3), so P grows while the robot "
              "drives.  Without that step nothing re-inflates P: each correction (13A.5) only "
              "removes uncertainty, so the reported sigma can only fall while the real odometry "
              "error keeps growing, and the filter becomes over-confident.  That part holds for "
              "any trial.",
              "",
              "The direction of the gain depends on the data.  K = P H^T S^-1 (13A.4) splits "
              "each bearing innovation between x, y and heading in proportion to their "
              "uncertainty.  Propagation inflates all of P, including the heading variance that "
              "enters S through the -1 in H, so the full EKF can attribute more of the "
              "innovation to heading and give a SMALLER gain for x even though its sigma_x is "
              "larger.  Lecture 13C's 'P collapses, K goes to zero' appears when a state is "
              "strongly observed and P is never re-inflated.  Compare the curves in the plots "
              "with the numbers above before writing the explanation; K[v] and K[omega] are "
              "identically zero when speed_model is 'odometry' (the speeds are re-seeded from "
              "odometry at every step)."]
    path.write_text("\n".join(lines) + "\n")


def _print_summary(s: dict, errors: dict, out_dir: Path, banner: str):
    if banner:
        print(banner)
    c = s["component"]
    print(f"Optional investigation ({s['n_readings']} readings), gain component K[{c}]")
    for label, key in (("full EKF", "gain_full"), ("no covariance propagation", "gain_noprop")):
        g = s[key]
        print(f"  {label:28s} first {g['first']:7.3f}   last {g['last']:7.3f}   max|K| {g['max_abs']:6.3f}")
    if errors:
        print("  final position error vs tape (m): " +
              ", ".join(f"{k} {v:.3f}" for k, v in errors.items()))
    print(f"  files written to {out_dir}")
