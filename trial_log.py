"""Trial storage: one folder per trial, one time-ordered ``events.csv`` of raw sensor data.

Raw data (not filter output) is what gets recorded, so any later change to Q, R, the gate or
the filter variant can be re-evaluated offline on exactly the data the robot saw.  That is how
the report table is rebuilt and how the optional investigation works.

    results/trial_007_20261128_101500/
        events.csv        raw time-ordered sensor events (this module)
        metadata.json     mode, parameter snapshot, synthetic flag, software notes
        summary.json      live results (final estimates, stop reason, ToF at stop)
        ground_truth.json tape-measured final position, entered by the operator
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

EVENT_COLUMNS = ["t", "kind", "v_odo", "w_odo", "vy_odo", "bearing", "tag_width_px",
                 "tof", "cmd_v", "cmd_w", "note"]

# kind = begin | odom | bearing | tof | cmd | stop | end   (only begin/odom/bearing drive the EKF)


class EventLog:
    """Append-only CSV writer.  Flushes every row so a crash or Ctrl-C never loses data."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._stream = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._stream, EVENT_COLUMNS)
        self._writer.writeheader()

    def write(self, t: float, kind: str, **fields):
        row = {"t": f"{t:.6f}", "kind": kind}
        row.update({k: ("" if v is None else v) for k, v in fields.items()})
        self._writer.writerow(row)
        self._stream.flush()

    @property
    def closed(self) -> bool:
        return self._stream.closed

    def close(self):
        self._stream.close()


def read_events(path: Path) -> List[dict]:
    """Read ``events.csv`` into a list of dicts (numbers converted, blanks dropped),
    sorted by time (stable, so simultaneous events keep their recorded order)."""
    events = []
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            ev = {"kind": row["kind"], "t": float(row["t"])}
            for key in EVENT_COLUMNS[2:-1]:
                if row.get(key, "") != "":
                    ev[key] = float(row[key])
            if row.get("note"):
                ev["note"] = row["note"]
            events.append(ev)
    events.sort(key=lambda e: e["t"])
    return events


# -- trial folders ----------------------------------------------------------------------
_TRIAL_RE = re.compile(r"^trial_(\d{3})_")
_SIM_RE = re.compile(r"^sim_(\d{3})_")
_RUN_RE = re.compile(r"^r(\d+)$")                 # operator-labelled runs: r1 ... r10


def run_label(text: str) -> str:
    """Normalise a run label ('r1' ... 'r99', any case).  Raises ValueError otherwise."""
    m = re.fullmatch(r"[rR]([1-9][0-9]?)", str(text).strip())
    if not m:
        raise ValueError(f"run label must look like r1, r2 ... r10 (got {text!r})")
    return f"r{int(m.group(1))}"


def named_trial_dir(results_dir: Path, label: str) -> Tuple[Path, Optional[Path]]:
    """Create ``results/<label>`` for a labelled run (e.g. results/r3).

    Running the same label again means the operator is REDOING that run: the previous folder is
    kept, moved to ``results/superseded/<label>_<UTC time>``, never deleted or overwritten.
    Returns (new folder, where the old one went or None).
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path, moved = results_dir / label, None
    if path.exists():
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        moved = results_dir / "superseded" / f"{label}_{stamp}"
        moved.parent.mkdir(parents=True, exist_ok=True)
        path.rename(moved)
    path.mkdir()
    return path, moved


def new_trial_dir(results_dir: Path, synthetic: bool = False) -> Path:
    """Create the next numbered trial folder (never reuses or overwrites an old one)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix, regex = ("sim", _SIM_RE) if synthetic else ("trial", _TRIAL_RE)
    numbers = [int(m.group(1)) for p in results_dir.iterdir()
               if (m := regex.match(p.name))]
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"{prefix}_{(max(numbers) + 1) if numbers else 1:03d}_{stamp}"
    path.mkdir()
    return path


def list_trials(results_dir: Path, synthetic: bool = False) -> List[Path]:
    """Trial folders that contain an events.csv: labelled runs r1, r2 ... in NUMERIC order
    (r2 before r10), then any numbered trial_NNN_ folders.  Superseded attempts are not listed."""
    regex = _SIM_RE if synthetic else _TRIAL_RE
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return []

    def order(p: Path):
        m = _RUN_RE.match(p.name)
        return (0, int(m.group(1)), "") if m else (1, 0, p.name)

    trials = sorted((p for p in results_dir.iterdir()
                     if p.is_dir() and (regex.match(p.name)
                                        or (not synthetic and _RUN_RE.match(p.name)))
                     and (p / "events.csv").exists()), key=order)
    # Observation-only recordings (robot never moved) are not trials; older versions of the
    # node stored them next to the trials, so filter them out by their metadata.
    return [p for p in trials
            if (read_json(p / "metadata.json") or {}).get("enable_motion", True) is not False
            or synthetic]


def write_json(path: Path, data: dict):
    with open(path, "w") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, default=float)


def read_json(path: Path) -> Optional[dict]:
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as stream:
        return json.load(stream)
