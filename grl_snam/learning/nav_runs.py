"""libcvc's run log and run collection formats, written from GRL-SNAM's torch drives.

libcvc's run-collection reader (``docs/NAV_LAB.md``, Run collections; RC1) opens many episodes
and trainings as one table, keyed by the world each ran on, and its scrubber replays an episode
from its run log. This module writes both formats so GRL-SNAM's scored episodes open there:

- :class:`RunLogWriter`: a ``cvc.nav.run_log/v1`` file (JSON lines: a header, a leg, a line per
  tick, the end) for one world and several arms side by side, the same agents (pairs) in each.
  The header's ``world`` object names the world as libcvc's generated-world node does
  (``world.id``, ``world.spec``, ``world.digest``), with its family, member, split and role, so
  the reader finds the world by id and the scrubber can rebuild it. The seed is an exact integer.
- :func:`runs_header`, :func:`episode_line`, :func:`training_line`: ``cvc.nav.runs/1`` lines.

Numbers are written in their shortest round-trip form: a float32 drive's values as float32 (so a
reader gets back exactly the values written), and the rest as doubles. ``None`` and NaN are
``null``, which libcvc reads back as NaN.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RUN_LOG_SCHEMA = "cvc.nav.run_log/v1"
RUNS_SCHEMA = "cvc.nav.runs/1"

#: The agent columns :class:`RunLogWriter` writes for the seek drive, in order: the pose (metres,
#: radians, m/s), the goal, arrival, the robot's footprint (its diameter both ways; a point plant
#: has no wheelbase), and the drive's telemetry: the coefficients it drove the tick with, the
#: clearance after the move (m), and whether the tick was past the penetration threshold.
SEEK_AGENT_COLUMNS = (
    "x", "y", "heading", "speed", "goal_x", "goal_y", "reached", "length", "width", "wheelbase",
    "tel.alpha", "tel.beta", "tel.gamma", "tel.clear_m", "tel.pen",
)  # fmt: skip
#: The arm columns: how many of the arm's agents have arrived, after the tick.
SEEK_ARM_COLUMNS = ("stats.arrived",)


def _num(x) -> str:
    """A number's shortest round-trip text (a float32 as float32), ``null`` for None or NaN."""
    if x is None:
        return "null"
    if isinstance(x, (bool, np.bool_)):
        return "1" if x else "0"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, np.float32):
        if not np.isfinite(x):
            return "null"
        return np.format_float_positional(x, unique=True, trim="-")
    x = float(x)
    return repr(x) if math.isfinite(x) else "null"


def _f32_rows(a: np.ndarray) -> list[str]:
    """Each value of a float32 array as its shortest round-trip text (NaN as ``null``)."""
    a = np.asarray(a, np.float32)
    out = []
    for x in a.ravel():
        out.append("null" if not np.isfinite(x) else
                   np.format_float_positional(x, unique=True, trim="-"))  # fmt: skip
    return out


def _dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


class RunLogWriter:
    """A ``cvc.nav.run_log/v1`` for one world: ``arms`` side by side, ``n`` agents each (the same
    starts and goals in every arm), one leg. Feed it the drive's ticks (:meth:`tick`, values per
    arm, per agent, per column) and close it with each arm's numbers (:meth:`end`).

    ``world`` is the header's world object; ``arms`` a list of ``{"name", "uri", "sha256",
    "meta"}``; ``starts`` and ``goals`` ``[n, 2]`` in metres (world frame); ``heading`` ``[n]``
    the starts' headings (rad)."""

    def __init__(self, path, *, arms, starts, goals, heading, dt, scale, center, seed, scene,
                 plant, world, settings, meta, libcvc="", agent_columns=SEEK_AGENT_COLUMNS,
                 arm_columns=SEEK_ARM_COLUMNS):  # fmt: skip
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.n = int(len(starts))
        self.arms = list(arms)
        self.dt = float(dt)
        self.agent_columns = tuple(agent_columns)
        self.arm_columns = tuple(arm_columns)
        self.ticks = 0
        start = [[float(s[0]), float(s[1]), float(h)] for s, h in zip(starts, heading, strict=True)]
        header = {
            "schema": RUN_LOG_SCHEMA, "libcvc": str(libcvc), "dt": self.dt, "scale": float(scale),
            "center": [float(center[0]), float(center[1])], "seed": int(seed), "scene": scene,
            "plant": plant, "agents": self.n,
            "arms": [{"name": a["name"], "slot": k % 8, "key": a.get("key", ""),
                      "policy": {"uri": a.get("uri", ""), "sha256": a.get("sha256", "")},
                      "meta": a.get("meta", {})} for k, a in enumerate(self.arms)],
            "start": start, "world": world, "settings": settings, "meta": meta,
            "columns": {"agent": list(self.agent_columns), "arm": list(self.arm_columns)},
        }  # fmt: skip
        self._f = self.path.open("w", encoding="utf-8")
        self._f.write(_dumps(header) + "\n")
        goals_l = [[float(g[0]), float(g[1])] for g in goals]
        self._f.write(_dumps({"leg": {"index": 0, "tick": 0, "goals": goals_l}}) + "\n")

    def tick(self, agent_values: np.ndarray, arm_values: np.ndarray) -> None:
        """One tick: ``agent_values`` ``[arms, n, agent columns]`` (float32), ``arm_values``
        ``[arms, arm columns]``."""
        av = np.asarray(agent_values, np.float32)
        A, n, c = len(self.arms), self.n, len(self.agent_columns)
        if av.shape != (A, n, c):
            raise ValueError(f"agent values {av.shape}, expected {(A, n, c)}")
        mv = np.asarray(arm_values, np.float32).reshape(A, len(self.arm_columns))
        self.ticks += 1
        flat = _f32_rows(av)
        agent = "[" + ",".join(
            "[" + ",".join("[" + ",".join(flat[(a * n + i) * c:(a * n + i + 1) * c]) + "]"
                           for i in range(n)) + "]"
            for a in range(A)) + "]"  # fmt: skip
        mflat = _f32_rows(mv)
        k = len(self.arm_columns)
        arm = (
            "[" + ",".join("[" + ",".join(mflat[a * k : (a + 1) * k]) + "]" for a in range(A)) + "]"
        )
        t = _num(self.ticks * self.dt)
        self._f.write(f'{{"tick":{self.ticks},"t":{t},"agent":{agent},"arm":{arm}}}\n')

    def end(self, nav_stats: list[dict]) -> Path:
        """Close the leg and the log with each arm's numbers (a JSON object per arm)."""
        if len(nav_stats) != len(self.arms):
            raise ValueError("one nav_stats record per arm")
        body = ",".join(_dumps(s) for s in nav_stats)
        self._f.write(f'{{"leg_end":{{"index":0,"tick":{self.ticks},"nav_stats":[{body}]}}}}\n')
        self._f.write(f'{{"end":{{"ticks":{self.ticks},"nav_stats":[{body}]}}}}\n')
        self._f.close()
        return self.path


# --------------------------------------------------------------------------- the index


def runs_header(name, *, metrics, keys, families=(), specs=None, producer=None) -> str:
    """A ``cvc.nav.runs/1`` header line: ``metrics`` ``{name: {"unit", "better"}}``, the pairing
    ``keys``, and what resolves the worlds (family files, a spec registry), paths relative to the
    index."""
    worlds = {"families": list(families)}
    if specs:
        worlds["specs"] = specs
    h = {"schema": RUNS_SCHEMA, "name": name, "producer": producer or {}, "metrics": metrics,
         "keys": list(keys), "worlds": worlds}  # fmt: skip
    return _dumps(h)


def episode_line(fields: dict, metrics: dict) -> str:
    """``{"episode": {...}}``: ``fields`` (world, family, member, split, role, policy, seed, pair,
    log, ...) and ``metrics`` (NaN and None become null)."""
    m = {k: (None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v)
         for k, v in metrics.items()}  # fmt: skip
    return _dumps({"episode": dict(fields, metrics=m)})


def training_line(fields: dict) -> str:
    """``{"training": {...}}``: id, history (relative), policy, seed, split, role, ..."""
    return _dumps({"training": dict(fields)})
