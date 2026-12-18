"""Demo 2c as a multi-agent environment, with PettingZoo's parallel API.

PettingZoo is not on cvcpkg (gymnasium is), so :class:`CoverageParallelEnv` is a thin equivalent
with no dependency: ``possible_agents``, ``agents``, ``reset(seed, options) -> (observations,
infos)``, ``step(actions) -> (observations, rewards, terminations, truncations, infos)``,
``observation_space(agent)``, ``action_space(agent)`` and ``state()``, each keyed by agent name
as PettingZoo's ``ParallelEnv`` keys them. :class:`VectorCoverage` steps a batch of episodes as
arrays, for training; the parallel env is one episode of it.

**The world** is demo 2c's (:mod:`.plant`): CoPH's plant, walls, spills, sensing and coverage. An
episode ends as CoPH's do, and :meth:`VectorCoverage.record` measures it with the ladder's own
``coverage_demo.metrics``.

**An action** is one of :data:`ACTIONS`: stop, or drive at the cruise speed in one of eight
compass directions, held for :data:`REPEAT` plant steps (0.48 s). The plant's shield keeps the
robots off the walls and apart, so the policies need not learn that.

**An observation is local**: what the robot senses within its 1.25 m (CoPH's sensor range) and
what it knows of itself. No global map and nothing of the other robot beyond sensing.

- itself: position (the floor's lanes are known, as CoPH's surveyed network is), velocity, the
  time, its role;
- a 5 x 5 patch of the floor's 0.5 m cells around it, each with: in sensor range; floor; a wall
  in it; the wettest spill reading that fell in it this step; the other robot in it;
- the other robot's offset and velocity, while within sensor range (zeros, and a 0 flag, else).

**Memory** is the agent's, not the environment's. :class:`Memory` keeps what each robot has
observed itself: the cells it has swept, and the cells it has read wet and not since read dry. It
reads nothing but that robot's own observations, so it adds no knowledge. A learned
communication channel (:mod:`.mappo`'s CommNet) is the only way a robot learns where the other
has been.

**The reward** is the team's, shared by both robots: :data:`REWARD` per share of the floor newly
covered, per spill cleaned, on finishing (more the sooner), per decision (a cost), per second the
avoider spends on wet floor, and on a contact or a wall hit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import coverage_demo as C
from ..floor import COLS, ROWS
from .plant import CRUISE, DT, SENSOR, Episodes, floor, swept

AGENTS = ("cleaner", "avoider")
#: stop, then east, north-east, north, ... (counter-clockwise), at the cruise speed
ACTIONS = np.vstack(
    [np.zeros(2), [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]]
)
REPEAT = 4  # plant steps per decision (0.48 s)
PATCH = 5  # the local patch's side, in 0.5 m cells
CHANNELS = ("in range", "floor", "wall", "wet", "other")
OWN = 7  # x, y, vx, vy, time, role (2)
OTHER = 5  # dx, dy, dvx, dvy, seen
OBS = OWN + len(CHANNELS) * PATCH * PATCH + OTHER
GRID = (2 * ROWS, 2 * COLS)  # the coverage cells, rows by columns
MAP = ("floor", "swept", "wet", "self", "other")  # the memory's map channels
STATE = ("floor", "covered", "cleaner", "avoider", "spills")  # the critic's state channels
#: The team's reward: per share of the floor newly covered, per spill cleaned, on finishing (plus
#: ``finish_early`` times the share of the horizon left), per decision, per second the avoider is
#: on wet floor, on a contact or a wall hit.
REWARD = dict(
    cover=10.0, clean=3.0, finish=5.0, finish_early=5.0, decision=-0.01, wet=-0.2, crash=-10.0
)
TRAIN_SEEDS = 1_000_000  # training episodes' seeds start here, away from the ladder's 81000-81009


@dataclass(frozen=True)
class Box:
    """A box of floats (gymnasium's ``Box``, the parts a trainer reads)."""

    low: float
    high: float
    shape: tuple
    dtype: type = np.float32

    def contains(self, x):
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all((x >= self.low) & (x <= self.high)))

    def sample(self, rng=None):
        rng = rng or np.random.default_rng()
        return rng.uniform(self.low, self.high, self.shape).astype(self.dtype)


@dataclass(frozen=True)
class Discrete:
    """``n`` actions, 0 to n - 1 (gymnasium's ``Discrete``)."""

    n: int

    def contains(self, a):
        return isinstance(a, (int, np.integer)) and 0 <= int(a) < self.n

    def sample(self, rng=None):
        return int((rng or np.random.default_rng()).integers(self.n))


class _Cells:
    """The floor's coverage cells as the observations and the memory use them."""

    def __init__(self, name):
        f = floor(name)
        self.f = f
        c = f.spec["coverage"]
        self.x0, self.y0, self.side = c["x0"], c["y0"], c["cell"]
        self.floor = f.floor
        self.wall = f.wall_distance(f.centres) < 0.5 * self.side
        d = np.arange(PATCH) - PATCH // 2
        self.dr, self.dc = np.meshgrid(d, d, indexing="ij")
        self.dr, self.dc = self.dr.ravel(), self.dc.ravel()

    def index(self, q):
        """The cell (row, column) each point ``q`` (..., 2) is in, clipped to the grid."""
        q = np.asarray(q, float)
        col = np.clip(np.floor((q[..., 0] - self.x0) / self.side), 0, GRID[1] - 1).astype(int)
        row = np.clip(np.floor((q[..., 1] - self.y0) / self.side), 0, GRID[0] - 1).astype(int)
        return row, col

    def patch(self, q):
        """The patch's cells about each point ``q`` (..., 2): their flat indices (-1 off the
        grid) and whether each is within sensor range."""
        row, col = self.index(q)
        r = row[..., None] + self.dr
        c = col[..., None] + self.dc
        valid = (r >= 0) & (r < GRID[0]) & (c >= 0) & (c < GRID[1])
        flat = np.where(valid, r * GRID[1] + c, -1)
        centres = np.stack([self.x0 + (c + 0.5) * self.side, self.y0 + (r + 0.5) * self.side], -1)
        near = np.linalg.norm(centres - np.asarray(q, float)[..., None, :], axis=-1) <= SENSOR
        return flat, valid & near


class VectorCoverage:
    """``batch`` episodes on floor ``name``, stepped together: arrays in, arrays out.

    :meth:`step` takes actions (B, 2) and returns observations (B, 2, :data:`OBS`), the team's
    rewards (B,) and which episodes ended (B,). With ``auto_reset`` an ended slot starts the next
    training seed at once (its last observation is then the new episode's first); the ended
    episode's facts are in :attr:`finished`."""

    def __init__(
        self,
        name="open",
        batch=8,
        steps=C.STEPS,
        seeds=None,
        auto_reset=True,
        record=False,
        first_seed=TRAIN_SEEDS,
    ):
        self.name = name
        self.cells = _Cells(name)
        self.next_seed = int(first_seed)
        self.rng = np.random.default_rng(int(first_seed) if seeds is None else int(seeds[0]))
        if seeds is None:
            seeds = [self._seed() for _ in range(batch)]
        self.ep = Episodes(name, seeds, steps, record=record)
        self.batch = len(seeds)
        self.auto_reset = auto_reset
        self.finished = []
        self.decisions = np.zeros(self.batch, int)
        self._last = self._progress()

    def _seed(self):
        self.next_seed += 1
        return self.next_seed - 1

    def _progress(self):
        ep = self.ep
        cleaned = np.isfinite(ep.cleaned).sum(axis=1)
        return dict(cover=ep.team_floor(), clean=cleaned, wet=ep.wet[:, 1].copy())

    # ── what each robot observes ──────────────────────────────────────────────────────────────

    def observe(self):
        """(B, 2, OBS) every robot's local observation now."""
        ep, cells = self.ep, self.cells
        x = ep.x
        q = x[..., :2]
        b = self.batch
        flat, near = cells.patch(q)  # (B, 2, 25)
        safe = np.maximum(flat, 0)
        patch = np.zeros((b, 2, len(CHANNELS), PATCH * PATCH), np.float32)
        patch[:, :, 0] = near
        patch[:, :, 1] = near & cells.floor[safe]
        patch[:, :, 2] = near & cells.wall[safe]
        gap = np.linalg.norm(q[:, 0] - q[:, 1], axis=-1)
        seen = gap <= SENSOR
        other_cell = (
            flat == (cells.index(q[:, ::-1])[0] * GRID[1] + cells.index(q[:, ::-1])[1])[..., None]
        )
        patch[:, :, 4] = near & other_cell & seen[:, None, None]
        # The wettest of this step's readings that fell in each patch cell in sensor range.
        points, values = ep.readings_all(self.rng)
        row, col = cells.index(q)
        r, c = cells.index(points)
        half = PATCH // 2
        dr, dc = r - row[..., None], c - col[..., None]
        inside = (np.abs(dr) <= half) & (np.abs(dc) <= half)
        slot = np.clip((dr + half) * PATCH + dc + half, 0, PATCH * PATCH - 1)
        keep = inside & np.take_along_axis(near, slot, axis=-1)
        level = np.clip((values - C.BACKGROUND) / C.SPILL_AMPLITUDE, 0.0, 1.0)
        base = (np.arange(b * 2) * PATCH * PATCH).reshape(b, 2, 1)
        wet = np.zeros(b * 2 * PATCH * PATCH)
        np.maximum.at(wet, (base + slot)[keep], level[keep])
        patch[:, :, 3] = wet.reshape(b, 2, PATCH * PATCH)
        own = np.zeros((b, 2, OWN), np.float32)
        own[..., 0] = q[..., 0] / COLS
        own[..., 1] = q[..., 1] / ROWS
        own[..., 2:4] = x[..., 2:4] / CRUISE
        own[..., 4] = (ep.time / (ep.steps * DT))[:, None]
        own[:, 0, 5] = 1.0
        own[:, 1, 6] = 1.0
        rel = np.zeros((b, 2, OTHER), np.float32)
        rel[..., :2] = (q[:, ::-1] - q) / SENSOR
        rel[..., 2:4] = (x[:, ::-1, 2:4] - x[..., 2:4]) / CRUISE
        rel[..., 4] = 1.0
        rel *= seen[:, None, None]
        return np.concatenate([own, patch.reshape(b, 2, -1), rel], axis=-1)

    def state(self):
        """(B, len(STATE), *GRID) and (B, 5): the critic's global state (training only)."""
        ep, cells = self.ep, self.cells
        b = self.batch
        maps = np.zeros((b, len(STATE), GRID[0] * GRID[1]), np.float32)
        maps[:, 0] = cells.floor
        maps[:, 1] = ep.covered() & cells.floor
        for i in range(2):
            r, c = cells.index(ep.x[:, i, :2])
            maps[np.arange(b), 2 + i, r * GRID[1] + c] = 1.0
        risk = ep.risk_at(np.broadcast_to(cells.f.centres, (b, *cells.f.centres.shape)))
        maps[:, 4] = np.clip((risk - C.BACKGROUND) / C.SPILL_AMPLITUDE, 0.0, 1.0)
        extra = np.concatenate(
            [(ep.time / (ep.steps * DT))[:, None], ep.x[..., 2:4].reshape(b, 4) / CRUISE], axis=1
        )
        return maps.reshape(b, len(STATE), *GRID), extra.astype(np.float32)

    # ── a decision ────────────────────────────────────────────────────────────────────────────

    def reset(self):
        return self.observe()

    def step(self, actions, modes=None):
        """Each robot's action (B, 2), held for :data:`REPEAT` plant steps."""
        ep = self.ep
        command = ACTIONS[np.asarray(actions, int)] * CRUISE
        run = ep.running
        for _ in range(REPEAT):
            if not ep.running.any():
                break
            nav = [[{}, {}] for _ in range(self.batch)] if ep.keep else None
            mode = [["cover", "cover"] for _ in range(self.batch)] if ep.keep else None
            ep.advance(command, mode, nav)
        self.decisions[run] += 1
        now = self._progress()
        w = REWARD
        reward = (
            w["cover"] * (now["cover"] - self._last["cover"])
            + w["clean"] * (now["clean"] - self._last["clean"])
            + w["decision"]
            + w["wet"] * (now["wet"] - self._last["wet"])
        )
        ended = run & ~ep.running
        for e in np.flatnonzero(ended):
            o = ep.outcome[e]
            if o == "done":
                reward[e] += w["finish"] + w["finish_early"] * (1.0 - ep.tick[e] / ep.steps)
            elif o in ("contact", "wall"):
                reward[e] += w["crash"]
        reward[~run] = 0.0
        self._last = now
        for e in np.flatnonzero(ended):
            self.finished.append(self.summary(e))
            if self.auto_reset:
                self.ep.reset(e, self._seed())
                self.decisions[e] = 0
        if self.auto_reset and ended.any():
            self._last = self._progress()
        return self.observe(), reward.astype(np.float32), ended

    def summary(self, e):
        """Episode ``e``'s main facts, cheaply (no record needed)."""
        ep = self.ep
        team = np.min(ep.first[e], axis=0)[ep.f.floor]
        cover = float(team.max()) if np.all(np.isfinite(team)) else math.nan
        return dict(
            seed=ep.seeds[e],
            outcome=ep.outcome[e],
            end=float(ep.time[e]),
            time_to_cover=cover,
            covered=float(np.isfinite(team).mean()),
            covered_60=float(np.mean(team <= 60.0 + 1e-9)),
            covered_120=float(np.mean(team <= 120.0 + 1e-9)),
            spills_cleaned=int(np.isfinite(ep.cleaned[e]).sum()),
            decisions=int(self.decisions[e]),
        )

    def record(self, e, arm, memory=None, bytes_sent=None):
        """Episode ``e``'s record and metrics (``record=True``)."""
        events = memory.events[e] if memory is not None else [[], []]
        return self.ep.record(
            e,
            arm,
            planner_events=events,
            bytes_sent=bytes_sent,
            extra=dict(method="learned", decision_seconds=REPEAT * DT),
        )


class Memory:
    """Each robot's memory of its own observations, as a map the policy reads: the floor (the
    known lanes), the cells it has swept, the cells it last read wet, where it is, and where it
    sees the other robot. For B episodes, both robots. ``events`` (per episode, per robot) has a
    ``wet`` event each time a node first reads wet, for the metrics' spill detection."""

    def __init__(self, name, batch):
        self.cells = _Cells(name)
        self.batch = batch
        n = GRID[0] * GRID[1]
        self.swept = np.zeros((batch, 2, n), bool)
        self.wet = np.zeros((batch, 2, n + 1), np.float32)  # the last cell is off the grid
        self.last = np.full((batch, 2, 2), np.nan)
        self.events = [[[], []] for _ in range(batch)]

    def reset(self, e):
        self.swept[e] = False
        self.wet[e] = 0.0
        self.last[e] = np.nan
        self.events[e] = [[], []]

    def update(self, obs, times=None):
        """Take each robot's new observation (B, 2, OBS); ``times`` (B,) dates its events."""
        cells = self.cells
        q = np.stack([obs[..., 0] * COLS, obs[..., 1] * ROWS], axis=-1).astype(float)
        start = np.where(np.isnan(self.last), q, self.last)
        self.swept |= swept(cells.f.centres, start, q, cells.f.brush)
        self.last = q
        flat, near = cells.patch(q)
        safe = np.where(flat < 0, GRID[0] * GRID[1], flat)  # off the grid: a spare cell
        level = obs[..., OWN : OWN + len(CHANNELS) * PATCH * PATCH].reshape(
            *obs.shape[:2], len(CHANNELS), PATCH * PATCH
        )[:, :, 3]
        wet_level = (C.WET - C.BACKGROUND) / C.SPILL_AMPLITUDE
        bi, ai = np.meshgrid(np.arange(self.batch), np.arange(2), indexing="ij")
        bi, ai = bi[..., None], ai[..., None]
        held = self.wet[bi, ai, safe]
        wet = near & (level >= wet_level)
        dry = near & (level < wet_level / 2)
        if times is not None:
            for e, i, k in np.argwhere(wet & (held < wet_level)):
                node = int(cells.f.cell_node[safe[e, i, k]])
                if node >= 0:
                    self.events[e][i].append(dict(kind="wet", time=float(times[e]), node=node))
        self.wet[bi, ai, safe] = np.where(wet, level, np.where(dry, 0.0, held))

    def maps(self, obs):
        """(B, 2, len(MAP), *GRID) what each robot's policy reads besides its observation."""
        cells = self.cells
        b = obs.shape[0]
        out = np.zeros((b, 2, len(MAP), GRID[0] * GRID[1]), np.float32)
        out[:, :, 0] = cells.floor
        out[:, :, 1] = self.swept
        out[:, :, 2] = self.wet[..., :-1]
        q = np.stack([obs[..., 0] * COLS, obs[..., 1] * ROWS], axis=-1)
        r, c = cells.index(q)
        bi, ai = np.meshgrid(np.arange(b), np.arange(2), indexing="ij")
        out[bi, ai, 3, r * GRID[1] + c] = 1.0
        rel = obs[..., OWN + len(CHANNELS) * PATCH * PATCH :]
        seen = rel[..., 4] > 0.5
        r2, c2 = cells.index(q + rel[..., :2] * SENSOR)
        out[bi, ai, 4, r2 * GRID[1] + c2] = seen
        return out.reshape(b, 2, len(MAP), *GRID)


class CoverageParallelEnv:
    """One episode of demo 2c with PettingZoo's parallel API (``ParallelEnv``'s methods)."""

    metadata = {"name": "coph_coverage_v0", "render_modes": [], "is_parallelizable": True}
    possible_agents = list(AGENTS)

    def __init__(self, floor_name="open", steps=C.STEPS):
        self.floor_name = floor_name
        self.steps = steps
        self.agents = []
        self.vec = None
        self._obs = Box(-np.inf, np.inf, (OBS,), np.float32)
        self._act = Discrete(len(ACTIONS))

    def observation_space(self, agent):
        return self._obs

    def action_space(self, agent):
        return self._act

    def reset(self, seed=None, options=None):
        seed = C.SEEDS[0] if seed is None else int(seed)
        self.vec = VectorCoverage(
            self.floor_name, steps=self.steps, seeds=[seed], auto_reset=False, record=True
        )
        self.agents = list(AGENTS)
        obs = self.vec.observe()[0]
        return {a: obs[i] for i, a in enumerate(AGENTS)}, {a: {} for a in AGENTS}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("step() after the episode ended: reset() first")
        act = np.array([[actions[a] for a in AGENTS]])
        obs, reward, ended = self.vec.step(act)
        outcome = self.vec.ep.outcome[0]
        term = bool(ended[0]) and outcome != "timeout"
        trunc = bool(ended[0]) and outcome == "timeout"
        infos = {a: {} for a in AGENTS}
        if ended[0]:
            m = self.vec.record(0, "env")["metrics"]
            infos = {a: dict(outcome=outcome, metrics=m) for a in AGENTS}
            self.agents = []
        return (
            {a: obs[0, i] for i, a in enumerate(AGENTS)},
            {a: float(reward[0]) for a in AGENTS},
            {a: term for a in AGENTS},
            {a: trunc for a in AGENTS},
            infos,
        )

    def state(self):
        maps, extra = self.vec.state()
        return np.concatenate([maps[0].ravel(), extra[0]])

    def render(self):
        return None

    def close(self):
        self.vec = None
