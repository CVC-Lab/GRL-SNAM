"""Demo 2c's world for the baselines: the same plant, walls, spills, sensing and coverage, in numpy.

CoPH's runner (:func:`grl_snam.coph.coverage_demo.execute`) moves each robot with the hazard
demo's world (``FloorWorld``): a damped point mass (``model.flow``, damping 0.85, a 0.12 s step,
forces up to 3 N/kg), which hits when its step leaves the lanes' corridor (``corridor_clear``,
0.12 m inside its 0.85 m radius) or passes within 0.12 m of a wall (``slab_sweep``). This module
does the same arithmetic in numpy, for a batch of episodes at once, so that the baselines run on
the same world as CoPH without its torch learners. ``tests/test_coph_baselines.py`` checks it
against ``FloorWorld.step``.

What the baselines share, and CoPH does not have, is how a command becomes a force
(:meth:`Episodes.advance`):

- **Commands are velocities.** A baseline asks for a velocity of at most :data:`CRUISE`, the speed
  CoPH's robots cover the floor at (the ladder's coverage arms drive their 28 m in 92 s on the open
  floor). A velocity loop turns it into a force within the plant's limit.
- **A one-step shield keeps the robots safe.** A force whose step would end too near a wall or the
  corridor's edge, or nearer the other robot (sensed within 1.25 m) than :data:`GUARD`, is first
  slid (the part toward the other robot dropped, then the part into the walls as well) and then,
  if still unsafe, replaced by braking.
  A step that opens the gap is always allowed, so a robot can back off. CoPH's own safety layer is
  its CBF projection and step guard (VENDORED.md, change 10), with the same guard distance; the
  baselines get this simpler one so that none of them has to learn not to crash.

An episode ends as CoPH's do: when every floor cell is covered and every spill cleaned, when the
robots touch (centres under 0.6 m) or one hits a wall, or at the horizon. :meth:`Episodes.record`
writes an episode in the shape ``coverage_demo.metrics`` reads, so every baseline is measured by
the ladder's own code.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np

from .. import coverage_demo as C
from ..floor import BACKGROUND, block_cells, floor_mask, grid, layout
from ..maze_geometry import CORRIDOR_RADIUS
from ..records import Config

_CFG = Config()
DT = _CFG.dt  # s
FORCE = _CFG.force_limit  # the plant's force limit
SENSOR = _CFG.sensor_radius  # m
UPDATE_EVERY = _CFG.update_every  # CoPH's message cadence, in steps (0.96 s)
DAMPING = 0.85  # coverage_demo.specification's
HIT = 0.12  # the world's collision margin (FloorWorld.step)
#: The baselines' cruise speed (m/s): CoPH's robots cover the floor at about this
#: (coverage_reference.SPEED's 0.3 m/s; the open floor's coverage arms, 28 m in 92 s).
CRUISE = 0.31
GAIN = 5.0  # the velocity loop's gain (1/s): a command is met in about three steps
#: The shield keeps a step's end this much farther from walls and the corridor's edge than HIT
#: (m). A robot braking from cruise drifts 0.037 m, and the world's hit test pads a step by up to
#: half its length (``corridor_clear``'s sampling, 0.0185 m at cruise); at 0.04, random compass
#: driving on the open floor hit the edge 9 times in 19,200 decisions, at 0.08 never.
SHIELD = 0.08
LOOKAHEAD = 0.15  # s: a robot braking from cruise drifts about this long's worth of its speed
GUARD = C.GUARD  # 0.72 m between centres: CoPH's step guard
CONTACT = C.CONTACT  # 0.6 m: the robots touch
#: The 13 points a robot reads the spill field at, as ``World.sense`` lays them out.
READINGS = (
    np.array(
        [
            (a, b)
            for a in np.linspace(-1.0, 1.0, 5)
            for b in np.linspace(-1.0, 1.0, 5)
            if a * a + b * b <= 1.0
        ]
    )
    * SENSOR
)
NOISE = 0.003  # the readings' noise (World.sense)
_PAD = 2  # lattice points kept beyond the floor's on each side, for points outside it


# ── the floor ──────────────────────────────────────────────────────────────────────────────────


class Floor:
    """A floor of :data:`grl_snam.coph.floor.FLOORS`, as arrays: its lanes, walls, coverage cells
    and lane distances. Use :func:`floor` (cached)."""

    def __init__(self, name):
        lay = layout(name)
        spec = C.specification(C.SEEDS[0], C.STEPS, name)
        self.name = name
        self.spec = spec
        self.nodes = np.asarray(lay["nodes"], float)
        self.edges = np.asarray(lay["edges"], int).reshape(-1, 2)
        self.a = self.nodes[self.edges[:, 0]]
        self.d = self.nodes[self.edges[:, 1]] - self.a
        self.dd = np.sum(self.d * self.d, axis=1)
        slabs = np.asarray(lay["obstacles"], float).reshape(-1, 5)
        self.slabs = slabs
        self.wall_p = slabs[:, :2] - slabs[:, 3:5]
        self.wall_s = slabs[:, :2] + slabs[:, 3:5]
        self.wall_r = slabs[:, 2]
        self.centres = grid(spec)
        self.floor = floor_mask(spec)
        self.blocks = block_cells(spec)
        self.brush = spec["coverage"]["brush"]
        n = len(self.nodes)
        self.neighbours = [[] for _ in range(n)]
        for i, j in self.edges:
            self.neighbours[i].append(int(j))
            self.neighbours[j].append(int(i))
        for nb in self.neighbours:
            nb.sort()
        self.hops = np.full((n, n), np.inf)  # lane distances (m): every lane is 1 m
        for s in range(n):
            self.hops[s, s] = 0.0
            frontier = [s]
            while frontier:
                nxt = []
                for v in frontier:
                    for w in self.neighbours[v]:
                        if math.isinf(self.hops[s, w]):
                            self.hops[s, w] = self.hops[s, v] + 1.0
                            nxt.append(w)
                frontier = nxt
        # Which node's block each cell is in (-1: a blocked block's cell).
        self.cell_node = np.full(len(self.centres), -1)
        for k, cells in enumerate(self.blocks):
            self.cell_node[cells] = k
        # The lanes that matter near each lattice point (i, j), i in -PAD..COLS-1+PAD: every lane
        # within the corridor's radius of any point of the unit square about it. A point's
        # distance to the network is then its distance to these alone wherever it is within the
        # radius of a lane, and beyond the radius either way, so hits come out as with every lane.
        reach = CORRIDOR_RADIUS + math.sqrt(0.5) + 0.05
        cols, rows = int(self.nodes[:, 0].max()) + 1, int(self.nodes[:, 1].max()) + 1
        self.lane_shape = (cols + 2 * _PAD, rows + 2 * _PAD)
        near = []
        for i in range(-_PAD, cols + _PAD):
            for j in range(-_PAD, rows + _PAD):
                rel = np.array([i, j], float) - self.a
                t = np.clip(np.sum(rel * self.d, axis=1) / self.dd, 0.0, 1.0)
                gap = np.linalg.norm(rel - t[:, None] * self.d, axis=1)
                near.append(np.flatnonzero(gap <= reach))
        width = max(1, max(len(n) for n in near))
        # A spare lane far away pads each list.
        self.lane_a = np.vstack([self.a, [[1e6, 1e6]]])
        self.lane_d = np.vstack([self.d, [[1.0, 0.0]]])
        self.lane_dd = np.append(self.dd, 1.0)
        spare = len(self.a)
        self.lanes_near = np.full((len(near), width), spare)
        for k, n in enumerate(near):
            self.lanes_near[k, : len(n)] = n

    def nearest(self, q):
        """The node nearest each point ``q`` (..., 2)."""
        q = np.asarray(q, float)
        return np.argmin(np.linalg.norm(q[..., None, :] - self.nodes, axis=-1), axis=-1)

    def network_distance(self, p):
        """Each point's distance to the nearest lane (``maze_geometry.distance_to_network``),
        exact within the corridor's radius of a lane and above it beyond."""
        p = np.asarray(p, float)
        i = np.clip(np.rint(p[..., 0]).astype(int) + _PAD, 0, self.lane_shape[0] - 1)
        j = np.clip(np.rint(p[..., 1]).astype(int) + _PAD, 0, self.lane_shape[1] - 1)
        lanes = self.lanes_near[i * self.lane_shape[1] + j]
        a, d = self.lane_a[lanes], self.lane_d[lanes]
        delta = p[..., None, :] - a
        t = np.clip(np.sum(delta * d, axis=-1) / self.lane_dd[lanes], 0.0, 1.0)
        return np.min(np.linalg.norm(delta - t[..., None] * d, axis=-1), axis=-1)

    def network_distance_all(self, p):
        """:meth:`network_distance` against every lane (for checking it)."""
        delta = np.asarray(p, float)[..., None, :] - self.a
        t = np.clip(np.sum(delta * self.d, axis=-1) / self.dd, 0.0, 1.0)
        return np.min(np.linalg.norm(delta - t[..., None] * self.d, axis=-1), axis=-1)

    def corridor_clear(self, a, b, margin):
        """``maze_geometry.corridor_clear`` for many segments ``a -> b`` (..., 2) at once."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = np.linalg.norm(b - a, axis=-1)
        n = np.maximum(2, np.ceil(length / 0.04).astype(int) + 1)
        k = np.arange(int(n.max()))
        t = np.minimum(k / (n[..., None] - 1.0), 1.0)
        points = a[..., None, :] + (b - a)[..., None, :] * t[..., None]
        padding = length / (2 * (n - 1))
        worst = np.max(self.network_distance(points), axis=-1)
        return worst + padding <= CORRIDOR_RADIUS - margin + 1e-10

    def wall_distance(self, q):
        """Each point's distance to the nearest wall's surface (``shapes.slab_distance``); inf
        on a floor with none."""
        q = np.asarray(q, float)
        if not len(self.slabs):
            return np.full(q.shape[:-1], np.inf)
        d = self.wall_s - self.wall_p
        rel = q[..., None, :] - self.wall_p
        t = np.clip(np.sum(rel * d, axis=-1) / (np.sum(d * d, axis=-1) + 1e-20), 0.0, 1.0)
        gap = np.linalg.norm(rel - t[..., None] * d, axis=-1) - self.wall_r
        return np.min(gap, axis=-1)

    def wall_sweep(self, a, b):
        """Each segment's distance to the nearest wall's surface (``shapes.slab_sweep``)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if not len(self.slabs):
            return np.full(a.shape[:-1], np.inf)
        a, b = a[..., None, :], b[..., None, :]
        p, s = self.wall_p, self.wall_s

        def side(o, x, y):
            return (x[..., 0] - o[..., 0]) * (y[..., 1] - o[..., 1]) - (x[..., 1] - o[..., 1]) * (
                y[..., 0] - o[..., 0]
            )

        def point_segment(q, u, v):
            d = v - u
            t = np.clip(np.sum((q - u) * d, axis=-1) / (np.sum(d * d, axis=-1) + 1e-20), 0, 1)
            return np.linalg.norm(u + t[..., None] * d - q, axis=-1)

        cross = (side(p, s, a) * side(p, s, b) < 0) & (side(a, b, p) * side(a, b, s) < 0)
        gap = np.minimum.reduce(
            [
                point_segment(a, p, s),
                point_segment(b, p, s),
                point_segment(p, a, b),
                point_segment(s, a, b),
            ]
        )
        gap = np.where(cross, 0.0, gap) - self.wall_r
        return np.min(gap, axis=-1)

    def hits(self, a, b):
        """Whether each step ``a -> b`` hits, as ``FloorWorld.step`` decides it."""
        return ~self.corridor_clear(a, b, HIT) | (self.wall_sweep(a, b) <= HIT)

    def clearance(self, q):
        """How far each point is inside the corridor's hit margin and from the walls' (m): the
        shield's measure."""
        corridor = CORRIDOR_RADIUS - HIT - self.network_distance(q)
        return np.minimum(corridor, self.wall_distance(q) - HIT)

    def clearance_gradient(self, q, eps=1e-4):
        """The unit direction (..., 2) in which :meth:`clearance` grows fastest at each point
        (central differences; zero where it is flat)."""
        q = np.asarray(q, float)
        steps = np.array([[eps, 0.0], [-eps, 0.0], [0.0, eps], [0.0, -eps]])
        c = self.clearance(q[..., None, :] + steps)
        g = np.stack([c[..., 0] - c[..., 1], c[..., 2] - c[..., 3]], axis=-1) / (2 * eps)
        size = np.linalg.norm(g, axis=-1, keepdims=True)
        return np.where(size > 1e-9, g / np.maximum(size, 1e-12), 0.0)


@cache
def floor(name):
    """Floor ``name``'s arrays (cached)."""
    return Floor(name)


def flow(x, u, damping=DAMPING, dt=DT):
    """``model.flow`` in numpy: the damped point mass's exact step under a held force."""
    a = math.exp(-damping * dt)
    integral = -math.expm1(-damping * dt) / damping
    q, v = x[..., :2], x[..., 2:]
    return np.concatenate(
        [q + integral * v + (dt - integral) * u / damping, a * v + integral * u], axis=-1
    )


def swept(centres, a, b, brush):
    """``floor.swept`` for many moves at once: (..., cells)."""
    a, b = np.asarray(a, float)[..., None, :], np.asarray(b, float)[..., None, :]
    d = b - a
    t = np.clip(np.sum((centres - a) * d, axis=-1) / (np.sum(d * d, axis=-1) + 1e-20), 0.0, 1.0)
    return np.linalg.norm(centres - (a + t[..., None] * d), axis=-1) <= brush + 1e-12


def velocity_force(x, command, damping=DAMPING):
    """The velocity loop: the force that meets ``command`` (..., 2), within the plant's limit."""
    v = x[..., 2:4]
    u = damping * command + GAIN * (command - v)
    norm = np.linalg.norm(u, axis=-1, keepdims=True)
    return u * np.minimum(1.0, FORCE / np.maximum(norm, 1e-12))


# ── a batch of episodes ────────────────────────────────────────────────────────────────────────


class Episodes:
    """``len(seeds)`` episodes of demo 2c on floor ``name``, both robots each, stepped together.

    - ``x``: (B, 2, 4) each robot's state (x, y, vx, vy); robot 0 is the cleaner.
    - ``first``: (B, 2, cells) when each robot first covered each cell (inf: never).
    - ``spill_*``: (B, 3) the spills' places, when each appears, and when it was cleaned (inf).
    - ``outcome``: per episode None while it runs, then one of ``coverage_demo.OUTCOMES``.

    Each episode keeps its own clock (``tick``), and :meth:`reset` starts one slot afresh, so a
    trainer can keep the batch full. ``record=True`` keeps what :meth:`record` needs (every step's
    state and command)."""

    def __init__(self, name, seeds, steps=C.STEPS, record=False):
        self.f = floor(name)
        self.name = name
        self.steps = int(steps)
        self.keep = record
        b = len(seeds)
        cells = len(self.f.centres)
        self.seeds = [0] * b
        self.specs = [None] * b
        self.x = np.zeros((b, 2, 4))
        self.tick = np.zeros(b, int)
        self.first = np.full((b, 2, cells), np.inf)
        self.spill_q = np.zeros((b, C.SPILL_COUNT, 2))
        self.spill_t = np.zeros((b, C.SPILL_COUNT))
        self.spill_sigma = np.ones((b, C.SPILL_COUNT))
        self.spill_amp = np.zeros((b, C.SPILL_COUNT))
        self.cleaned = np.full((b, C.SPILL_COUNT), np.inf)
        self.weights = np.zeros((b, 2))
        self.outcome = [None] * b
        self.contact = [None] * b
        self.hit = np.zeros((b, 2), bool)
        self.wet = np.zeros((b, 2))  # seconds each robot spent on wet floor
        self.risk = np.zeros((b, 2))  # each robot's risk cost (coverage_demo's component)
        self.shielded = np.zeros((b, 2), int)  # what the shield did last step: 0, 1 slid, 2 braked
        self.by_other = np.zeros((b, 2), bool)  # the shield acted for the other robot
        if record:
            self.samples = [None] * b
            self.trajectories = [None] * b
            self.events = [None] * b
            self.appeared = [None] * b
        for e, seed in enumerate(seeds):
            self.reset(e, seed)

    def reset(self, e, seed):
        """Start slot ``e`` again, as episode ``seed``."""
        spec = C.specification(int(seed), self.steps, self.name)
        self.seeds[e], self.specs[e] = int(seed), spec
        self.x[e] = np.array([list(map(float, z)) for z in spec["initials"]])
        self.tick[e] = 0
        self.first[e] = np.inf
        here = swept(self.f.centres, self.x[e, :, :2], self.x[e, :, :2], self.f.brush)
        self.first[e][here] = 0.0
        spills = spec["spills"]
        self.spill_q[e] = [(z["x"], z["y"]) for z in spills]
        self.spill_t[e] = [z["time"] for z in spills]
        self.spill_sigma[e] = [z["sigma"] for z in spills]
        self.spill_amp[e] = [z["amplitude"] for z in spills]
        self.cleaned[e] = np.inf
        self.weights[e] = spec["risk_weights"]
        self.outcome[e], self.contact[e] = None, None
        self.hit[e], self.wet[e], self.risk[e] = False, 0.0, 0.0
        self.shielded[e], self.by_other[e] = 0, False
        if self.keep:
            self.samples[e] = [
                [dict(time=0.0, x=self.x[e, i].tolist(), done=False)] for i in (0, 1)
            ]
            self.trajectories[e] = [[], []]
            self.events[e] = []
            self.appeared[e] = set()
            self._spill_events(e, 0.0)

    # ── what is true ──────────────────────────────────────────────────────────────────────────

    @property
    def time(self):
        """(B,) each episode's time (s)."""
        return self.tick * DT

    @property
    def running(self):
        """(B,) the episodes still running."""
        return np.array([o is None for o in self.outcome])

    def active(self, t=None):
        """(B, 3) the spills out at ``t`` ((B,), default each episode's now) and not cleaned."""
        t = (self.time if t is None else np.broadcast_to(t, self.tick.shape))[:, None]
        return (self.spill_t <= t + 1e-9) & ~(self.cleaned <= t + 1e-9)

    def risk_at(self, q, t=None):
        """The true risk at points ``q`` (B, ..., 2) in each episode (``floor.spill_risk``)."""
        q = np.asarray(q, float)
        on = self.active(t).astype(float)
        extra = (1,) * (q.ndim - 2)
        c = self.spill_q.reshape(q.shape[0], *extra, -1, 2)
        z = (
            np.sum((q[..., None, :] - c) ** 2, axis=-1)
            / self.spill_sigma.reshape(q.shape[0], *extra, -1) ** 2
        )
        amp = (self.spill_amp * on).reshape(q.shape[0], *extra, -1)
        return BACKGROUND + np.sum(amp * np.exp(-0.5 * z), axis=-1)

    def risk_in(self, e, q, t=None):
        """The true risk at points ``q`` (..., 2) in episode ``e`` alone."""
        q = np.asarray(q, float)
        on = self.active(t)[e]
        z = np.sum((q[..., None, :] - self.spill_q[e]) ** 2, axis=-1) / self.spill_sigma[e] ** 2
        return BACKGROUND + np.sum(self.spill_amp[e] * on * np.exp(-0.5 * z), axis=-1)

    def covered(self):
        """(B, cells) the floor's cells covered by either robot."""
        return np.isfinite(self.first).any(axis=1)

    def team_floor(self):
        """(B,) the share of the floor covered."""
        return self.covered()[:, self.f.floor].mean(axis=1)

    def readings(self, e, i):
        """Robot ``i``'s 13 spill readings in episode ``e`` now: (points, values), noisy as
        ``World.sense`` makes them (the same noise, seeded by the robot's world and the step)."""
        world_seed = self.seeds[e] * 2 + i
        rng = np.random.default_rng(np.random.SeedSequence([world_seed, int(self.tick[e]), 7919]))
        points = self.x[e, i, :2] + READINGS
        truth = self.risk_in(e, points)
        return points, np.maximum(0.001, truth + rng.normal(0, NOISE, len(points)))

    def readings_all(self, rng):
        """Every robot's 13 readings now: points (B, 2, 13, 2) and values (B, 2, 13), with
        ``World.sense``'s noise drawn from one stream ``rng`` (the environment's; CoPH seeds
        each robot's step, :meth:`readings`)."""
        b = len(self.x)
        points = self.x[..., None, :2] + READINGS
        truth = self.risk_at(points.reshape(b, -1, 2)).reshape(points.shape[:-1])
        return points, np.maximum(0.001, truth + rng.normal(0, NOISE, truth.shape))

    def other_seen(self):
        """(B, 2) whether each robot senses the other (within the sensor's 1.25 m)."""
        gap = np.linalg.norm(self.x[:, 0, :2] - self.x[:, 1, :2], axis=-1)
        return np.repeat((gap <= SENSOR)[:, None], 2, axis=1)

    # ── a step ────────────────────────────────────────────────────────────────────────────────

    def shield(self, command):
        """The forces for velocity ``command`` (B, 2, 2), made safe; sets ``shielded``."""
        f = self.f
        x = self.x
        q = x[..., :2]
        gap = np.linalg.norm(q - q[:, ::-1], axis=-1)
        seen = gap <= SENSOR
        # Where the other will be after its step, at its present velocity, and how far this robot
        # drifts while braking (LOOKAHEAD at its velocity): two robots closing at cruise each
        # see the other's step coming, so neither closes the gap past GUARD.
        other = q[:, ::-1] + DT * x[:, ::-1, 2:4]
        now = np.linalg.norm(q + LOOKAHEAD * x[..., 2:4] - other, axis=-1)
        toward = (other - q) / np.maximum(np.linalg.norm(other - q, axis=-1), 1e-9)[..., None]
        here = f.clearance(q)

        def unsafe(u):
            state = flow(x, u)
            after = state[..., :2]
            hit = f.hits(q, after)
            room = f.clearance(after)
            wall = hit | ((room < SHIELD) & (room < here - 1e-12))
            near = np.linalg.norm(after + LOOKAHEAD * state[..., 2:4] - other, axis=-1)
            robot = seen & (near < GUARD) & (near < now - 1e-12)
            return wall, robot, (state, hit)

        u = velocity_force(x, command)
        wall, robot, self._stepped = unsafe(u)
        state = np.zeros(command.shape[:2], int)
        slide = wall | robot
        if slide.any():
            self._stepped = None
            # First without the push toward the other robot; then without the push into the
            # walls (down the clearance's gradient) as well: a robot turned toward a wall by the
            # other slides along the wall instead of stopping there.
            push = np.maximum(np.sum(command * toward, axis=-1), 0.0)
            slid = command - (push * seen)[..., None] * toward
            u2 = velocity_force(x, slid)
            wall2, robot2, _ = unsafe(u2)
            ok = slide & ~wall2 & ~robot2 & robot  # sliding only helps with the other robot
            u = np.where(ok[..., None], u2, u)
            state[ok] = 1
            rest = slide & ~ok
            if rest.any():
                out = f.clearance_gradient(q)
                into = np.minimum(np.sum(slid * out, axis=-1), 0.0)
                along = slid - into[..., None] * out
                u3 = velocity_force(x, along)
                wall3, robot3, _ = unsafe(u3)
                moves = np.linalg.norm(along, axis=-1) > 1e-6  # not straight into the wall
                ok3 = rest & moves & ~wall3 & ~robot3
                u = np.where(ok3[..., None], u3, u)
                state[ok3] = 1
                ok = ok | ok3
            brake = slide & ~ok
            u = np.where(brake[..., None], velocity_force(x, np.zeros_like(command)), u)
            state[brake] = 2
        self.shielded = state
        self.by_other = (state > 0) & robot
        return u

    def advance(self, command, modes=None, navigation=None):
        """One 0.12 s step of every running episode: velocity ``command`` (B, 2, 2) for each
        robot. ``modes`` and ``navigation`` (per episode, per robot) go in the record."""
        run = self.running
        if not run.any():
            return
        command = np.asarray(command, float)
        speed = np.linalg.norm(command, axis=-1, keepdims=True)
        command = command * np.minimum(1.0, CRUISE / np.maximum(speed, 1e-12))
        u = self.shield(command)
        before = self.x.copy()
        if self._stepped is not None:  # the shield let every command through: its step stands
            after, hit = self._stepped
        else:
            after = flow(before, u)
            hit = self.f.hits(before[..., :2], after[..., :2])
        u[~run] = 0.0
        after[~run] = before[~run]
        hit = hit & run[:, None]
        self.tick[run] += 1
        now = self.time
        self.x = after
        mask = swept(self.f.centres, before[..., :2], after[..., :2], self.f.brush)
        fresh = mask & np.isinf(self.first) & run[:, None, None]
        self.first = np.where(fresh, now[:, None, None], self.first)
        # The cleaner (robot 0) cleans every spill out whose centre is within its brush.
        near = (
            np.linalg.norm(after[:, None, 0, :2] - self.spill_q, axis=-1) <= C.CLEAN_RADIUS + 1e-12
        )
        clean = near & self.active(now) & run[:, None]
        self.cleaned = np.where(clean, now[:, None], self.cleaned)
        risk = self.risk_at(after[..., :2], now)
        self.risk[run] += (DT * 4 * self.weights * risk)[run]
        self.wet[run] += (DT * (risk >= C.WET))[run]
        gap = np.linalg.norm(after[:, 0, :2] - after[:, 1, :2], axis=-1)
        out = np.all(self.spill_t <= now[:, None] + 1e-9, axis=1)
        complete = self.covered()[:, self.f.floor].all(axis=1) & out & ~self.active(now).any(axis=1)
        for e in np.flatnonzero(run):
            if self.keep:
                self._keep(e, before, u, command, float(now[e]), modes, navigation, clean)
            if gap[e] < CONTACT:
                self.contact[e] = (float(now[e]), float(gap[e]))
                self.outcome[e] = "contact"
            elif hit[e].any():
                self.hit[e] = hit[e]
                self.outcome[e] = "wall"
            elif complete[e]:
                self.outcome[e] = "done"
            elif self.tick[e] >= self.steps:
                self.outcome[e] = "timeout"

    def _spill_events(self, e, now):
        """Episode ``e``'s spills that have appeared by ``now``, as ``spill`` events."""
        for s in self.specs[e]["spills"]:
            if s["time"] <= now + 1e-9 and s["id"] not in self.appeared[e]:
                self.appeared[e].add(s["id"])
                self.events[e].append(
                    dict(
                        kind="spill",
                        time=s["time"],
                        spill=s["id"],
                        x=s["x"],
                        y=s["y"],
                        sigma=s["sigma"],
                        amplitude=s["amplitude"],
                    )
                )

    def _keep(self, e, before, u, command, now, modes, navigation, clean):
        """Episode ``e``'s step, for its record."""
        self._spill_events(e, now)
        for k in np.flatnonzero(clean[e]):
            self.events[e].append(dict(kind="cleaned", time=now, spill=int(k), agent=0))
        for i in range(2):
            nav = dict(navigation[e][i]) if navigation is not None else {}
            nav["reason"] = ("nominal", "slid", "braked")[self.shielded[e, i]]
            if self.by_other[e, i]:
                nav["moving_obstacles"] = [self.x[e, 1 - i, :2].tolist()]
            self.trajectories[e][i].append(
                dict(
                    time=now - DT,
                    x=before[e, i].tolist(),
                    u=u[e, i].tolist(),
                    command=command[e, i].tolist(),
                    mode=modes[e][i] if modes is not None else "cover",
                    navigation=nav,
                )
            )
            self.samples[e][i].append(dict(time=now, x=self.x[e, i].tolist(), done=False))

    # ── the record ────────────────────────────────────────────────────────────────────────────

    def record(self, e, arm, agents=None, planner_events=None, bytes_sent=None, extra=None):
        """Episode ``e``'s record, as ``coverage_demo.execute`` writes one, with its metrics.

        ``agents``: per robot, extra outcome keys (``idle_seconds``, ``gave_way``);
        ``planner_events``: per robot, what it learned of spills (``wet`` events with a node);
        ``bytes_sent``: per robot, bytes by kind (``coverage``: the baseline's own messages)."""
        if not self.keep:
            raise ValueError("record() needs Episodes(record=True)")
        spec = self.specs[e]
        outcome = self.outcome[e] or "timeout"
        complete = outcome == "done"
        events = list(self.events[e])
        if self.contact[e] is not None:
            t, d = self.contact[e]
            events.append(dict(kind="contact", time=t, distance=d))
        samples = [list(s) for s in self.samples[e]]
        for s in samples:
            s[-1] = dict(s[-1], done=True)
        outcomes = []
        for i in range(2):
            sent = dict(payload=0, status=0, ack=0, coverage=0)
            if bytes_sent is not None:
                sent.update(bytes_sent[i])
            a = dict(
                agent=i,
                role=spec["roles"][i],
                success=complete,
                collision=bool(self.hit[e, i]),
                contact=self.contact[e] is not None,
                timeout=outcome == "timeout",
                start_time=0.0,
                finish_time=samples[i][-1]["time"],
                active_seconds=len(self.trajectories[e][i]) * DT,
                goal_gap=0.0,
                components=dict(
                    time=len(self.trajectories[e][i]) * DT, risk=float(self.risk[e, i])
                ),
                bytes=sent,
                idle_seconds=0.0,
                gave_way=[],
                claims_lapsed=[],
                wet_seconds=float(self.wet[e, i]),
                max_energy_residual=0.0,
            )
            if agents is not None:
                a.update(agents[i])
            outcomes.append(a)
        record = dict(
            spec=spec,
            config=dict(dt=DT, sensor_radius=SENSOR, force_limit=FORCE, cruise=CRUISE),
            communication=dict(byte_budget=C.UNBUDGETED),
            arm=arm,
            learning="none",
            agents=outcomes,
            trajectories=self.trajectories[e],
            samples=samples,
            updates=[[], []],
            events=events,
            planner_events=planner_events or [[], []],
            first_cover=[[None if math.isinf(v) else v for v in f] for f in self.first[e]],
            cleaned={str(int(k)): [float(self.cleaned[e, k]), 0] for k in self._cleaned(e)},
            complete=complete,
            semantics="baselines' plant (grl_snam.coph.baselines.plant): CoPH's world, velocity "
            "commands at up to 0.31 m/s through a one-step shield",
        )
        if extra:
            record.update(extra)
        record["metrics"] = C.metrics(record)
        return record

    def _cleaned(self, e):
        return [k for k in range(self.cleaned.shape[1]) if np.isfinite(self.cleaned[e, k])]


# ── what a robot knows of spills ───────────────────────────────────────────────────────────────


class WetMemory:
    """Which nodes a robot believes wet, from its own readings (and, where a method shares them,
    the other's): a reading at or above ``coverage_demo.WET`` makes its nearest node wet, as
    ``coverage_demo.Planner.sense`` decides. A node dries only when the readings within
    :data:`coverage_demo.REACHED` of the node itself are below half that. CoPH's planner dries a
    node on any reading nearest it; at a spill's edge the readings nearest a node then cross the
    threshold both ways as the robot moves, and the node turns wet and dry every few steps (a
    cleaner reading a spill in the next aisle through the wall reversed every second). ``events``
    has a ``wet`` event each time a node turns wet, which the metrics read as when the robot knew
    of a spill."""

    def __init__(self, f):
        self.f = f
        self.wet = {}  # node: dict(first, last, value, source)
        self.dried = {}  # node: when it was found dry
        self.events = []

    def mark_wet(self, node, t, value, source):
        held = self.wet.get(node)
        if held is None:
            self.wet[node] = dict(first=t, last=t, value=value, source=source)
            self.events.append(dict(kind="wet", time=t, node=node, source=source, value=value))
        elif t >= held["last"]:
            held.update(last=t, value=value)

    def mark_dry(self, node, t, source):
        held = self.wet.get(node)
        if held is not None and held["last"] <= t + 1e-9:
            del self.wet[node]
            self.dried[node] = t
            self.events.append(dict(kind="dry", time=t, node=node, source=source))

    def sense(self, points, values, t, near=C.REACHED):
        """Its readings at ``t``: points (n, 2) and values (n,)."""
        best, close = {}, {}
        nodes = self.f.nearest(points)
        for p, n, v in zip(points, nodes, values):
            n, v = int(n), float(v)
            best[n] = max(best.get(n, -math.inf), v)
            if math.dist(p, self.f.nodes[n]) <= near:
                close[n] = max(close.get(n, -math.inf), v)
        for n, v in sorted(best.items()):
            if v >= C.WET:
                self.mark_wet(n, t, v, "sensed")
            elif close.get(n, math.inf) < C.WET / 2:
                self.mark_dry(n, t, "sensed")
