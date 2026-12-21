"""What ``grl-snam ariadne coph`` draws, from an episode's messages (:mod:`grl_snam.coph.feed`).

A :class:`Timeline` takes one arm's messages in any order and answers what each agent looked like
at time ``t`` (:meth:`Timeline.state`): its pose and heading, its stages, its learner (version,
``pi``, damping), its energy ledger, its accepts and rejects, its bytes and the obstacles it knows.
:class:`Floor` draws an arm's floor as an image (corridors, the risk field as a heat map, the
stages and the sensor disc), with numpy only. :func:`log_arrays` lays the arms out as the cars
template's ``.npz`` log, plus the ledger columns. Nothing here needs pycvc_gl or a display.

Nothing here needs torch either, so that a web page (libcvc's ariglx-web, which has no torch)
can play a run back: :data:`CFG` reads ``records.Config`` only when first asked, and a page hands
it the values its run file carries instead (:func:`use_config`); an agent's own risk field is
:func:`risk`, the vendored ``model.risk`` in numpy.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np


class _Config:
    """``records.Config()``'s values, read on first use. ``records`` imports ``model``, which
    imports torch at import time, and both are vendored verbatim, so a page without torch hands
    over the values a run file saved (:func:`use_config`) before anything reads them."""

    values: dict | None = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if _Config.values is None:
            from .records import Config

            _Config.values = asdict(Config())
        try:
            return _Config.values[name]
        except KeyError:
            raise AttributeError(f"records.Config has no {name!r}") from None


#: The learner's default configuration (``records.Config()``), attribute by attribute.
CFG = _Config()


def config_values() -> dict:
    """``records.Config()``'s fields as a dict (what a run file saves). Needs torch."""
    from .records import Config

    return asdict(Config())


def use_config(values) -> None:
    """Read :data:`CFG` from ``values`` (a run file's) rather than from ``records.Config``."""
    _Config.values = dict(values)


#: The ledger's items, in the order the panels and the log show them.
LEDGER = ("work", "heat", "kinetic_change", "shaping", "residual")


@dataclass
class AgentState:
    """One agent at one time (:meth:`Timeline.state`)."""

    agent: int
    t: float
    active: bool
    q: tuple
    v: tuple
    heading: float
    stage: int
    version: int
    done: bool
    policy: tuple
    damping: float
    stages: list
    ledger: dict
    max_residual: float
    accepts: int
    rejects: int
    reasons: Counter
    last_reason: str
    bytes_sent: int
    bytes_received: int
    known: set
    path: float
    outcome: dict | None = None
    track: list = field(default_factory=list)


class _Agent:
    def __init__(self, initial, goal):
        self.initial, self.goal = [float(v) for v in initial], [float(v) for v in goal]
        self.poses = []  # (t, x4, stage, version, done)
        self.steps = []  # (t_end, u, work, heat, kinetic_change, residual, observation_jump)
        self.updates = []  # (t, tick, accepted, reason, shaping_jump, packets, snapshot, stats)
        self.geometry = []  # (t, kind, obstacle)
        self.outcome = None
        self._dirty = False
        self._index = None

    def index(self):
        """Sorted lists and cumulative sums, rebuilt after new messages."""
        if not self._dirty and self._index is not None:
            return self._index
        self.poses.sort(key=lambda p: p[0])
        self.steps.sort(key=lambda s: s[0])
        self.updates.sort(key=lambda u: (u[0], u[1]))
        self.geometry.sort(key=lambda g: g[0])
        q = np.array([p[1][:2] for p in self.poses], float).reshape(-1, 2)
        heading, h = [], math.atan2(self.goal[1] - self.initial[1], self.goal[0] - self.initial[0])
        for p in self.poses:
            vx, vy = p[1][2], p[1][3]
            if vx * vx + vy * vy > 1e-6:
                h = math.atan2(vy, vx)
            heading.append(h)
        steps = np.array([s[2:] for s in self.steps], float).reshape(-1, 5)
        jumps = np.array([u[4] if u[2] else 0.0 for u in self.updates], float)
        self._index = dict(
            pose_t=[p[0] for p in self.poses],
            path=(
                np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
                if len(q)
                else np.zeros(0)
            ),
            heading=heading,
            step_t=[s[0] for s in self.steps],
            step_sum=np.cumsum(steps, axis=0),
            step_max=np.maximum.accumulate(np.abs(steps[:, 3])) if len(steps) else np.zeros(0),
            update_t=[u[0] for u in self.updates],
            jump_sum=np.cumsum(jumps),
            accepts=np.cumsum([1 if u[2] else 0 for u in self.updates]),
            geometry_t=[g[0] for g in self.geometry],
        )
        self._dirty = False
        return self._index


#: The agents' drawn body, for contacts: a round robot 0.30 m in radius, in every demo.
ROBOT_RADIUS = 0.30

#: The longest step between two recorded poses that :meth:`Timeline.state` (``smooth``) draws as
#: a slide (m). A robot moves about 0.04 m a boundary; a longer step is a jump and is drawn as one.
SMOOTH_STEP = 1.0


class Timeline:
    """One arm of one episode, built from :mod:`~grl_snam.coph.feed` messages."""

    def __init__(self, demo, spec, arm, *, label=None):
        self.demo, self.spec, self.arm = demo, spec, arm
        self.label = label or arm
        self.agents = [_Agent(spec["initials"][i][:2], spec["goals"][i]) for i in range(2)]
        self.packets = {}  # identity -> (sender, recipient, sender_q, bytes, timestamp)
        self.deliveries = []  # (t, sender, receiver, identity, bytes, accepted, reason)
        self.messages = 0
        # Demo 2c (coverage): goals and what each robot knew of the spills, per agent; the
        # spills; the coverage messages delivered; the episode's metrics once it ends.
        self.goals = [[], []]  # (t, [x, y], mode, reason)
        self.knowledge = [[], []]  # (t, [x, y], kind, source)
        self.spills = {}  # id -> dict(time, x, y, sigma, amplitude, cleaned, by)
        self.coverage = []  # (t, sender, receiver, identity, bytes, sender_q, claim)
        self.metrics = None
        self._cover = {}

    # ── input ──────────────────────────────────────────────────────────────────────────────

    def ingest(self, messages):
        for m in messages:
            kind = m[0]
            if kind == "pose":
                _, i, t, x, stage, version, done = m
                self.agents[i].poses.append((t, x, stage, version, done))
            elif kind == "step":
                _, i, t, u, work, heat, dke, residual, jump = m
                self.agents[i].steps.append((t, u, work, heat, dke, residual, jump))
            elif kind == "packet":
                _, identity, sender, recipient, q, nbytes, stamp = m
                self.packets[identity] = (sender, recipient, q, nbytes, stamp)
            elif kind == "update":
                _, i, t, tick, accepted, reason, jump, packets, snap, *stats = m
                stats = stats[0] if stats else {}
                self.agents[i].updates.append(
                    (t, tick, accepted, reason, jump, packets, snap, stats)
                )
                for identity in packets:
                    sender, _, _, nbytes, _ = self.packets[identity]
                    self.deliveries.append((t, sender, i, identity, nbytes, accepted, reason))
            elif kind == "geometry":
                _, i, t, k, obstacle = m
                self.agents[i].geometry.append((t, k, tuple(obstacle)))
            elif kind == "goal":
                _, i, t, xy, mode, reason = m
                self.goals[i].append((t, xy, mode, reason))
            elif kind == "known":
                _, i, t, xy, k, source = m
                self.knowledge[i].append((t, xy, k, source))
            elif kind == "spill":
                _, k, t, (x, y, sigma, amplitude) = m
                held = self.spills.setdefault(k, dict(cleaned=None, by=None))
                held.update(id=k, time=t, x=x, y=y, sigma=sigma, amplitude=amplitude)
            elif kind == "cleaned":
                _, k, t, agent = m
                self.spills.setdefault(k, dict(id=k)).update(cleaned=t, by=agent)
            elif kind == "coverage":
                _, identity, sender, recipient, q, nbytes, t, claim = m
                self.coverage.append((t, sender, recipient, identity, nbytes, q, claim))
            elif kind == "metrics":
                self.metrics = m[1]
            elif kind == "outcome":
                _, i, success, collision, start, finish, gap, cost, parts, nbytes = m
                self.agents[i].outcome = dict(
                    success=success,
                    collision=collision,
                    start_time=start,
                    finish_time=finish,
                    goal_gap=gap,
                    cost=cost,
                    components=parts,
                    bytes=nbytes,
                )
            else:
                raise ValueError(f"unknown message {kind!r}")
            if kind in ("pose", "step", "update", "geometry", "outcome", "goal", "known"):
                self.agents[m[1]]._dirty = True
            self.messages += 1
        self.deliveries.sort(key=lambda d: (d[0], d[2], d[3]))
        for g in self.goals:
            g.sort(key=lambda e: e[0])
        for k in self.knowledge:
            k.sort(key=lambda e: e[0])
        self.coverage.sort(key=lambda d: (d[0], d[2], d[3]))
        self._cover.clear()
        return self

    @classmethod
    def from_episode(cls, demo, record, *, label=None):
        """A finished episode (a T1 episode file's record)."""
        from .feed import messages

        arm = record.get("arm", record.get("spec", {}).get("arm"))
        return cls(demo, record["spec"], arm, label=label).ingest(messages(record))

    # ── queries ────────────────────────────────────────────────────────────────────────────

    @property
    def finished(self):
        return all(a.outcome is not None for a in self.agents)

    @property
    def duration(self):
        """The latest control boundary of either agent (0 before any)."""
        return max((a.index()["pose_t"][-1] for a in self.agents if a.poses), default=0.0)

    def start(self, i):
        return self.spec.get("start_seconds", [0.0, 0.0])[i]

    def encounters(self):
        """When the two agents' drawn bodies overlapped: at every boundary once both are active,
        each agent where its last boundary left it (an agent that has finished stays where it
        stopped, as it is drawn).

        Returns ``dict(contacts=[(start, end, closest)], closest=d)``: each contact's first and
        last boundary and the centres' closest distance in it, and the closest distance over the
        run (None before both are active). Nothing in CoPH stops two agents overlapping, so this
        is the honest count: demo 2a's agents are points, and demo 2c's robots avoid each other
        only through their safety layer."""
        key = (len(self.agents[0].poses), len(self.agents[1].poses))
        if getattr(self, "_encounters", (None,))[0] == key:
            return self._encounters[1]
        found = self._encounter()
        self._encounters = (key, found)
        return found

    def _encounter(self):
        a, b = (ag.index() for ag in self.agents)
        if not a["pose_t"] or not b["pose_t"]:
            return dict(contacts=[], closest=None)
        begin = max(a["pose_t"][0], b["pose_t"][0])
        times = sorted({t for t in a["pose_t"] + b["pose_t"] if t >= begin - 1e-9})
        both = [
            (
                t,
                bisect.bisect_right(a["pose_t"], t + 1e-9) - 1,
                bisect.bisect_right(b["pose_t"], t + 1e-9) - 1,
            )
            for t in times
        ]
        contacts, closest, run = [], None, None
        for t, i, j in both:
            p, q = np.array(self.agents[0].poses[i][1][:2]), np.array(
                self.agents[1].poses[j][1][:2]
            )
            centres = float(np.linalg.norm(p - q))
            touching = centres < 2 * ROBOT_RADIUS
            closest = centres if closest is None else min(closest, centres)
            if touching:
                run = [t, t, centres] if run is None else [run[0], t, min(run[2], centres)]
            elif run is not None:
                contacts.append(tuple(run))
                run = None
        if run is not None:
            contacts.append(tuple(run))
        return dict(contacts=contacts, closest=closest)

    def state(self, i, t, *, track=False, smooth=False):
        """Agent ``i`` at time ``t``: the last boundary at or before ``t`` (before its first, its
        start pose, inactive).

        With ``smooth``, where it is drawn: its position, velocity, heading and path length move
        on towards the next boundary in proportion to ``t``'s place between the two, so a robot
        recorded every 0.12 s glides rather than steps. Everything else (stage, learner, ledger,
        what it knows) is still the last boundary's."""
        a = self.agents[i]
        ix = a.index()
        k = bisect.bisect_right(ix["pose_t"], t + 1e-9) - 1
        if k < 0:
            x, stage, version, done = a.initial + [0.0, 0.0], 0, 0, False
            heading = ix["heading"][0] if ix["heading"] else 0.0
            path = 0.0
        else:
            _, x, stage, version, done = a.poses[k]
            heading, path = ix["heading"][k], float(ix["path"][k])
            if smooth and k + 1 < len(a.poses):
                x, heading, path = _between(a, ix, k, t, x, heading, path)
        s = bisect.bisect_right(ix["step_t"], t + 1e-9) - 1
        sums = ix["step_sum"][s] if s >= 0 else np.zeros(5)
        u = bisect.bisect_right(ix["update_t"], t + 1e-9) - 1
        if u >= 0:
            snap = a.updates[u][6]
            policy, damping, stages = tuple(snap["policy"]), snap["damping"], snap["stages"]
            accepts = int(ix["accepts"][u])
            rejects = u + 1 - accepts
            reasons = Counter(x[3] for x in a.updates[: u + 1])
            last_reason, jumps = a.updates[u][3], float(ix["jump_sum"][u])
        else:
            policy, damping, stages = tuple(CFG.policy_initial), CFG.damping_initial, []
            accepts = rejects = 0
            reasons, last_reason, jumps = Counter(), "", 0.0
        g = bisect.bisect_right(ix["geometry_t"], t + 1e-9)
        known = {o for _, _, o in a.geometry[:g]}
        sent = sum(d[4] for d in self.deliveries if d[0] <= t + 1e-9 and d[1] == i)
        received = sum(d[4] for d in self.deliveries if d[0] <= t + 1e-9 and d[2] == i)
        return AgentState(
            agent=i,
            t=t,
            active=k >= 0,
            q=(float(x[0]), float(x[1])),
            v=(float(x[2]), float(x[3])),
            heading=heading,
            stage=int(stage),
            version=int(version),
            done=bool(done),
            policy=policy,
            damping=float(damping),
            stages=stages,
            ledger=dict(
                work=float(sums[0]),
                heat=float(sums[1]),
                kinetic_change=float(sums[2]),
                shaping=float(sums[4]) + jumps,
                residual=float(sums[3]),
            ),
            max_residual=float(ix["step_max"][s]) if s >= 0 else 0.0,
            accepts=accepts,
            rejects=rejects,
            reasons=reasons,
            last_reason=last_reason,
            bytes_sent=int(sent),
            bytes_received=int(received),
            known=known,
            path=path,
            outcome=a.outcome if a.outcome is not None and k == len(a.poses) - 1 else None,
            track=[p[1][:2] for p in a.poses[: k + 1]] if track else [],
        )

    def deliveries_between(self, t0, t1):
        """Packets delivered in ``(t0, t1]``."""
        return [d for d in self.deliveries if t0 < d[0] <= t1 + 1e-9]

    def times(self):
        """Every control boundary of either agent, sorted."""
        return sorted({p[0] for a in self.agents for p in a.poses})

    def doors(self):
        """The episode's doors (crossing): ``{row: slab}``."""
        return {k: tuple(v) for k, v in self.spec.get("doors", {}).items()}

    # ── demo 2c (coverage) ─────────────────────────────────────────────────────────────────

    def goal(self, i, t):
        """Robot ``i``'s goal at ``t``: ``(xy, mode, reason)``, or None before its first."""
        g = self.goals[i]
        k = bisect.bisect_right([e[0] for e in g], t + 1e-9) - 1
        return (g[k][1], g[k][2], g[k][3]) if k >= 0 else None

    def first_cover(self, i):
        """When robot ``i`` first covered each coverage cell, from its poses (inf where it has
        not), as the runner counts it (:func:`grl_snam.coph.floor.first_cover`)."""
        a = self.agents[i]
        a.index()
        key = (i, len(a.poses))
        if key not in self._cover:
            from .floor import first_cover

            self._cover[key] = first_cover(self.spec, [(p[0], p[1]) for p in a.poses])
        return self._cover[key]

    def covered(self, t):
        """The cells each robot had covered by ``t``: two boolean masks over the cells."""
        return [self.first_cover(i) <= t + 1e-9 for i in range(2)]

    def spills_at(self, t):
        """The spills out at ``t`` (appeared, not yet cleaned), and those cleaned by then."""
        out, gone = [], []
        for s in sorted(self.spills.values(), key=lambda s: s["id"]):
            if "time" not in s or s["time"] > t + 1e-9:
                continue
            (gone if s.get("cleaned") is not None and s["cleaned"] <= t + 1e-9 else out).append(s)
        return out, gone

    def risk_at(self, points, t):
        """The true risk at ``points`` at ``t``: the background and the spills out then."""
        from .floor import spill_risk

        out, _ = self.spills_at(t)
        return spill_risk(out, points, t)

    def coverage_between(self, t0, t1):
        """Coverage messages delivered in ``(t0, t1]``."""
        return [d for d in self.coverage if t0 < d[0] <= t1 + 1e-9]

    def idle(self, i, t):
        """How long robot ``i`` had patrolled or idled by ``t`` (nothing it knew of left to do),
        up to the episode's end."""
        total, g = 0.0, self.goals[i]
        t = min(t, self.duration)
        for k, (t0, _, mode, _) in enumerate(g):
            if t0 > t + 1e-9:
                break
            if mode in ("patrol", "idle"):
                end = g[k + 1][0] if k + 1 < len(g) else math.inf
                total += max(0.0, min(end, t) - t0)
        return total

    def coverage_bytes(self, i, t):
        """Coverage-message bytes robot ``i`` had sent by ``t``."""
        return sum(d[4] for d in self.coverage if d[0] <= t + 1e-9 and d[1] == i)

    def coverage_state(self, t):
        """What the floor looked like at ``t``: cells covered (by either, by each, by both, as
        fractions of the floor), and spills out, cleaned and in all."""
        c0, c1 = self.covered(t)
        n = max(len(c0), 1)
        out, gone = self.spills_at(t)
        return dict(covered=float((c0 | c1).sum() / n), each=(float(c0.sum() / n),
                    float(c1.sum() / n)), both=float((c0 & c1).sum() / n), spills_out=len(out),
                    spills_cleaned=len(gone), spills=len(self.spec.get("spills", [])))  # fmt: skip


# ── the floor ──────────────────────────────────────────────────────────────────────────────────


def _between(a, ix, k, t, x, heading, path):
    """Agent ``a``'s pose ``k`` (``x``, ``heading``, ``path``) moved on towards pose ``k + 1`` by
    how far ``t`` is between their times: unchanged where the step is longer than
    :data:`SMOOTH_STEP`."""
    t0, (t1, x1) = a.poses[k][0], a.poses[k + 1][:2]
    if t1 <= t0 or math.hypot(x1[0] - x[0], x1[1] - x[1]) > SMOOTH_STEP:
        return x, heading, path
    f = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    x = [float(x[j]) + f * (float(x1[j]) - float(x[j])) for j in range(4)]
    turn = (ix["heading"][k + 1] - heading + math.pi) % (2 * math.pi) - math.pi
    return x, heading + f * turn, path + f * (float(ix["path"][k + 1]) - path)


def bounds(spec, margin=1.0):
    """``(x0, x1, y0, y1)``: the corridor network with ``margin`` metres around it."""
    nodes = np.asarray(spec["network_nodes"], float)
    return (
        float(nodes[:, 0].min() - margin),
        float(nodes[:, 0].max() + margin),
        float(nodes[:, 1].min() - margin),
        float(nodes[:, 1].max() + margin),
    )


#: The heat map's colours, low to high: the corridor's floor, amber, deep red.
_STOPS = np.array([[0.84, 0.83, 0.79], [0.97, 0.66, 0.24], [0.62, 0.08, 0.10]])
_OFF = np.array([0.17, 0.19, 0.21])  # off the corridor network
#: Demo 2c's floor: cells covered by the cleaner only, the avoider only, and both (the overlap),
#: each blended over the floor's colour by its alpha.
_COVER = ((np.array([0.93, 0.45, 0.13]), 0.62), (np.array([0.16, 0.47, 0.85]), 0.62),
          (np.array([0.45, 0.16, 0.58]), 0.78))  # fmt: skip
_BLOCK_LINE = 0.82  # the 1 m blocks' edges, darkened by this factor


def heat(values, vmax):
    """``values`` (h, w) in 0..vmax as RGB in 0..1, through :data:`_STOPS`."""
    s = np.clip(np.nan_to_num(values, nan=0.0) / max(vmax, 1e-9), 0.0, 1.0) * 2.0
    lo = np.minimum(s.astype(int), 1)
    f = (s - lo)[..., None]
    return _STOPS[lo] * (1 - f) + _STOPS[lo + 1] * f


def risk(q, weights, centers, width, residual=None):
    """The vendored ``model.risk`` in numpy (float64), on points ``q`` (n, 2): softplus of a
    Gaussian RBF expansion, plus a stage's local residual (Wendland C2 kernels) when it has one,
    over 4. It equals the torch original to rounding, and needs no torch."""
    q, c = np.asarray(q, float), np.asarray(centers, float)
    raw = np.exp(-0.5 * (((q[:, None, :] - c) / width) ** 2).sum(-1)) @ np.asarray(weights, float)
    if residual is not None and residual.get("coefficients"):
        rc = np.asarray(residual["centers"], float)
        squared = (((q[:, None, :] - rc) / residual["radius"]) ** 2).sum(-1)
        d = np.sqrt(np.maximum(squared, 1e-24))
        value = 1 - 10 * squared + 20 * squared * d - 15 * squared**2 + 4 * squared**2 * d
        raw = raw + np.where(squared < 1, value, 0.0) @ np.asarray(residual["coefficients"], float)
    return np.logaddexp(0.0, raw) / 4


@dataclass
class Patch:
    """An overlay's pixels inside a window of a :class:`Floor`: ``mask`` (h, w) at rows
    ``y0..``, columns ``x0..``, so drawing it touches the window, not the whole floor."""

    y0: int
    x0: int
    mask: np.ndarray


def _differ(old, new):
    """The rows and columns ``(r0, r1, c0, c1)`` bounding where two heat layers (keep, tint)
    differ, or None where they are the same."""
    diff = (old[0] != new[0])[..., 0] | (old[1] != new[1]).any(axis=-1)
    rows, cols = np.flatnonzero(diff.any(axis=1)), np.flatnonzero(diff.any(axis=0))
    if not len(rows):
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


class Floor:
    """An arm's floor as an image: the corridors, a risk field as a heat map over them, and
    overlays. Row 0 is the south edge (``y0``), column 0 the west edge (``x0``).

    The corridors and the true risk field come from the episode's ``world`` (which needs the
    vendored demos, so torch), or, already sampled on this floor's grid, from a run file
    (``corridor`` and ``truth``)."""

    def __init__(self, spec, world=None, px_per_m=32, *, corridor=None, truth=None):
        self.spec, self.px = spec, px_per_m
        self.x0, self.x1, self.y0, self.y1 = bounds(spec)
        self.w = int(round((self.x1 - self.x0) * px_per_m))
        self.h = int(round((self.y1 - self.y0) * px_per_m))
        xs = self.x0 + (np.arange(self.w) + 0.5) / px_per_m
        ys = self.y0 + (np.arange(self.h) + 0.5) / px_per_m
        self.points = np.stack(np.meshgrid(xs, ys), axis=-1)  # (h, w, 2)
        if corridor is None:
            from .maze_geometry import distance_to_network

            nodes = [tuple(n) for n in spec["network_nodes"]]
            edges = [tuple(e) for e in spec["network_edges"]]
            d = distance_to_network(self.points, nodes=nodes, edges=edges)
            corridor = d <= spec["corridor_radius"]
        self.corridor = np.asarray(corridor, bool).reshape(self.h, self.w)
        if truth is None and world is not None:
            truth = world.risk_truth(self.points)
        self.truth = None if truth is None else np.asarray(truth, float).reshape(self.h, self.w)
        #: A scale both the truth and an agent's field share (demo 2c: its spills' peak).
        self.vmax = max(float(np.max(self.truth)) if self.truth is not None else 0.0, 0.25)
        spills = spec.get("spills") or []
        if spills:
            self.vmax = max(self.vmax, max(float(s["amplitude"]) for s in spills))
        self._cells = None
        self._ground = None  # coverage_base's floor before coverage: (rgb, inside, block edges)
        self._heat_layers = {}  # id(field) -> (field, keep, tint): coverage_base's heat maps
        self._heat_windows = {}  # (id(old), id(new)) -> (old, new, where their heat maps differ)
        self._painted = None  # coverage_image's [field, covered by each robot, image]
        self._cell_windows = {}  # cell -> its pixels: (r0, r1, c0, c1, mask in that window)

    def agent_risk(self, stages):
        """An agent's own risk field ``r`` over its kept stages (the newest stage wins where they
        overlap), NaN where it has none."""
        r = np.full(self.points.shape[:2], np.nan)
        for s in sorted(stages, key=lambda s: s["id"]):
            x0, x1, y0, y1 = s["bounds"]
            mask = (
                (self.points[..., 0] >= x0)
                & (self.points[..., 0] <= x1)
                & (self.points[..., 1] >= y0)
                & (self.points[..., 1] <= y1)
            )
            if not mask.any():
                continue
            r[mask] = risk(
                self.points[mask], s["weights"], s["centers"], CFG.rbf_width,
                s.get("local_residual"),
            )  # fmt: skip
        return r

    def cells_field(self, cells, half=0.11):
        """A field of route-field cells, (n, 3) x, y and value each (a robot's carried route
        memory, :mod:`grl_snam.coph.hazard_series`): each cell's value over the square ``half``
        either side of it (CoPH's cells are about 0.2 m apart), NaN where there is none."""
        r = np.full((self.h, self.w), np.nan)
        for x, y, v in np.asarray(cells, float).reshape(-1, 3):
            c0 = max(int(np.floor((x - half - self.x0) * self.px)), 0)
            c1 = min(int(np.ceil((x + half - self.x0) * self.px)), self.w)
            r0 = max(int(np.floor((y - half - self.y0) * self.px)), 0)
            r1 = min(int(np.ceil((y + half - self.y0) * self.px)), self.h)
            if c0 < c1 and r0 < r1:
                r[r0:r1, c0:c1] = v
        return r

    def base(self, field=None):
        """The floor without overlays, as uint8 RGB (h, w, 3): ``field`` (h, w) as a heat map on
        the corridors (where it is not NaN), the corridors' floor colour elsewhere on them."""
        rgb = np.empty(self.points.shape[:2] + (3,))
        rgb[:] = _OFF
        floor = heat(field, self.vmax) if field is not None else _STOPS[0]
        known = self.corridor & ~np.isnan(field) if field is not None else self.corridor
        rgb[self.corridor] = _STOPS[0]
        rgb[known] = floor[known] if field is not None else _STOPS[0]
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def compose(self, base, overlays=()):
        """``base`` (from :meth:`base`) with the overlays blended on, a new uint8 image. Each
        overlay is ``(patch, rgb, alpha)``: a :class:`Patch`, or a mask over the whole floor."""
        out = base.copy()
        for patch, colour, alpha in overlays:
            if isinstance(patch, Patch):
                h, w = patch.mask.shape
                window, mask = out[patch.y0 : patch.y0 + h, patch.x0 : patch.x0 + w], patch.mask
            else:
                window, mask = out, patch
            if not mask.any():
                continue
            blend = window[mask] / 255.0 * (1 - alpha) + np.asarray(colour) * alpha
            window[mask] = (np.clip(blend, 0, 1) * 255).astype(np.uint8)
        return out

    def image(self, field=None, overlays=()):
        """The floor as uint8 RGB (h, w, 3): :meth:`base` with ``overlays`` (:meth:`compose`)."""
        return self.compose(self.base(field), overlays)

    # ── demo 2c (coverage) ─────────────────────────────────────────────────────────────────

    def cells(self):
        """Per pixel, the coverage cell it lies in (demo 2c's ``spec["coverage"]``), -1 outside
        the coverage area."""
        if self._cells is None:
            c = self.spec.get("coverage")
            if c is None:
                self._cells = np.full(self.points.shape[:2], -1)
            else:
                col = np.floor((self.points[..., 0] - c["x0"]) / c["cell"]).astype(int)
                row = np.floor((self.points[..., 1] - c["y0"]) / c["cell"]).astype(int)
                ok = (col >= 0) & (col < c["cols"]) & (row >= 0) & (row < c["rows"])
                self._cells = np.where(ok, row * c["cols"] + col, -1)
        return self._cells

    def coverage_base(self, covered, field=None):
        """Demo 2c's floor without overlays, uint8 RGB: the cells each robot has covered (the
        cleaner's orange, the avoider's blue, both purple) with the 1 m blocks' edges, and
        ``field`` (the true risk now, or a robot's own ``r``; NaN where none) as a heat map over
        them, transparent where it is dry.

        A viewer redraws this each time a robot covers a cell, so what does not change with the
        coverage is kept: the floor before coverage and its block edges, and the heat maps'
        colours (:meth:`heat_layer`; the same array again reuses them)."""
        layer = self.heat_layer(field) if field is not None else None
        return self._paint(covered[0], covered[1], layer, 0, self.h, 0, self.w)

    def _paint(self, a, b, layer, r0, r1, c0, c1):
        """coverage_base's pixels in rows ``r0:r1`` and columns ``c0:c1``, covered by the cleaner
        (``a``) and the avoider (``b``), under the heat map ``layer`` (keep, tint; or None)."""
        rgb0, inside, edge = self._ground_layers()
        win = (slice(r0, r1), slice(c0, c1))
        ins = inside[win]
        idx = np.where(ins, self.cells()[win], 0)
        a = np.asarray(a, bool)[idx] & ins
        b = np.asarray(b, bool)[idx] & ins
        rgb = rgb0[win].copy()
        for mask, (colour, alpha) in zip((a & ~b, b & ~a, a & b), _COVER):
            rgb[mask] = rgb[mask] * (1 - alpha) + colour * alpha
        if edge is not None:
            rgb[edge[win]] *= _BLOCK_LINE
        if layer is not None:
            keep, tint = layer
            rgb = rgb * keep[win] + tint[win]
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def coverage_image(self, covered, field=None):
        """:meth:`coverage_base`, kept up to date: the last call's image with only what changed
        since repainted, so a robot covering a cell costs that cell's pixels, not the floor's,
        and another ``field`` (a spill came or was cleaned) the pixels where its heat map differs
        from the last one's (:meth:`heat_layer` it ahead to spare that frame the colouring). The
        same pixels as :meth:`coverage_base`; the image is read-only and changes at the next
        call."""
        a = np.asarray(covered[0], bool)
        b = np.asarray(covered[1], bool)
        held = self._painted
        if (held is None or held[1].shape != a.shape
                or (held[0] is not field and (held[0] is None or field is None))):  # fmt: skip
            held = self._painted = [field, a.copy(), b.copy(), self.coverage_base((a, b), field)]
        else:
            layer = self.heat_layer(field) if field is not None else None
            if held[0] is not field:
                window = self.heat_window(held[0], field)
                if window is not None:
                    r0, r1, c0, c1 = window
                    held[3][r0:r1, c0:c1] = self._paint(a, b, layer, r0, r1, c0, c1)
                held[0] = field
            changed = np.flatnonzero((a != held[1]) | (b != held[2]))
            if len(changed):
                rgb0, _, edge = self._ground_layers()
                for j in changed:
                    self._repaint(held[3], int(j), bool(a[j]), bool(b[j]), rgb0, edge, layer)
                held[1][:] = a
                held[2][:] = b
        image = held[3].view()
        image.flags.writeable = False
        return image

    def _repaint(self, image, j, a, b, rgb0, edge, layer):
        """Cell ``j``'s pixels of ``image`` as :meth:`coverage_base` paints them, covered by the
        cleaner (``a``) and the avoider (``b``), under the heat map ``layer`` (keep, tint)."""
        r0, r1, c0, c1, mask = self._cell_window(j)
        rgb = rgb0[r0:r1, c0:c1][mask]
        for on, (colour, alpha) in zip((a and not b, b and not a, a and b), _COVER):
            if on:
                rgb = rgb * (1 - alpha) + colour * alpha
        if edge is not None:
            rgb[edge[r0:r1, c0:c1][mask]] *= _BLOCK_LINE
        if layer is not None:
            keep, tint = layer
            rgb = rgb * keep[r0:r1, c0:c1][mask] + tint[r0:r1, c0:c1][mask]
        image[r0:r1, c0:c1][mask] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def _cell_window(self, j):
        """Coverage cell ``j``'s pixels: the window ``(r0, r1, c0, c1)`` about it and which of the
        window's pixels are the cell's."""
        held = self._cell_windows.get(j)
        if held is None:
            c = self.spec["coverage"]
            row, col = divmod(j, c["cols"])
            x0, y0 = c["x0"] + col * c["cell"], c["y0"] + row * c["cell"]
            r0, r1, c0, c1 = self._window(x0, x0 + c["cell"], y0, y0 + c["cell"])
            held = self._cell_windows[j] = (r0, r1, c0, c1, self.cells()[r0:r1, c0:c1] == j)
        return held

    def _ground_layers(self):
        """coverage_base's parts that never change: the floor's colours before any coverage,
        which pixels are in the coverage area, and the 1 m blocks' edges (None without a
        coverage area)."""
        if self._ground is None:
            inside = self.cells() >= 0
            rgb = np.empty(self.points.shape[:2] + (3,))
            rgb[:] = _OFF
            rgb[self.corridor] = _STOPS[0]
            edge = None
            c = self.spec.get("coverage")
            if c is not None:
                fx = (self.points[..., 0] - c["x0"]) % 1.0
                fy = (self.points[..., 1] - c["y0"]) % 1.0
                edge = inside & (
                    (np.minimum(fx, 1 - fx) * self.px < 0.5)
                    | (np.minimum(fy, 1 - fy) * self.px < 0.5)
                )
            self._ground = (rgb, inside, edge)
        return self._ground

    #: How many fields' heat maps :meth:`heat_layer` keeps (a demo 2c run has a field for each
    #: set of spills out at once, seven at most an arm), and how many changes of field
    #: :meth:`heat_window` keeps.
    HEAT_LAYERS = 32
    #: A heat level below this draws as none: its tint is under a 255th of a colour. A spill's
    #: Gaussian reaches every pixel (1e-10 at 17 m), and the dry floor's risk is the map's zero,
    #: so without it a spill coming would change every pixel's heat map, invisibly, and
    #: coverage_image would repaint the whole floor rather than about the spill.
    FAINT = 1e-5

    def heat_layer(self, field):
        """``field``'s heat map over the corridors, to blend as ``rgb * keep + tint`` (keep is
        1 - alpha, tint the colours times alpha). Kept for each field (the same array object),
        since the spills, and so the field, change far less often than the coverage, and come
        back: a viewer computes each set of spills' ahead (``View``), so the frame a spill comes
        or is cleaned does not."""
        held = self._heat_layers.get(id(field))
        if held is None or held[0] is not field:
            if len(self._heat_layers) >= self.HEAT_LAYERS:
                self._heat_layers.pop(next(iter(self._heat_layers)))
            f = np.nan_to_num(np.asarray(field, float), nan=0.0)
            level = np.clip((f - 0.02) / max(self.vmax - 0.02, 1e-9), 0.0, 1.0)
            level[level < self.FAINT] = 0.0
            alpha = (0.9 * np.sqrt(level) * self.corridor)[..., None]
            held = self._heat_layers[id(field)] = (field, 1 - alpha, heat(f, self.vmax) * alpha)
        return held[1], held[2]

    def heat_window(self, old, new):
        """The rows and columns ``(r0, r1, c0, c1)`` bounding where fields ``old`` and ``new``'s
        heat maps differ, None where they draw the same; kept for each pair, so a viewer can
        work out the run's changes ahead (``View``)."""
        key = (id(old), id(new))
        held = self._heat_windows.get(key)
        if held is None or held[0] is not old or held[1] is not new:
            if len(self._heat_windows) >= self.HEAT_LAYERS:
                self._heat_windows.pop(next(iter(self._heat_windows)))
            window = _differ(self.heat_layer(old), self.heat_layer(new))
            held = self._heat_windows[key] = (old, new, window)
        return held[2]

    def _window(self, x0, x1, y0, y1):
        """The rows and columns whose pixel centres can lie in ``[x0, x1] x [y0, y1]`` (with a
        pixel to spare), clipped to the floor."""
        c0 = max(int(math.floor((x0 - self.x0) * self.px)) - 1, 0)
        c1 = min(int(math.ceil((x1 - self.x0) * self.px)) + 1, self.w)
        r0 = max(int(math.floor((y0 - self.y0) * self.px)) - 1, 0)
        r1 = min(int(math.ceil((y1 - self.y0) * self.px)) + 1, self.h)
        return r0, max(r1, r0), c0, max(c1, c0)

    def ring(self, centre, radius, width_px=1.5):
        """The circle of ``radius`` about ``centre``, ``width_px`` wide, as a :class:`Patch`."""
        cx, cy = float(centre[0]), float(centre[1])
        reach = radius + width_px / self.px
        r0, r1, c0, c1 = self._window(cx - reach, cx + reach, cy - reach, cy + reach)
        d = np.linalg.norm(self.points[r0:r1, c0:c1] - np.array([cx, cy]), axis=-1)
        return Patch(r0, c0, np.abs(d - radius) <= width_px / self.px)

    def outline(self, rect, width_px=1.5):
        """The rectangle ``(x0, x1, y0, y1)``'s edges, ``width_px`` wide, as a :class:`Patch`."""
        x0, x1, y0, y1 = rect
        e = width_px / self.px
        r0, r1, c0, c1 = self._window(x0 - e, x1 + e, y0 - e, y1 + e)
        p = self.points[r0:r1, c0:c1]
        inside = (p[..., 0] >= x0 - e) & (p[..., 0] <= x1 + e)
        inside &= (p[..., 1] >= y0 - e) & (p[..., 1] <= y1 + e)
        near = (np.abs(p[..., 0] - x0) <= e) | (np.abs(p[..., 0] - x1) <= e)
        near |= (np.abs(p[..., 1] - y0) <= e) | (np.abs(p[..., 1] - y1) <= e)
        return Patch(r0, c0, inside & near)


# ── the log ────────────────────────────────────────────────────────────────────────────────────

#: The cars template's per-tick fields (pycvc_gl.cars.LOG_FIELDS), in its order.
# ── what the learners measured ─────────────────────────────────────────────────────────────────

#: :func:`learning`'s series: one value per update.
LEARNING = ("t", "version", "accepted", "field_before", "field_proposed", "field_heldout",
            "plant_heldout", "replay", "gradient_norm", "pi_risk", "pi_barrier", "damping",
            "error_seen", "error_seen_lo", "error_seen_hi", "error_unseen")  # fmt: skip


def _num(x):
    return math.nan if x is None else float(x)


def field_error(floor, stages, seen, truth=None):
    """How far an agent's own field is from the truth over the corridor cells of ``floor`` that
    its kept stages cover (the newest stage wins where they overlap): the mean, 10th and 90th
    percentile of ``|r - r_true|`` where it has sensed (``seen``, a mask over ``floor.points``),
    and the mean elsewhere. NaN where there are no such cells. ``truth`` stands in for the floor's
    own (demo 2c's changes with its spills)."""
    r = floor.agent_risk(stages)
    covered = floor.corridor & ~np.isnan(r)
    truth = floor.truth if truth is None else truth
    if truth is None:
        return (math.nan,) * 4
    e = np.abs(r - truth)
    a, b = e[covered & seen], e[covered & ~seen]
    if not a.size:
        return (math.nan, math.nan, math.nan, float(b.mean()) if b.size else math.nan)
    return (float(a.mean()), float(np.percentile(a, 10)), float(np.percentile(a, 90)),
            float(b.mean()) if b.size else math.nan)  # fmt: skip


def learning(timeline, agent, floor=None, until=None):
    """What one agent's learner measured at each of its updates, up to time ``until`` (all of them
    when None), as arrays named by :data:`LEARNING`.

    - ``field_heldout`` and ``plant_heldout``: the held-out field and plant losses of the model in
      force after the update. They are measured on the learner's validation records, which its
      gate compares: the gate's ``after`` when it accepted, ``before`` when it did not.
      ``field_before`` is the model's it started from, and ``field_proposed`` the
      proposal's either way.
    - ``replay``: the replay cost after the update's line search, NaN where it could not replay.
    - ``pi_risk``, ``pi_barrier`` and ``damping``: the learner after the update.
    - ``error_seen`` (with its 10th and 90th percentiles) and ``error_unseen``, with ``floor`` (a
      coarse :class:`Floor` built with the world): :func:`field_error` after the update, where
      the agent has sensed being the cells within its sensor radius of the poses so far. A floor
      at 4 px/m costs about 2k risk evaluations an update; each update's value is kept.
    """
    a = timeline.agents[agent]
    a.index()  # sorts the poses and updates
    cache = a.__dict__.setdefault("_field_error", {})
    seen = np.zeros(floor.points.shape[:2], bool) if floor is not None else None
    radius2, poses, k = CFG.sensor_radius**2, a.poses, 0
    rows = []
    for u in a.updates:
        t, tick, accepted, snap = u[0], u[1], u[2], u[6]
        if until is not None and t > until + 1e-9:
            break
        stats = u[7] if len(u) > 7 else {}
        before, after = _num(stats.get("field_before")), _num(stats.get("field_after"))
        plant = _num(stats.get("plant_after" if accepted else "plant_before"))
        err = (math.nan,) * 4
        if floor is not None:
            while k < len(poses) and poses[k][0] <= t + 1e-9:
                d = floor.points - np.asarray(poses[k][1][:2])
                seen |= (d * d).sum(-1) <= radius2
                k += 1
            key = (t, tick, id(floor))
            if key not in cache:
                truth = timeline.risk_at(floor.points, t) if timeline.spills else None
                cache[key] = field_error(floor, snap["stages"], seen, truth)
            err = cache[key]
        rows.append((
            t, snap["version"], float(accepted), before, after, after if accepted else before,
            plant,
            _num(stats.get("replay_after")), _num(stats.get("gradient_norm")), *snap["policy"],
            snap["damping"], *err,
        ))  # fmt: skip
    arr = np.array(rows, float).reshape(-1, len(LEARNING))
    return {k: arr[:, j] for j, k in enumerate(LEARNING)}


LOG_FIELDS = ("x", "y", "heading", "speed", "steer", "vx", "vy", "goal_x", "goal_y", "goal_dist",
              "reached", "collided", "cmd_steer", "cmd_accel")  # fmt: skip
#: The columns this log adds as ``coef_<name>``: the ledger and the learner.
COEF_FIELDS = (*LEDGER, "max_residual", "version", "pi_risk", "pi_barrier", "damping",
               "accepts", "rejects", "bytes_sent", "bytes_received", "ux", "uy", "active")  # fmt: skip


def log_arrays(timelines, meta=None):
    """The arms as the cars template's ``.npz`` log (``pycvc_gl.cars.CarsLog``): arrays (ticks,
    columns) named as :data:`LOG_FIELDS`, ``t``, ``coef_<name>`` for :data:`COEF_FIELDS`, and
    ``meta`` (JSON). A column is one agent of one arm (``meta["columns"]``); a tick is any control
    boundary of any arm, each agent at its last boundary then. CoPH drives a point with a planar
    force, so ``steer``, ``cmd_steer`` and ``cmd_accel`` are NaN and the force is ``coef_ux`` and
    ``coef_uy``."""
    import json

    ticks = sorted({t for tl in timelines for t in tl.times()})
    rows = {k: [] for k in LOG_FIELDS}
    coef = {k: [] for k in COEF_FIELDS}
    columns = [dict(arm=tl.arm, label=tl.label, agent=i) for tl in timelines for i in range(2)]
    for t in ticks:
        row = {k: [] for k in LOG_FIELDS}
        crow = {k: [] for k in COEF_FIELDS}
        for tl in timelines:
            for i in range(2):
                s = tl.state(i, t)
                a = tl.agents[i]
                goal = a.goal
                gap = math.hypot(s.q[0] - goal[0], s.q[1] - goal[1])
                k = bisect.bisect_right(a.index()["step_t"], t + 1e-9) - 1
                u = a.steps[k][1] if k >= 0 else [0.0, 0.0]
                out = a.outcome if s.done else None
                vals = dict(
                    x=s.q[0],
                    y=s.q[1],
                    heading=s.heading,
                    speed=math.hypot(*s.v),
                    steer=math.nan,
                    vx=s.v[0],
                    vy=s.v[1],
                    goal_x=goal[0],
                    goal_y=goal[1],
                    goal_dist=gap,
                    reached=float(bool(out and out["success"])),
                    collided=float(bool(out and out["collision"])),
                    cmd_steer=math.nan,
                    cmd_accel=math.nan,
                )
                for f in LOG_FIELDS:
                    row[f].append(vals[f])
                cvals = dict(
                    s.ledger,
                    max_residual=s.max_residual,
                    version=s.version,
                    pi_risk=s.policy[0],
                    pi_barrier=s.policy[1],
                    damping=s.damping,
                    accepts=s.accepts,
                    rejects=s.rejects,
                    bytes_sent=s.bytes_sent,
                    bytes_received=s.bytes_received,
                    ux=u[0],
                    uy=u[1],
                    active=float(s.active),
                )
                for f in COEF_FIELDS:
                    crow[f].append(cvals[f])
        for f in LOG_FIELDS:
            rows[f].append(row[f])
        for f in COEF_FIELDS:
            coef[f].append(crow[f])
    out = {k: np.array(v, float).reshape(len(ticks), len(columns)) for k, v in rows.items()}
    out["t"] = np.array(ticks, float)
    for k, v in coef.items():
        out[f"coef_{k}"] = np.array(v, float).reshape(len(ticks), len(columns))
    out["meta"] = np.array(json.dumps(dict(meta or {}, columns=columns), default=str))
    return out


# ── the comparison the demo headlines ──────────────────────────────────────────────────────────


def comparison(demo, base, other):
    """This run's own number for the headline, once both arms have finished, else None.

    - crossing: each agent's path in each arm and the route ``other`` saves against ``base``,
      as T1's results count it (path length over the samples; the shortest route cancels);
    - hazard: the carrier's cost in each arm, time plus risk, as T1's results count it."""
    if not (base.finished and other.finished):
        return None
    if demo == "crossing":
        paths = [[tl.state(i, tl.duration).path for i in range(2)] for tl in (base, other)]
        return dict(saving=[paths[0][i] - paths[1][i] for i in range(2)], paths=paths)
    cost = []
    for tl in (base, other):
        parts = tl.agents[1].outcome["components"]
        cost.append(parts["time"] + parts["risk"])
    return dict(carrier_cost=cost)
