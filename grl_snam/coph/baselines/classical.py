"""The classical baseline: online frontier coverage, alone or with an auction, on demo 2c's floors.

Two robots that know the floor's lanes (as CoPH's do: the surveyed network) but not where the
other has been. Each covers by driving its lanes, and every block whose node it passes is covered.
No learning; the same world, sensing and metrics as CoPH (:mod:`.plant`). Two arms:

- ``frontier``: no messages. Each robot drives to the nearest block it does not know covered (the
  nearest frontier, Yamauchi's rule on the lanes), along the shortest lanes. Each knows only where
  it has been itself, so like CoPH's ``off`` arm each robot may cover the whole floor.
- ``auction``: every 0.96 s (CoPH's cadence) each robot sends a coverage message: the cells it
  visited since its last, the block it is heading for with its bid (its route length to it), and
  the nodes it found wet or dry. A block the other has bid on for less is not taken (a
  single-item auction, ties to the cleaner), and blocks near the other's target cost more
  (Burgard et al.'s utility discount), so the robots spread out. Messages are counted in bytes
  as compact JSON, as ``coverage_demo.CoverageMessage`` counts CoPH's.

As in CoPH's runs the cleaner (robot 0) goes to the spills it knows of first (the wettest node of
each wet patch, as ``coverage_demo.Planner.spill_targets`` picks it). The avoider routes around wet
floor and leaves wet blocks to the cleaner. Once a robot knows of no work it patrols: it drives
to the block it visited longest ago, which is how spills that appear late get found.

**Meeting the other robot.** Each robot senses the other within 1.25 m. With the other ahead, it
steers to its right, so two robots meeting on a lane pass right side to right side. The plant's
shield (:mod:`.plant`) keeps them :data:`.plant.GUARD` apart. When either has been held up by the
other for :data:`coverage_demo.HELD` steps, one gives way: the avoider, if it can reach a node
1 m off the cleaner's line of travel without passing it, else the cleaner. It waits there until
the other is out of sensor range or :data:`coverage_demo.GIVE_WAY_HOLD` has passed. This is the
same right of way as demo 2c's (``coverage_demo.Planner.give_way``), with a search for the node
instead of a neighbour, because in a 1 m aisle no neighbour is off the cleaner's line.

Two changes from demo 2c's rule, each for a standoff the pilot runs ended in. A robot is held up
when the shield turned it for the other and it got no nearer its waypoint, moving or not: two
robots can circle each other at speed for minutes (demo 2c counts only the stopped). And a robot
giving way that is held up on the way to its node hands over: it drops its goal and the other
gives way instead, and gives way first the next time too, until one reaches its node.
"""

from __future__ import annotations

import heapq
import json
import math

import numpy as np

from .. import coverage_demo as C
from .plant import CRUISE, DT, SENSOR, UPDATE_EVERY, Episodes, WetMemory, floor, swept

#: arm: whether coverage messages and bids are shared
ARMS = {"frontier": False, "auction": True}
NEAR = 0.15  # a waypoint is passed within this (m)
WET_PENALTY = 6.0  # the avoider's route cost through a node it believes wet (m): its risk weight
OTHER_PENALTY = 2.0  # a route's cost through the node the other robot is on, while sensed (m)
DISCOUNT = 3.0  # auction: a block within this many lanes of the other's target costs that much less
REFUGE = 1.0  # a robot giving way waits at least this far from the other's line of travel (m)
LINE = 10.0  # that line runs this far along the other's heading (m): across the floor, so in a
# dead-end aisle no node deeper in is off it
KEEP_RIGHT = 0.5  # with the other robot ahead, steer this share of cruise to the right
PROGRESS = 0.5 * CRUISE * DT  # a step that gets less than this nearer its waypoint makes none (m)


def _ms(t):
    return round(float(t), 3)


class Robot:
    """One robot's coverage planner: what it knows, its goal, its path, its messages."""

    def __init__(self, f, spec, agent, shares):
        self.f, self.spec, self.agent, self.shares = f, spec, agent, shares
        self.cleaner = agent == spec["cleaner"]
        n = len(f.centres)
        self.visits = np.full(n, -np.inf)
        self.heard = np.full(n, -np.inf)
        self.sent = np.full(n, -np.inf)
        self.memory = WetMemory(f)
        self.events = self.memory.events  # wet and dry, and its goals
        self.sent_wet, self.sent_dry = {}, {}
        self.claim = None  # the other's last bid: (node, bid, time)
        self.goal, self.mode, self.path, self.bid = None, "start", [], 0.0
        self.goal_since = -math.inf
        self.tried = {}  # node: the wet spell (its first time) it was tried in
        self.idle = 0.0
        self.give = None
        self.gave_way = []
        self.bytes = 0
        self.no_route = False

    # ── what it knows ─────────────────────────────────────────────────────────────────────────

    def visit(self, a, b, t):
        self.visits[swept(self.f.centres, a, b, self.f.brush)] = t

    def sense(self, points, values, t):
        self.memory.sense(points, values, t)

    def covered_nodes(self):
        known = np.isfinite(self.visits) | np.isfinite(self.heard)
        return np.all(known[self.f.blocks], axis=1)

    def last_visit(self):
        return np.min(np.maximum(self.visits, self.heard)[self.f.blocks], axis=1)

    def spill_targets(self):
        """Per 4-connected patch of wet nodes, its wettest node not yet tried. A node tried (the
        cleaner reached it and it stayed wet) is tried again only once it has dried, and a patch
        with every node tried is left: its spill is not there (the edge of one across a wall, say).
        CoPH's planner tries such a patch again at once, and a cleaner can stand at its node for
        the rest of the episode."""
        wet = self.memory.wet
        left, out = set(wet), []
        while left:
            seed = min(left)
            group, todo = {seed}, [seed]
            while todo:
                n = todo.pop()
                for m in self.f.neighbours[n]:
                    if m in left and m not in group:
                        group.add(m)
                        todo.append(m)
            left -= group
            untried = {n for n in group if self.tried.get(n) != wet[n]["first"]}
            if untried:
                out.append(max(untried, key=lambda n: (wet[n]["value"], -n)))
        return out

    # ── messages ──────────────────────────────────────────────────────────────────────────────

    def message(self, t, q):
        """The coverage message to send now (``auction``): what changed since the last one."""
        fresh = np.flatnonzero(self.visits > self.sent)
        self.sent = self.visits.copy()
        wet = sorted(
            n
            for n, w in self.memory.wet.items()
            if w["source"] == "sensed" and n not in self.sent_wet
        )
        for n in wet:
            self.sent_wet[n] = self.memory.wet[n]["first"]
        dry = sorted(n for n, when in self.memory.dried.items() if self.sent_dry.get(n) != when)
        for n in dry:
            self.sent_dry[n] = self.memory.dried[n]
            self.sent_wet.pop(n, None)
        m = dict(
            s=self.agent,
            t=_ms(t),
            q=[_ms(q[0]), _ms(q[1])],
            m=self.mode,
            g=-1 if self.goal is None else int(self.goal),
            b=_ms(self.bid),
            v=[[int(c), _ms(self.visits[c])] for c in fresh],
            w=[
                [int(n), _ms(self.memory.wet[n]["first"]), _ms(self.memory.wet[n]["value"])]
                for n in wet
            ],
            d=[[int(n), _ms(self.memory.dried[n])] for n in dry],
        )
        size = len(json.dumps(m, separators=(",", ":")).encode())
        self.bytes += size
        return m, size

    def ingest(self, m, t):
        for cell, when in m["v"]:
            self.heard[cell] = max(self.heard[cell], when)
        self.claim = (m["g"], m["b"], t) if m["g"] >= 0 and m["m"] in ("cover", "clean") else None
        for node, when, value in m["w"]:
            if self.memory.dried.get(node, -math.inf) < when:
                self.memory.mark_wet(node, when, value, "told")
        for node, when in m["d"]:
            self.memory.mark_dry(node, when, "told")

    # ── routes ────────────────────────────────────────────────────────────────────────────────

    def routes(self, q, other=None, blocked=()):
        """Route costs (m) from ``q`` to every node along the lanes, and each node's
        predecessor: straight to a node within 1 m that no wall is in the way of, then lanes. The
        avoider pays :data:`WET_PENALTY` through wet nodes; a node the sensed other robot is on
        costs :data:`OTHER_PENALTY`; ``blocked`` nodes are not entered."""
        f = self.f
        cost = np.ones(len(f.nodes))
        if not self.cleaner:
            for n in self.memory.wet:
                cost[n] += WET_PENALTY
        if other is not None:
            cost[int(f.nearest(other[:2]))] += OTHER_PENALTY
        dist = np.full(len(f.nodes), np.inf)
        pred = np.full(len(f.nodes), -1)
        heap = []
        gap = np.linalg.norm(f.nodes - q, axis=1)
        for k in np.flatnonzero(gap <= 1.0 + 1e-9):
            if k in blocked or f.wall_sweep(q[None], f.nodes[k][None])[0] <= 0.0:
                continue
            dist[k] = gap[k]
            heapq.heappush(heap, (dist[k], int(k)))
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i] + 1e-12:
                continue
            for j in f.neighbours[i]:
                if j in blocked:
                    continue
                c = d + cost[j]
                if c < dist[j] - 1e-12:
                    dist[j], pred[j] = c, i
                    heapq.heappush(heap, (c, j))
        return dist, pred

    @staticmethod
    def walk(pred, goal):
        """The nodes from the route's first to ``goal``, by ``pred``."""
        out = [int(goal)]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        return out[::-1]

    def _set(self, goal, mode, reason, t, dist, pred):
        goal = int(goal)
        if goal != self.goal or mode != self.mode:
            self.goal_since = t
            self.events.append(dict(kind="goal", time=t, node=goal, mode=mode, reason=reason))
        self.goal, self.mode, self.bid = goal, mode, float(dist[goal])
        self.path = self.walk(pred, goal)

    # ── its goal ──────────────────────────────────────────────────────────────────────────────

    def _beaten(self, node, mine):
        """Whether the other's bid takes ``node`` from this robot (``auction``)."""
        if self.claim is None or self.claim[0] != node:
            return False
        bid = self.claim[1]
        return bid < mine - 1e-9 or (abs(bid - mine) <= 1e-9 and not self.cleaner)

    def choose(self, q, t, other):
        dist, pred = self.routes(q, other)
        self.no_route = False
        if self.cleaner:
            targets = [n for n in self.spill_targets() if np.isfinite(dist[n])]
            if targets:
                node = min(targets, key=lambda n: (dist[n], n))
                told = self.memory.wet[node]["source"] == "told"
                self._set(node, "clean", "spill told" if told else "spill sensed", t, dist, pred)
                return
        ok = ~self.covered_nodes() & np.isfinite(dist)
        if not self.cleaner:
            for n in self.memory.wet:
                ok[n] = False
        price = dist.copy()
        if self.shares and self.claim is not None:
            near = self.f.hops[self.claim[0]]
            price = price + np.maximum(DISCOUNT - near, 0.0)
            for n in np.flatnonzero(ok):
                if self._beaten(n, dist[n]):
                    ok[n] = False
        if ok.any():
            node = min(np.flatnonzero(ok), key=lambda n: (price[n], n))
            self._set(node, "cover", "nearest frontier", t, dist, pred)
            return
        options = np.isfinite(dist)
        if not self.cleaner:
            for n in self.memory.wet:
                options[n] = False
        if self.shares and self.claim is not None:
            options[self.claim[0]] = False
        here = int(self.f.nearest(q))
        if options.sum() > 1:
            options[here] = False
        if not options.any():
            self.no_route = not np.isfinite(dist).any()
            self._set(here, "idle", "nothing to do", t, np.where(np.isfinite(dist), dist, 0), pred)
            return
        last = self.last_visit()
        node = min(np.flatnonzero(options), key=lambda n: (last[n], dist[n], n))
        self._set(node, "patrol", "oldest visit", t, dist, pred)

    def stale(self, q):
        """Whether its goal no longer holds."""
        if self.goal is None or self.mode in ("start", "idle"):
            return True
        if self.mode == "clean":
            if self.goal not in self.memory.wet:
                return True
            if np.linalg.norm(q - self.f.nodes[self.goal]) < C.REACHED_CLEAN:
                # There and still wet: the patch's next node.
                self.tried[self.goal] = self.memory.wet[self.goal]["first"]
                return True
            return False
        if self.cleaner and self.spill_targets():
            return True
        if self.mode == "cover":
            if self.covered_nodes()[self.goal]:
                return True
            if not self.cleaner and self.goal in self.memory.wet:
                return True
            return self.shares and self._beaten(self.goal, self.bid)
        if self.mode == "patrol":
            left = ~self.covered_nodes()
            return bool(self.last_visit()[self.goal] > self.goal_since or left.any())
        return False

    def give_way(self, q, other, t):
        """Drive to the nearest node :data:`REFUGE` off the other's line of travel, reached
        without passing it; False if there is none."""
        f = self.f
        c, v = np.asarray(other[:2], float), np.asarray(other[2:4], float)
        speed = float(np.hypot(*v))
        heading = v / speed if speed > C.HELD[1] else (q - c) / max(np.linalg.norm(q - c), 1e-9)
        # Along the lane the other is on, when it heads roughly that way: in a 1 m aisle a
        # sideways offset of 0.3 m tilts a straight heading out of the aisle, and the refuge it
        # finds is in the aisle, on the other's way.
        rel = c - f.a
        k = np.clip(np.sum(rel * f.d, axis=1) / f.dd, 0.0, 1.0)
        lane = int(np.argmin(np.linalg.norm(rel - k[:, None] * f.d, axis=1)))
        along = f.d[lane] / math.sqrt(f.dd[lane])
        if abs(float(heading @ along)) >= 0.5:
            heading = along * math.copysign(1.0, float(heading @ along))
        end = c + LINE * heading
        d = end - c
        k = np.clip((f.nodes - c) @ d / (d @ d), 0.0, 1.0)
        off = np.linalg.norm(f.nodes - (c + k[:, None] * d), axis=1)
        # Nodes by the other robot, on its side: the route out must not pass it.
        gap = np.linalg.norm(f.nodes - c, axis=1)
        near = set(np.flatnonzero((gap < 0.9) & (gap < np.linalg.norm(f.nodes - q, axis=1))))
        dist, pred = self.routes(q, blocked={int(n) for n in near})
        ok = np.isfinite(dist) & (off >= REFUGE) & (gap >= 1.2)
        if not ok.any():
            return False
        node = min(np.flatnonzero(ok), key=lambda n: (dist[n], n))
        self.give = dict(node=int(node), until=None)
        self.gave_way.append((t, int(node)))
        self.events.append(dict(kind="goal", time=t, node=int(node), mode="give way"))
        self.goal, self.mode, self.path = int(node), "give way", self.walk(pred, node)
        self.goal_since = t
        return True

    def abandon(self, t):
        """Stop giving way (held up on the way to its refuge): choose a goal afresh."""
        self.events.append(dict(kind="goal", time=t, node=self.give["node"], mode="abandon"))
        self.give = None
        self.goal, self.mode, self.path = None, "start", []

    def target(self):
        """The waypoint it is driving to (m), or None."""
        return self.f.nodes[self.path[0]] if self.path else None

    def decide(self, x, t, other):
        """Its velocity command for the next step, its mode, and its navigation notes."""
        q = np.asarray(x[:2], float)
        if self.mode in ("patrol", "idle", "give way"):
            self.idle += DT
        if self.give is not None:
            g = self.give
            at = np.linalg.norm(q - self.f.nodes[g["node"]]) < C.REACHED
            if g["until"] is None and at:
                g["until"] = t + C.GIVE_WAY_HOLD
            if other is not None and (g["until"] is None or t < g["until"]):
                return self.follow(q, other, stop=at), self.mode
            self.give = None
            self.goal, self.mode = None, "start"
        if self.stale(q):
            self.choose(q, t, other)
        return self.follow(q, other), self.mode

    def follow(self, q, other, stop=False):
        """The velocity along its path: at cruise toward the next node, slowing onto its goal."""
        if stop or not self.path:
            return np.zeros(2)
        while len(self.path) > 1 and np.linalg.norm(q - self.f.nodes[self.path[0]]) < NEAR:
            self.path.pop(0)
        if self.f.wall_sweep(q[None], self.f.nodes[self.path[0]][None])[0] <= 0.0:
            # Pushed round a wall's end by the other robot, it would drive into the wall for good.
            dist, pred = self.routes(q)
            if np.isfinite(dist[self.path[-1]]):
                self.path = self.walk(pred, self.path[-1])
        to = self.f.nodes[self.path[0]] - q
        gap = float(np.linalg.norm(to))
        last = len(self.path) == 1
        if gap < 1e-9:
            return np.zeros(2)
        speed = CRUISE if not last or self.mode == "cover" else min(CRUISE, gap / 0.6)
        v = speed * to / gap
        if other is not None and self.mode != "give way":
            d = np.asarray(other[:2], float) - q
            ahead = float(v @ d) / max(speed * float(np.linalg.norm(d)), 1e-9)
            if ahead > 0.3:
                right = np.array([v[1], -v[0]]) / max(speed, 1e-9)
                v = v + KEEP_RIGHT * CRUISE * ahead * right
                v = v * speed / max(float(np.linalg.norm(v)), 1e-9)
        return v


def episode(seed, arm, name="open", steps=C.STEPS):
    """One episode of ``arm`` (:data:`ARMS`) on floor ``name``: its record, metrics included."""
    if arm not in ARMS:
        raise ValueError(f"no arm {arm!r}: {', '.join(ARMS)}")
    shares = ARMS[arm]
    ep = Episodes(name, [seed], steps, record=True)
    f = floor(name)
    robots = [Robot(f, ep.specs[0], i, shares) for i in range(2)]
    for i, r in enumerate(robots):
        q = ep.x[0, i, :2]
        r.visit(q, q, 0.0)
        r.sense(*ep.readings(0, i), 0.0)
    held = [0, 0]
    yielder = 1 - ep.specs[0]["cleaner"]
    failed = None  # the robot whose last give-way was abandoned: the other gives way first
    while ep.outcome[0] is None:
        t = float(ep.time[0])
        x = ep.x[0]
        if shares and ep.tick[0] % UPDATE_EVERY == 0:
            out = [robots[i].message(t, x[i]) for i in range(2)]
            for i in range(2):
                robots[1 - i].ingest(out[i][0], t)
        seen = bool(np.linalg.norm(x[0, :2] - x[1, :2]) <= SENSOR)
        if max(held) >= C.HELD[0]:
            giving = [k for k in range(2) if robots[k].give is not None]
            if not giving:
                first = yielder if failed != yielder else 1 - yielder
                if not robots[first].give_way(x[first, :2], x[1 - first], t):
                    robots[1 - first].give_way(x[1 - first, :2], x[first], t)
                held = [0, 0]
            elif held[giving[0]] >= C.HELD[0]:  # held up on the way: the other gives way
                k = giving[0]
                robots[k].abandon(t)
                failed = k
                robots[1 - k].give_way(x[1 - k, :2], x[k], t)
                held = [0, 0]
        commands, modes, navs = [], [], []
        for i, r in enumerate(robots):
            v, mode = r.decide(x[i], t, x[1 - i] if seen else None)
            commands.append(v)
            modes.append(mode)
            nav = dict(goal=r.goal)
            if r.no_route:
                nav.update(no_route=True, route_reason="maze_no_route")
            navs.append(nav)
        before = x[:, :2].copy()
        targets = [r.target() for r in robots]
        ep.advance(np.array([commands]), [modes], [navs])
        now = float(ep.time[0])
        x = ep.x[0]
        seen = bool(np.linalg.norm(x[0, :2] - x[1, :2]) <= SENSOR)
        for i, r in enumerate(robots):
            r.visit(before[i], x[i, :2], now)
            r.sense(*ep.readings(0, i), now)
            # Held up: the shield turned it for the other robot and it got no nearer its
            # waypoint (stopped, or circling the other); demo 2c counts only the stopped.
            slow = float(np.hypot(*x[i, 2:4])) < C.HELD[1]
            w = targets[i]
            stuck = slow or (
                w is not None
                and np.linalg.norm(before[i] - w) - np.linalg.norm(x[i, :2] - w) < PROGRESS
            )
            held[i] = held[i] + 1 if seen and stuck and ep.by_other[0, i] else 0
            if r.give is not None and r.give["until"] is not None:  # reached its refuge
                failed = None
    return ep.record(
        0,
        arm,
        agents=[dict(idle_seconds=r.idle, gave_way=[list(g) for g in r.gave_way]) for r in robots],
        planner_events=[r.events for r in robots],
        bytes_sent=[dict(coverage=r.bytes) for r in robots],
        extra=dict(method="classical", approach=arm, shares=["coverage"] if shares else []),
    )
