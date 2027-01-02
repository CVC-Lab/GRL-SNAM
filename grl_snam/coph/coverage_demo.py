"""Demo 2c: two robots cover a floor together while spills appear (GRL-SNAM's own code).

Two of CoPH's point masses, each drawn as a round omnidirectional robot, clean a floor of 8 x 6
blocks of 1 m. The floor is a lattice of lanes (nodes 1 m apart), which the vendored maze router
and the hazard demo's learners route on. Spills appear during the episode as risk patches.

- **The cleaner** (agent 0, risk weight 0.25) mops: it is drawn to spills and must visit one to
  clean it (within :data:`CLEAN_RADIUS` of its centre).
- **The avoider** (agent 1, risk weight 6) vacuums: it avoids wet floor.

Each prices the spill field by its own weight, as the hazard demo's scout and carrier price its
hazard. The learners are the hazard demo's (``sharing.LedgerFieldLearner``: a ``NetworkLearner``
with a risk weight, exporting its retained stages in turn), unchanged.

**Coverage.** The floor is counted in cells of :data:`CELL` (0.5 m). A cell is covered when a
robot's centre passes within :data:`BRUSH` of the cell's centre. A block (the 1 m square about a
node) is covered when its four cells are. Each robot knows where it has been. Whether it knows where
the other has been depends on the arm.

**Two approaches.** A choice of next goal decides what a robot covers. Aditya's answer 1 asked for
both readings, so both run:

- ``layer`` (coverage above CoPH, "mapless navigation"): a planner (:class:`Planner`) picks each
  robot's next goal from its known covered map, and CoPH navigates to it as it navigates to a
  mission goal. The planner commits to a run along a lane (from the nearer end of the longest run
  of uncovered blocks through the nearest one, to its far end). It shares the run as a claim, which
  the other robot leaves alone until no coverage message has come for :data:`CLAIM_LAPSE` (a
  robot past its byte budget falls silent; its last claim then lapses).
- ``vtask`` (coverage in CoPH's task potential): no planner and no claims. At every control step
  the robot's goal is the nearest point of its known uncovered floor, with known spills for the
  cleaner, by its own route cost. So CoPH's task potential, 0.5 k |q - target|^2 with the routed
  target toward that goal, descends 0.5 k d(q, U)^2, the squared distance to the uncovered set U.
  U shrinks as either robot covers floor.

Either way the cleaner goes to known spills first. Both robots patrol once their known work is done:
each drives to the block visited longest ago, until all four of its cells are swept again.
:func:`metrics` counts that patrolling as idle time.

**Sharing** (arms, :data:`ARMS`): nothing; a coverage message every 0.96 s (the cells the sender
visited since its last message, its claim, and the wet floor it found dry since); or the coverage
message plus CoPH's own field packets, as the hazard demo's ``field`` arm sends them (the channel
and the receiver's gate unchanged). No byte budget by default (Aditya's answer 2).

**Byte budgets** (``--byte-budget``, Aditya's "you can try variations"). A budget caps what each
robot sends in an episode, everything counted, as CoPH's ``CommunicationConfig.byte_budget`` does
in ``staggered_demo``. A message that would take its sender past the budget is not sent (a
``budget_skip`` event), and later, smaller ones still go.
- A field packet goes only if its status query and payload fit its sender's budget and the
  receiver's reply fits the receiver's. ``staggered_demo`` charges the query and reply before it
  checks the payload, which here would spend a robot's last bytes on exchanges it cannot finish.
- An acknowledgement that does not fit is not counted (the packet is still taken).
- The visits and dried nodes of a coverage message that was not sent go in the robot's next one.
- Nothing decides what to send by what is left: whichever message comes first spends the budget,
  and each robot's field packet comes before its coverage message.

**The robots avoid each other.** CoPH's point masses do not see each other, and the robots are
drawn :data:`ROBOT_RADIUS` in radius, so without help they drive through each other. Each robot
senses the other within its sensor range (1.25 m, as it senses spills), in every arm: a sensor, not
a message. The other robot becomes two moving discs (:func:`other_robot`) in the robot's own safety
layer, the vendored controller's CBF projection and step guard (``navigation.guarded_control``;
``VENDORED.md``, change 10), never in its routing or its map. While the other robot is ahead, the
robot also moves its controller's target :data:`PASS` to its right. The projection keeps the robot
:data:`SEPARATION` from the other's centre shifted :data:`KEEP_RIGHT` to the robot's left, so two
robots meeting head on both pass on the right instead of stopping face to face. A second disc, on
the other's true centre at :data:`GUARD`, joins the projection and is the step guard's hard limit:
neither the robot's step nor its braking path after it comes closer. Already closer than either
distance, a robot may hold the gap or open it, never close it, so at the guard's distance it can
still slide past the other or back away. With a wall between the two robots there is no lane
to share: the guard's disc alone, no shifted disc and no move to the right. Bodies that touch
anyway (centres under :data:`CONTACT`) end the episode as a failure.

Avoidance alone can stall: two robots whose routes each run through the other's node hold each other
off for good. So the cleaner has right of way. When either robot has been held up by the other
(:data:`HELD`, or :data:`STANDOFF`), the two, within sensor range, tell each other their goals (a
few bytes each, counted as ``bytes_give_way`` in every arm, ``off`` included), and the avoider gives
way (:meth:`Planner.give_way`): it drives along the lanes, never past the cleaner, to the nearest
node clear of the cleaner's route to its goal, and waits there until the cleaner is out of sensor
range or :data:`GIVE_WAY_HOLD` has passed, then takes up its own goal again. An avoider with no such
node (deeper in an aisle than the cleaner's goal, say) stays put if it is already clear, and
otherwise the cleaner gives way the same way, clear of the avoider's route, and keeps on to its node
when it loses sight of the avoider. A robot that has not reached its node by :data:`GIVE_WAY_REACH`
gives up and takes up its own goal again, and when an avoider has given up, the next time the two
are held up the cleaner is asked first (:func:`give_way_turn`), and it too keeps on to its node.

**Floors** (``--floor``, :data:`grl_snam.coph.floor.FLOORS`). The open floor is the demo's own.
The others are the topology ladder (Yi Wang, 2026-12-09: "obstacles with different topology"): one
island, two islands, three rooms joined by doorways, and dead-end aisles off a hall. Their walls
are obstacles of the world's own kind (slabs), which each robot senses within its sensor range and
its safety layer keeps clear of, as it does the crossing demo's doors. No lane crosses a wall, and
a blocked block has no floor to cover. :mod:`grl_snam.coph.coverage_ladder` runs every floor and
compares the episodes with :mod:`grl_snam.coph.coverage_reference`'s full-knowledge planners.

**Learning off** (:data:`FROZEN`). ``coverage_frozen`` is ``coverage`` with each robot's CoPH learner
in its frozen mode (the vendored ``Learner``'s ``mode="frozen"``): no field fit, no damping fit, no
replay, so the field and the policy stay as they start. The coverage layer, its messages and the
safety layer are unchanged. Comparing it with ``coverage`` measures what CoPH's online learning
gives the team.

The runner (:func:`execute`) follows ``staggered_demo.execute``: the same boundaries, sensing,
packet protocol (status query and reply, payload, acknowledgement) and update cadence. It adds
goals that change, a spill field that changes, coverage messages and the other robot. It ends
when the team's task is done (every cell covered, every spill cleaned), at a contact or wall hit,
or at the horizon.
"""

from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .floor import (
    BACKGROUND,
    BRUSH,
    CELL,
    COLS,
    FLOORS,
    NODES,
    ROWS,
    block_cells,
    floor_mask,
    grid,
    layout,
    spill_risk,
    swept,
)
from .maze_family import NetworkWorld
from .maze_geometry import CORRIDOR_RADIUS
from .shapes import is_slab, slab_sweep
from .sharing import LedgerFieldLearner

STARTS = ((0.0, 0.0), (7.0, 5.0))  # cleaner, avoider: opposite corners
WEIGHTS = (0.25, 6.0)  # each robot's own risk weight: the hazard demo's scout and carrier
ROLES = ("cleaner", "avoider")
CLEANER = 0
UNKNOWN_RISK = BACKGROUND  # unvisited floor is assumed dry (the hazard demo's background)
SPILL_COUNT = 3
SPILL_WINDOW = (8.0, 60.0)  # spills appear uniformly in this window (s)
SPILL_SIGMA = 0.45  # m
SPILL_AMPLITUDE = 1.5  # the hazard demo's 'severe' peak
SPILL_JITTER = 0.15  # a spill's centre is a node's, moved up to this far on each axis (m)
SPILL_CLEARANCE = (2.0, 2.5)  # from either start, and from each other (m)
CLEAN_RADIUS = 0.5  # the cleaner cleans a spill whose centre comes within its brush
WET = 0.3  # a route-field value at or above this counts as wet floor
REACHED = 0.3  # a goal is reached within this (m); a patrol goal, when its block is swept
REACHED_CLEAN = 0.15  # a spill node, closer: its spill is within CLEAN_RADIUS of it
LOOK = 0.5  # a robot finds a node it believes wet dry only from this close (m), or on CLEAR
CLEAR = BACKGROUND + 0.015  # a reading at most this is clean floor (the sensor's noise is 0.003)
#: A spill's reach, from its shape (:data:`SPILL_SIGMA`, :data:`SPILL_AMPLITUDE` over the
#: background): a reading at or above :data:`WET` has a spill's centre within ``R_WET`` of it
#: (0.82 m), and one at most :data:`CLEAR` has none within ``R_CLEAR`` (1.37 m).
R_WET = SPILL_SIGMA * math.sqrt(2 * math.log(SPILL_AMPLITUDE / (WET - BACKGROUND)))
R_CLEAR = SPILL_SIGMA * math.sqrt(2 * math.log(SPILL_AMPLITUDE / (CLEAR - BACKGROUND)))
SPOT = R_CLEAR - R_WET  # a clean reading this close to where a node read wet rules out its spill
#: Two wet readings this far apart or more are two spills: a spill reads wet within ``R_WET`` of
#: its centre, and spills are drawn ``SPILL_CLEARANCE[1]`` (2.5 m) apart.
SPILL_APART = 2 * R_WET + 0.1
#: Recurring spills (:mod:`grl_snam.coph.spill_sites`): a floor's leak sites, of which each
#: episode's :data:`SPILL_COUNT` spills take as many.
SITE_COUNT = 4
#: A remembered site is due for a look once the cleaner has not seen it dry for this long (s).
WATCH = 20.0
#: A spill whose field peak is within this of a remembered site is that site again (m).
SITE_MERGE = 1.0
#: How the cleaner uses remembered sites while it still has floor of its own to cover
#: (:attr:`Planner.watch`): ``"after"``, not at all (it looks at them once its floor is covered);
#: ``"pull"``, each new coverage run starts toward the site most overdue a look (:meth:`Planner.
#: pull_site`), at the start node's route cost plus :data:`SITE_PULL` times its distance to the
#: site, so it covers floor near the sites while spills come instead of driving out to look.
WATCH_MODES = ("after", "pull")
SITE_PULL = 1.0
SPILL_PRIORITY = 3.0  # vtask: a known spill's route cost counts a third of a block's
TTL = 300.0  # the hazard demo's packet lifetime (s)
ROBOT_RADIUS = 0.30  # a robot's drawn radius (m; ariadne's coph.ROBOT)
CONTACT = 2 * ROBOT_RADIUS  # two robots whose centres are closer than this touch
SEPARATION = 0.9  # the safety projection keeps a robot this far from the other's shifted centre
KEEP_RIGHT = 0.15  # that centre is shifted this far to the robot's left: both pass on the right
PASS = 0.5  # a robot with the other ahead moves its controller's target this far to its right (m)
HELD = (8, 0.05)  # held up: this many steps in a row slower than this (m/s), the other shaping it
STANDOFF = 10.0  # or held up by its net movement (held_up) this long, no one giving way (s)
GIVE_WAY_HOLD = 4.0  # a robot waits this long at the node it gave way to, at most (s)
GIVE_WAY_REACH = 20.0  # a robot that has not reached the node it gave way to by then gives up (s)
CLAIM_LAPSE = 3.0  # the layer drops the other's claim after this long with no coverage message (s)
GUARD = CONTACT + 0.12  # the step guard: this far from the other's true centre, plus stopping
STEPS = 2500  # 300 s
SEEDS = tuple(range(81000, 81010))
#: arm: (approach, what is shared)
ARMS = {
    "off": ("layer", ()),
    "coverage": ("layer", ("coverage",)),
    "coverage_field": ("layer", ("coverage", "field")),
    "vtask_off": ("vtask", ()),
    "vtask_coverage": ("vtask", ("coverage",)),
    "vtask_coverage_field": ("vtask", ("coverage", "field")),
    "coverage_frozen": ("layer", ("coverage",)),
}
#: Arms whose robots' CoPH learners are frozen: no online learning (the docstring's "Learning off").
FROZEN = ("coverage_frozen",)
DEFAULT_ARMS = ("off", "coverage", "coverage_field")
VTASK_ARMS = ("vtask_off", "vtask_coverage", "vtask_coverage_field")


# ── the floor ──────────────────────────────────────────────────────────────────────────────────


def draw_spills(seed, nodes=NODES):
    """The seed's spills: :data:`SPILL_COUNT` of them, appearing at uniform times in
    :data:`SPILL_WINDOW`, each at a node (of ``nodes``, the floor's) at least
    :data:`SPILL_CLEARANCE` from both starts and from the others, moved by up to
    :data:`SPILL_JITTER` on each axis."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2026, 12]))
    times = np.sort(rng.uniform(*SPILL_WINDOW, SPILL_COUNT))
    pool = [tuple(n) for n in nodes if min(math.dist(n, s) for s in STARTS) >= SPILL_CLEARANCE[0]]
    chosen = []
    for _ in range(SPILL_COUNT):
        free = [n for n in pool if all(math.dist(n, c) >= SPILL_CLEARANCE[1] for c in chosen)]
        chosen.append(free[int(rng.integers(len(free)))])
    jitter = rng.uniform(-SPILL_JITTER, SPILL_JITTER, (SPILL_COUNT, 2))
    return [
        dict(
            id=k,
            time=float(t),
            x=float(n[0] + j[0]),
            y=float(n[1] + j[1]),
            sigma=SPILL_SIGMA,
            amplitude=SPILL_AMPLITUDE,
        )
        for k, (t, n, j) in enumerate(zip(times, chosen, jitter))
    ]


def draw_sites(seed, nodes=NODES, count=SITE_COUNT):
    """A floor's leak sites for :mod:`grl_snam.coph.spill_sites`: ``count`` nodes (of ``nodes``)
    picked by :func:`draw_spills`' rules, at least :data:`SPILL_CLEARANCE` from both starts and
    from each other. Where no node is that far from the others, the one furthest from them."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2026, 12, 19]))
    pool = [tuple(n) for n in nodes if min(math.dist(n, s) for s in STARTS) >= SPILL_CLEARANCE[0]]
    chosen = []
    for _ in range(count):
        free = [n for n in pool if all(math.dist(n, c) >= SPILL_CLEARANCE[1] for c in chosen)]
        if free:
            chosen.append(free[int(rng.integers(len(free)))])
        else:
            rest = [n for n in pool if n not in chosen]
            chosen.append(max(rest, key=lambda n: (min(math.dist(n, c) for c in chosen), n)))
    return [[float(x), float(y)] for x, y in chosen]


def draw_recurring(seed, sites):
    """Episode ``seed``'s spills when they recur (:mod:`grl_snam.coph.spill_sites`): as
    :func:`draw_spills` draws them, but each at one of ``sites`` (:data:`SPILL_COUNT` of them,
    picked afresh each episode), moved by up to :data:`SPILL_JITTER` on each axis. The times are
    :func:`draw_spills`' for the same seed."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2026, 12]))
    times = np.sort(rng.uniform(*SPILL_WINDOW, SPILL_COUNT))
    picks = rng.choice(len(sites), SPILL_COUNT, replace=False)
    jitter = rng.uniform(-SPILL_JITTER, SPILL_JITTER, (SPILL_COUNT, 2))
    return [
        dict(
            id=k,
            time=float(t),
            x=float(sites[p][0] + j[0]),
            y=float(sites[p][1] + j[1]),
            sigma=SPILL_SIGMA,
            amplitude=SPILL_AMPLITUDE,
            site=int(p),
        )
        for k, (t, p, j) in enumerate(zip(times, picks, jitter))
    ]


def specification(seed, steps=STEPS, floor="open", sites=None):
    """Episode ``seed`` on floor ``floor`` (:data:`grl_snam.coph.floor.FLOORS`). With ``sites``
    (:func:`draw_sites`), its spills recur at those places (:func:`draw_recurring`)."""
    lay = layout(floor)
    spec = dict(
        name="coverage_spills",
        floor=floor,
        seed=seed,
        initials=[[*s, 0.0, 0.0] for s in STARTS],
        goals=[list(s) for s in STARTS],
        initial=[*STARTS[0], 0.0, 0.0],
        goal=list(STARTS[0]),
        start_seconds=[0.0, 0.0],
        steps=steps,
        damping=0.85,
        obstacles=[list(o) for o in lay["obstacles"]],
        walls=[list(w) for w in lay["walls"]],
        patches=[],
        spills=draw_spills(seed, lay["nodes"]),
        risk_weights=list(WEIGHTS),
        unknown_risk=UNKNOWN_RISK,
        roles=list(ROLES),
        cleaner=CLEANER,
        dynamic=False,
        network_nodes=[list(n) for n in lay["nodes"]],
        network_edges=[list(e) for e in lay["edges"]],
        corridor_radius=CORRIDOR_RADIUS,
        coverage=dict(x0=-0.5, y0=-0.5, cell=CELL, cols=2 * COLS, rows=2 * ROWS, brush=BRUSH),
        clean_radius=CLEAN_RADIUS,
        experiment="development mechanism demo, not held-out evaluation",
    )
    if sites is not None:
        spec.update(sites=[list(map(float, p)) for p in sites], spills=draw_recurring(seed, sites))
    return spec


class SpillField:
    """The spills' truth, shared by both robots' worlds: which have appeared, which the cleaner
    has cleaned (``cleaned``: {id: (time, agent)})."""

    def __init__(self, spills):
        self.spills = [dict(s) for s in spills]
        self.cleaned = {}

    def times(self):
        return {k: v[0] for k, v in self.cleaned.items()}

    def risk(self, q, t):
        return spill_risk(self.spills, q, t, self.times())

    def gradient(self, q, t):
        q = np.asarray(q, float)
        g = np.zeros_like(q)
        for s in self.active(t):
            delta = q - np.array([s["x"], s["y"]])
            bump = s["amplitude"] * np.exp(-0.5 * np.sum(delta**2, axis=-1) / s["sigma"] ** 2)
            g -= bump[..., None] * delta / s["sigma"] ** 2
        return g

    def active(self, t):
        return [s for s in self.spills if s["time"] <= t + 1e-9 and s["id"] not in self.cleaned]

    def clean(self, q, t, agent, radius=CLEAN_RADIUS):
        """Clean every spill out by ``t`` whose centre is within ``radius`` of ``q``; their ids."""
        out = []
        for s in self.active(t):
            if math.hypot(q[0] - s["x"], q[1] - s["y"]) <= radius + 1e-12:
                self.cleaned[s["id"]] = (t, agent)
                out.append(s["id"])
        return out

    def done(self, t):
        return all(s["time"] <= t + 1e-9 for s in self.spills) and not self.active(t)


class FloorWorld(NetworkWorld):
    """The hazard demo's network world on the floor's lattice, its risk the spills now."""

    def __init__(self, spec, cfg, spills=None):
        super().__init__(spec, cfg)
        self.spills = spills if spills is not None else SpillField(spec["spills"])

    def risk_truth(self, q):
        return self.spills.risk(q, self.time)

    def risk_gradient(self, q):
        return self.spills.gradient(q, self.time)


class FloorLearner(LedgerFieldLearner):
    """The hazard demo's ``field`` learner on the floor (a module-level name, so it pickles).

    Its router falls back to a clear waypoint when snapping its waypoint to the 0.1 m grid makes
    the line to it unclear (``route_snap_fallback``, VENDORED.md's local change 11). Without that,
    a robot beside a wall's end braked for good: 48 of the topology ladder's 63 timeouts on
    2026-12-11. Its step guard checks a wall against the straight braking path, not a stopping
    radius all round (``guard_brake_path``, local change 12). Without that, a robot the other
    had pushed to the wall's clearance braked for good, sliding along the wall included: 4 of
    the 29 timeouts left on 2026-12-12. Its router links a robot pushed past the corridor's edge
    back to the network (``route_rejoin``, local change 13). Without that, the cleaner, pushed
    0.17 m off the floor by the other robot, found no route for its last 225 s (islands, seed
    81004, 2026-12-17). The keys sit in the navigation context from the start,
    so every stage entry, and so every replay and stage prediction, routes and guards the same
    way as the robot. No packet carries them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.navigation[SNAP_FALLBACK] = True
        self.navigation[BRAKE_PATH] = True
        self.navigation[REJOIN] = True
        self.stages[0].entry_navigation = copy.deepcopy(self.navigation)


#: The navigation-context key that turns on the router's snap fallback (local change 11).
SNAP_FALLBACK = "route_snap_fallback"
#: The navigation-context key that has the step guard check walls along the braking path (12).
BRAKE_PATH = "guard_brake_path"
#: The navigation-context key that lets the router link a robot outside the corridor back (13).
REJOIN = "route_rejoin"


def configuration(steps):
    from .crossing_demo import configuration as demos

    return demos(steps)


#: The byte budget that stands for none: no episode comes near it.
UNBUDGETED = 10**12
#: The budgets measured (bytes a robot may send in an episode): CoPH's own default (240 kB) and
#: steps of 4 about it. With nothing budgeted, the field's packets pass 15, 60 and 240 kB about 2,
#: 5 and 16 s into an episode, and 1 MB at about 67 s; coverage messages alone come to 21-58 kB.
BUDGETS = (1_000_000, 240_000, 60_000, 15_000)
#: What a ``budget_skip`` event says was not sent: a field packet (its status query and reply and
#: its payload), or a coverage message.
SKIPPED = ("field", "coverage")


def communication(byte_budget=None):
    """The demos' channel with the hazard demo's TTL: no byte budget (Aditya's answer 2), or
    ``byte_budget`` bytes a robot may send in an episode."""
    from .cooperative import CommunicationConfig

    return CommunicationConfig(
        byte_budget=UNBUDGETED if byte_budget is None else int(byte_budget), ttl=TTL
    )


def learner(spec, agent, cfg, x, comm, mode="full"):
    """Robot ``agent``'s CoPH learner; ``mode`` "frozen" learns nothing (:data:`FROZEN`)."""
    return FloorLearner(
        cfg,
        x,
        tuple(spec["goals"][agent]),
        mode=mode,
        agent_id=str(agent),
        communication=comm,
        network=(
            tuple(map(tuple, spec["network_nodes"])),
            tuple(map(tuple, spec["network_edges"])),
        ),
        risk_weight=spec["risk_weights"][agent],
        unknown_risk=spec["unknown_risk"],
    )


# ── the coverage message ───────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CoverageMessage:
    """What a robot tells the other about the floor: the cells it visited since its last message
    (cell, time), its claim (the nodes of the run it is on; empty in ``vtask``), and the nodes it
    believed wet and has since found dry, cleaned or by sensing (node, time)."""

    schema: int
    sender: str
    recipient: str
    identity: str
    timestamp: float
    q: tuple
    mode: str
    claim: tuple
    visits: tuple
    dried: tuple

    def bytes(self):
        return len(json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode())


def _ms(t):
    return round(float(t), 3)


# ── the planner ────────────────────────────────────────────────────────────────────────────────


class Planner:
    """One robot's coverage layer: what it knows of the floor, and its next goal.

    - ``visits``: its own last visit per cell; ``heard``: the other's, from coverage messages.
    - ``wet``: the nodes it believes wet, {node: dict(first, last, value, source)}. Its own sensor
      readings make a node wet (a reading at or above :data:`WET` nearest it) or dry (every reading
      nearest it below half that), each at the reading's time; a node it believes wet, dry only
      from within :data:`LOOK`, or from anywhere on clean floor (every reading nearest it at most
      :data:`CLEAR`, one of them within :data:`SPOT` of where it read wet). A field packet the
      robot's CoPH
      learner accepted makes a node wet too ("told"): an anchor at or above :data:`WET` nearest it.
      An anchor inside the sender's sensor disc when it sent is fresh, sensed then. Any other anchor
      is the sender's older evidence (its retained stages), which is not taken against a node the
      robot has since found dry.
    - ``cleaned``: when it last knew each node dry, by its own sensing or heard.
    - ``dried``: the nodes it believed wet and then found dry, {node: time}, which its coverage
      messages report.

    :meth:`decide` sets the learner's goal (``learner.goal``). The router and the controller are
    CoPH's own, unchanged."""

    def __init__(self, spec, agent, approach, sensor_radius=1.25):
        self.spec, self.agent, self.approach = spec, agent, approach
        self.sensor_radius = sensor_radius
        self.centres = grid(spec)
        self.blocks = block_cells(spec)
        self.nodes = np.asarray(spec["network_nodes"], float)
        self.neighbours = [[] for _ in self.nodes]
        for i, j in spec["network_edges"]:
            self.neighbours[i].append(j)
            self.neighbours[j].append(i)
        #: node index by lattice position (column, row): a floor with blocked blocks leaves some out
        self.index = {(int(round(x)), int(round(y))): k for k, (x, y) in enumerate(self.nodes)}
        self.walls = tuple(tuple(o) for o in spec.get("obstacles", ()))
        self.cleaner = agent == spec["cleaner"]
        n = len(self.centres)
        self.visits = np.full(n, -np.inf)
        self.heard = np.full(n, -np.inf)
        self.sent_visits = np.full(n, -np.inf)
        self.claim_other = ()
        self.claim_heard = -math.inf  # when the last coverage message came
        self.lapsed = []  # (time, claim) each time the other's claim lapsed
        self.wet = {}
        self.cleaned = {}
        self.dried = {}
        self.sent_dried = {}
        self.tried = set()  # spill nodes the cleaner reached and found still wet
        self.goal = None  # a node index
        self.goal_since = -math.inf  # when it chose its goal
        self.mode = "start"
        self.run, self.progress = [], -1  # its run, and the last node of it reached
        self.events = []  # goal changes, and what it learned of spills
        self.idle = 0.0
        self.other = None  # the other robot's state (x, y, vx, vy) while sensed, else None
        self.other_heading = None  # its last heading seen moving (a unit vector)
        self.giving_way = None  # dict(node, until, resume) while giving way
        self.gave_way = []  # (time, node) each time it gave way
        self.gave_up = False  # its last give-way ended before it reached its node
        #: The division of labour carried from an earlier episode (:meth:`set_prior`): the blocks
        #: this robot covered first then, and the blocks the other did. Empty: none carried.
        self.prior_own, self.prior_other = (), ()
        #: Spill sites carried from earlier episodes (:meth:`set_sites`): the remembered sites
        #: (x, y, episodes seen wet, when first seen wet then), their nearest nodes, how many
        #: spills the robot found in the last episode, and by when spills came then. Empty: none
        #: carried.
        self.site_memory, self.sites, self.expected = [], (), None
        self.spills_by = -math.inf
        self.found = []  # where it first found each spill this episode (SPILL_APART apart)
        self.checks = 0  # the site looks it set out on
        #: How the cleaner uses the sites while it has floor to cover (:data:`WATCH_MODES`), and
        #: whether the avoider starts its runs at them before spills come.
        self.watch, self.avoider_early = "after", True
        self.pulls = 0  # the coverage runs it started toward a site

    def set_sites(self, sites, expected=None):
        """Carry spill sites into this episode (``spill_sites``' ``sites`` kind): ``sites``,
        [x, y, episodes seen wet, first seen wet] each, as :func:`carry_out` remembers them, and
        ``expected``, the spills found in the episode before. While it watches (:meth:`watching`),
        the cleaner, once it has no floor of its own left to cover, looks at a site it has not
        seen dry for :data:`WATCH` (:meth:`due`) rather than patrol, and the avoider starts its
        runs at sites it has not covered (the layer only)."""
        self.site_memory = [list(map(float, p)) for p in sites]
        self.sites = tuple(sorted({self.nearest_node(p[:2]) for p in self.site_memory}))
        self.expected = None if expected is None else int(expected)
        # Spills came by the latest time a remembered site was first seen wet (:meth:`due`).
        times = [p[3] for p in self.site_memory]
        self.spills_by = max(times) if times else -math.inf

    def watching(self, t):
        """Whether the remembered sites still matter: some are carried, and it has found fewer
        spills this episode than it found in the last."""
        if not self.sites:
            return False
        return self.expected is None or len(self.found) < self.expected

    def due(self, t):
        """The cleaner's remembered sites due a look: not believed wet, and last seen dry before
        spills came by (:attr:`spills_by`), so one may have come since; and either not seen dry
        for :data:`WATCH` (counted from the episode's start) or past :attr:`spills_by`. A site
        seen dry after spills came by needs no more looks: each takes one look at most once no
        more spills come. A cleaner that remembered three of four sites and looked at them every
        :data:`WATCH` for as long as a spill it expected was missing went back to the three, dry,
        until 250 s, and the spill at the fourth waited 210 s (pilot, 2026-12-19)."""
        if not (self.cleaner and self.watching(t)):
            return []
        out = []
        for n in self.sites:
            seen = self.cleaned.get(n, -math.inf)
            if n in self.wet or seen >= self.spills_by:
                continue
            if t >= self.spills_by or t - max(seen, 0.0) >= WATCH:
                out.append(n)
        return out

    def pull_site(self, t, dist):
        """The remembered site a new coverage run of the cleaner's starts toward
        (:attr:`watch` ``"pull"``): of the sites due a look (:meth:`due`) it can reach, the one
        it has not seen dry for longest; None while none is due."""
        if self.watch != "pull":
            return None
        due = [n for n in self.due(t) if np.isfinite(dist[n])]
        if not due:
            return None
        return min(due, key=lambda n: (max(self.cleaned.get(n, -math.inf), 0.0), dist[n], n))

    def _looked(self):
        """A site look is done once the robot has seen its node dry since it set out, or wet."""
        return self.goal in self.wet or self.cleaned.get(self.goal, -math.inf) > self.goal_since

    def set_prior(self, own, other):
        """Carry a division of labour into this episode (``coverage_series``' ``prior``): ``own``
        and ``other``, lattice positions (column, row) of the blocks this robot and the other
        covered first in an earlier episode. Positions with no block on this floor drop out. Until
        no block of its own share is left to it, the layer leaves the other's share alone, as it
        leaves a claim (:meth:`candidates`)."""
        self.prior_own = tuple(sorted(self.index[p] for p in map(tuple, own) if p in self.index))
        self.prior_other = tuple(
            sorted(self.index[p] for p in map(tuple, other) if p in self.index)
        )

    # what it knows ───────────────────────────────────────────────────────────────────────────

    def nearest_node(self, q):
        return int(np.argmin(np.linalg.norm(self.nodes - np.asarray(q, float)[:2], axis=1)))

    def visit(self, a, b, t):
        """Its own move from ``a`` to ``b``, ending at ``t``."""
        self.visits[swept(self.centres, a, b, self.spec["coverage"]["brush"])] = t

    def known(self):
        """Cells it knows covered (by either robot)."""
        return np.isfinite(self.visits) | np.isfinite(self.heard)

    def covered_nodes(self):
        return np.all(self.known()[self.blocks], axis=1)

    def last_visit(self):
        """Per node, the oldest last visit among its cells that it knows of."""
        return np.min(np.maximum(self.visits, self.heard)[self.blocks], axis=1)

    def _wet(self, node, t, value, source, at=None):
        at = self.nodes[node] if at is None else np.asarray(at, float)[:2]
        held = self.wet.get(node)
        if held is None:
            self.wet[node] = dict(first=t, last=t, value=value, source=source, at=at)
            self.events.append(dict(kind="wet", time=t, node=node, source=source, value=value))
            if all(math.dist(at, f) >= SPILL_APART for f in self.found):
                self.found.append(tuple(map(float, at)))
        elif t >= held["last"]:
            held.update(last=t, value=value, at=at)

    def _dry(self, node, t, source):
        self.cleaned[node] = max(self.cleaned.get(node, -math.inf), t)
        held = self.wet.get(node)
        if held is not None and held["last"] <= t + 1e-9:
            del self.wet[node]
            self.tried.discard(node)
            if source != "told":
                self.dried[node] = t
            self.events.append(dict(kind="dry", time=t, node=node, source=source))

    def sense(self, observation, t):
        """Its own sensor readings at ``t``. A node it believes wet it finds dry only from within
        :data:`LOOK` of it: a low reading further off is one dry point of the node's block, not
        the block, so the cleaner goes and looks, and the avoider leaves it to the cleaner. Clean
        floor (every reading nearest the node at most :data:`CLEAR`) it believes from anywhere.

        The sensor samples a coarse grid that moves with the robot (``world.sense``), so a node at
        a spill's edge, a metre or more away, reads wet from one spot and dry from the next. Until
        2026-12-17 a robot then turned to the node and away, every second or two, for the rest of
        the episode: the cleaner between cleaning it and covering, the avoider between covering it
        and leaving it to the cleaner (5 of the topology ladder's 11 stalled aisles episodes,
        re-run with the give-way fixes; the node across a wall in 4). Those far readings were
        0.038 to 0.15, a spill's tail. Once the spill is cleaned its floor reads the background,
        0.02; without :data:`CLEAR` the robots then went to look at each of its edge nodes, and
        on the open floor covered it about 15 s later (2026-12-18).

        Clean floor counts only near where the node read wet (within :data:`SPOT` of the reading
        that last made it wet), which rules out the spill that wet it. A block is a metre across,
        and a spill's tail falls from :data:`WET` to :data:`CLEAR` in half a metre: a clean
        reading on the block's far side says nothing of the near side. On the aisles (seeds
        81005, 81008 and 81009, coverage_frozen, 2026-12-18) the cleaner read a node wet at its
        sensor's edge, a lane or two from the spill, turned to it, and a step on found it dry by
        a reading 0.65 m from the wet one; it turned back, read it wet again, and so on every 2 or
        3 s, for a minute or more each time. Those spills took 188 and 221 s to clean, or were
        never cleaned."""
        here = getattr(observation, "sensor_center", None)
        best, spot = {}, {}
        for r in observation.readings:
            n = self.nearest_node(r.q)
            if float(r.value) > best.get(n, -math.inf):
                best[n], spot[n] = float(r.value), r.q
        for n, v in sorted(best.items()):
            if v >= WET:
                self._wet(n, t, v, "sensed", at=spot[n])
            elif v < WET / 2:
                if n in self.wet and here is not None:
                    near = float(np.linalg.norm(np.asarray(here, float) - self.nodes[n])) <= LOOK
                    clean = v <= CLEAR and self._clean_at(self.wet[n]["at"], observation)
                    if not (near or clean):
                        continue  # believed wet: only a close look, or clean floor where it read wet
                self._dry(n, t, "sensed")

    @staticmethod
    def _clean_at(at, observation):
        """Whether a reading within :data:`SPOT` of ``at`` is clean floor (at most :data:`CLEAR`)."""
        return any(
            float(r.value) <= CLEAR and math.dist(r.q[:2], at) <= SPOT for r in observation.readings
        )

    def told(self, packet, t):
        """A field packet its learner accepted (``assimilate``'s reason ``eligible``)."""
        q = np.asarray(packet.q, float)[:2]
        for a in packet.anchors:
            if a[2] < WET:
                continue
            n = self.nearest_node(a[:2])
            fresh = float(np.linalg.norm(np.asarray(a[:2], float) - q)) <= self.sensor_radius + 0.05
            dry = self.cleaned.get(n)
            if dry is not None and not (fresh and packet.timestamp > dry + 1e-9):
                continue
            self._wet(n, float(packet.timestamp), float(a[2]), "told", at=a[:2])

    def ingest(self, m, t):
        """A coverage message from the other robot."""
        for cell, when in m.visits:
            self.heard[int(cell)] = max(self.heard[int(cell)], float(when))
        self.claim_other = tuple(int(n) for n in m.claim)
        self.claim_heard = float(t)
        for node, when in m.dried:
            self._dry(int(node), float(when), "told")

    def message(self, t, q, recipient):
        """The coverage message to send now: what changed since the last one. :meth:`unsend`
        takes it back."""
        self.unsent = (self.sent_visits, dict(self.sent_dried))
        fresh = np.flatnonzero(self.visits > self.sent_visits)
        self.sent_visits = self.visits.copy()
        dry = sorted(n for n, when in self.dried.items() if self.sent_dried.get(n) != when)
        for n in dry:
            self.sent_dried[n] = self.dried[n]
        claim = ()
        if self.approach == "layer":
            if self.mode == "cover":
                claim = tuple(int(n) for n in self.run[max(self.progress, 0) :])
            elif self.mode in ("clean", "patrol") and self.goal is not None:
                claim = (int(self.goal),)
        return CoverageMessage(
            1,
            str(self.agent),
            str(recipient),
            f"{self.agent}:cov:{t:.9f}",
            _ms(t),
            (_ms(q[0]), _ms(q[1])),
            self.mode,
            claim,
            tuple((int(c), _ms(self.visits[c])) for c in fresh),
            tuple((int(n), _ms(self.dried[n])) for n in dry),
        )

    def unsend(self):
        """The last :meth:`message` was not sent (the byte budget): its visits and dried nodes go
        in the next one."""
        self.sent_visits, self.sent_dried = self.unsent

    def spill_targets(self):
        """The known spills: per 4-connected group of wet nodes, its wettest node the cleaner has
        not tried. A group it has tried every node of waits while another group has a node to
        try; once every group's nodes are tried, all are tried again.

        Seed 81006 on the rooms floor (all three coverage arms, 2026-12-18): a spill just south
        of a wall read wet at the node across it, a group of its own, since no lane crosses the
        wall. Until then a group tried in full was tried again at once: the cleaner, at that
        node and finding it still wet, picked it again, the nearest spill node, at every step
        from 75 s to the horizon, and never went round to the spill's own nodes."""
        left, groups = set(self.wet), []
        while left:
            seed = min(left)
            group, todo = {seed}, [seed]
            while todo:
                n = todo.pop()
                for m in self.neighbours[n]:
                    if m in left and m not in group:
                        group.add(m)
                        todo.append(m)
            left -= group
            groups.append(group)
        if not any(group - self.tried for group in groups):
            self.tried -= set().union(*groups)
        return [
            (max(group - self.tried, key=lambda n: (self.wet[n]["value"], -n)), group)
            for group in groups
            if group - self.tried
        ]

    # its route costs ─────────────────────────────────────────────────────────────────────────

    def costs(self, learner, q):
        """Its route cost from ``q`` to every node, on CoPH's own priced graph (the router's
        ``graph_costs``, at its own risk weight over its own route field)."""
        from .maze_geometry import network
        from .maze_learning import graph_costs
        from .route_field import field_key

        ctx = learner.navigation
        graph, _, _ = graph_costs(
            tuple(tuple(a) for a in ctx.get("terrain_anchors", [])),
            tuple(tuple(o) for o in ctx.get("reported_geometry", [])),
            network(ctx),
            field_key(ctx),
            ctx.get("risk_weight", 1.0),
            ctx.get("unknown_risk", 1.0),
        )
        from .maze_geometry import obstacle_clear

        q = np.asarray(q, float)[:2]
        dist = np.full(len(self.nodes), np.inf)
        heap = []
        for k in np.flatnonzero(np.linalg.norm(self.nodes - q, axis=1) <= 1.0 + 1e-9):
            if self.walls and not obstacle_clear(q, self.nodes[k], self.walls, margin=0.0):
                continue  # across a wall: reached by the lanes, not straight
            dist[k] = float(np.linalg.norm(self.nodes[k] - q))
            heapq.heappush(heap, (dist[k], int(k)))
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i] + 1e-12:
                continue
            for j, c in graph[i]:
                if d + c < dist[j] - 1e-12:
                    dist[j] = d + c
                    heapq.heappush(heap, (dist[j], j))
        return dist

    # its goal ────────────────────────────────────────────────────────────────────────────────

    def candidates(self, claims=True):
        """Nodes worth covering: not known covered, not believed wet (the avoider leaves wet floor
        to the cleaner), not claimed by the other robot (the layer only). With a division of
        labour carried in (:meth:`set_prior`, the layer only), not in the other's share either
        while any block of this robot's own share is still a candidate."""
        ok = ~self.covered_nodes()
        if not self.cleaner:
            for n in self.wet:
                ok[n] = False
        if claims:
            for n in self.claim_other:
                ok[n] = False
            if self.prior_other and any(ok[n] for n in self.prior_own):
                for n in self.prior_other:
                    ok[n] = False
        return ok

    def _set(self, learner, node, mode, reason, t, run=()):
        node = int(node)
        changed = node != self.goal or mode != self.mode
        self.goal, self.mode, self.run = node, mode, [int(n) for n in run]
        if changed:
            self.goal_since = float(t)
            learner.goal = tuple(map(float, self.nodes[node]))
            self.events.append(
                dict(kind="goal", time=t, node=node, mode=mode, reason=reason, run=list(self.run))
            )

    def _patrol(self, learner, q, t, dist, claims):
        options = np.isfinite(dist)
        if not self.cleaner:
            for n in self.wet:
                options[n] = False
        if claims:
            for n in self.claim_other:
                options[n] = False
        here = self.nearest_node(q)
        if options.sum() > 1:
            options[here] = False
        if not options.any():
            self._set(learner, here, "idle", "nothing to do", t)
            return
        last = self.last_visit()
        pick = min(np.flatnonzero(options), key=lambda n: (last[n], dist[n], n))
        self._set(learner, pick, "patrol", "oldest visit", t)

    def _reached(self, q):
        if self.goal is None:
            return False
        if self.mode == "patrol":
            # A patrol goal is reached when its block is visited: all four cells swept (by
            # either robot, as far as it knows) since it chose the goal. At REACHED from the
            # centre a robot that came in at an angle can turn back with a far cell unswept, and
            # the block then stays the oldest, so the robot keeps coming back to it.
            return bool(self.last_visit()[self.goal] > self.goal_since)
        reach = REACHED_CLEAN if self.mode == "clean" else REACHED
        return float(np.linalg.norm(q - self.nodes[self.goal])) < reach

    def see(self, other):
        """The other robot's state as sensed this step (None out of range)."""
        self.other = None if other is None else np.asarray(other, float)
        if self.other is not None and len(self.other) >= 4:
            v = self.other[2:4]
            if float(np.hypot(v[0], v[1])) > HELD[1]:
                self.other_heading = v / float(np.hypot(v[0], v[1]))

    def route(self, a, goal):
        """A shortest run along the lanes from ``a`` to the node ``goal``, as points: ``a``, then
        the nodes. The first lane is the straight line to a node within 1 m, not across a wall.
        None if the goal cannot be reached."""
        from .maze_geometry import obstacle_clear

        a = np.asarray(a[:2], float)
        goal = int(goal)
        dist = np.full(len(self.nodes), np.inf)
        prev = np.full(len(self.nodes), -1)
        heap = []
        for k in np.flatnonzero(np.linalg.norm(self.nodes - a, axis=1) <= 1.0 + 1e-9):
            if self.walls and not obstacle_clear(a, self.nodes[k], self.walls, margin=0.0):
                continue
            dist[k] = float(np.linalg.norm(self.nodes[k] - a))
            heapq.heappush(heap, (dist[k], int(k)))
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i] + 1e-12:
                continue
            if i == goal:
                break
            for j in self.neighbours[i]:
                e = d + float(np.linalg.norm(self.nodes[j] - self.nodes[i]))
                if e < dist[j] - 1e-12:
                    dist[j], prev[j] = e, i
                    heapq.heappush(heap, (e, int(j)))
        if not np.isfinite(dist[goal]):
            return None
        nodes = [goal]
        while prev[nodes[-1]] >= 0:
            nodes.append(int(prev[nodes[-1]]))
        return np.vstack([a] + [self.nodes[n] for n in reversed(nodes)])

    def give_way(self, learner, q, t, other_goal=None, firm=False):
        """Give way to the other robot: drive along the floor's lanes, never past the other robot,
        to the nearest node clear of its route, and wait there. Returns whether there was one. A
        robot deeper in an aisle than the other's goal, with the other between it and the mouth,
        has none unless it is already clear (the runner then has the other robot give way,
        ``firm``: it keeps on to its node when it loses sight of the other, since the other
        needs the aisle clear, not just itself out of sight; only reaching it, or
        :data:`GIVE_WAY_REACH`, ends it).

        Seed 81002 (coverage_frozen) on the aisles, 2026-12-18: the avoider, deeper in an aisle
        than the cleaner's goal, its last block, had no way out. The cleaner gave way toward the
        hall, lost sight of the avoider 0.4 m on, beyond the sensor's range, and took its goal up
        again, claiming it once more, so the avoider, beside that block, left it to the cleaner:
        every 6 s from 183 s to the horizon.

        - The route is the other's, told when they meet (``other_goal``): a shortest run along
          the lanes from the other robot to its goal. A node is clear of it at
          :data:`SEPARATION`, so in a lane the robot backs out to a junction and steps aside, or
          goes on past the other's goal. With no goal told, the route is the line through the
          other robot along its last heading seen moving, both ways (toward this robot if it has
          not been seen moving).
        - A lane passes the other robot when it comes closer to it than :data:`GUARD`, or closer
          than the robot already is. The first lane is the straight line to a node within 1 m,
          not across a wall.

        Before 2026-12-17 the robot took the neighbouring node farthest from a 2 m stretch of the
        line, which could lie behind the other robot in a 1 m aisle: the robot drove at it and
        waited there for good (5 of the topology ladder's walled-floor timeouts on 2026-12-12).
        Until later that day the line of travel stood for the route even when a goal was known.
        Two robots face to face in an aisle, each jiggling at the other, have no steady heading,
        so a node further along the same aisle could pass for clear: they took turns giving way
        inside it for the rest of the episode (7 of 11 stalled episodes re-run with the first
        fix)."""
        from .maze_geometry import obstacle_clear

        if self.giving_way is not None or self.other is None:
            return False
        q = np.asarray(q[:2], float)
        c = self.other[:2]
        route = self.route(c, other_goal) if other_goal is not None else None
        if route is None:
            heading = self.other_heading
            if heading is None:
                toward = q - c
                heading = toward / max(float(np.hypot(*toward)), 1e-9)
            across = np.array([-heading[1], heading[0]])

            def clear(p):
                return abs(float((p - c) @ across)) >= SEPARATION

        else:

            def clear(p):
                return polyline_distance(p, route) >= SEPARATION

        def passes(a, b):
            d = b - a
            k = float(np.clip((c - a) @ d / max(float(d @ d), 1e-20), 0.0, 1.0))
            near = float(np.linalg.norm(a + k * d - c))
            return near < min(GUARD, float(np.linalg.norm(a - c))) - 1e-9

        dist = np.full(len(self.nodes), np.inf)
        heap = []
        for k in np.flatnonzero(np.linalg.norm(self.nodes - q, axis=1) <= 1.0 + 1e-9):
            if self.walls and not obstacle_clear(q, self.nodes[k], self.walls, margin=0.0):
                continue  # across a wall
            if not passes(q, self.nodes[k]):
                dist[k] = float(np.linalg.norm(self.nodes[k] - q))
                heapq.heappush(heap, (dist[k], int(k)))
        node = None
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i] + 1e-12:
                continue
            if clear(self.nodes[i]):
                node = i
                break
            for j in self.neighbours[i]:
                if passes(self.nodes[i], self.nodes[j]):
                    continue
                e = d + float(np.linalg.norm(self.nodes[j] - self.nodes[i]))
                if e < dist[j] - 1e-12:
                    dist[j] = e
                    heapq.heappush(heap, (e, int(j)))
        if node is None:
            return False
        self.giving_way = dict(
            node=int(node),
            until=None,
            deadline=float(t) + GIVE_WAY_REACH,
            firm=bool(firm),
            resume=(self.goal, self.mode, list(self.run), self.progress),
        )
        self.gave_way.append((t, int(node)))
        why = "the cleaner has right of way" if not self.cleaner else "the avoider has no way out"
        self._set(learner, node, "give way", why, t)
        return True

    def decide(self, learner, x, t, dt):
        """Set the robot's goal for the next step."""
        q = np.asarray(x[:2], float)
        if self.claim_other and t - self.claim_heard > CLAIM_LAPSE:
            # The other has gone silent (its byte budget): its claim is no longer kept. What it
            # last said it visited stays known.
            self.lapsed.append((t, list(self.claim_other)))
            self.claim_other = ()
        if self.mode in ("patrol", "idle", "give way"):
            self.idle += dt
        if self.giving_way is not None:
            g = self.giving_way
            if g["until"] is None and np.linalg.norm(q - self.nodes[g["node"]]) < REACHED:
                g["until"] = t + GIVE_WAY_HOLD
            # it waits there, or on the way there until GIVE_WAY_REACH, while it senses the other
            waiting = t < g["deadline"] if g["until"] is None else t < g["until"]
            if waiting and (self.other is not None or (g.get("firm") and g["until"] is None)):
                return
            goal, mode, run, progress = g["resume"]
            self.giving_way = None
            self.gave_up = g["until"] is None and t >= g["deadline"]
            if goal is not None and mode not in ("start", "give way"):
                self.progress = progress
                self._set(learner, goal, mode, "after giving way", t, run)
            else:
                self.goal, self.mode = None, "start"
        if self.mode == "clean" and self._reached(q) and self.goal in self.wet:
            self.tried.add(self.goal)  # there, and still wet: try the group's next wettest node
        if self.approach == "vtask":
            self._vtask(learner, q, t)
        else:
            self._layer(learner, q, t)

    def _vtask(self, learner, q, t):
        """The goal is the nearest point of the uncovered set (with known spills, at a third of
        their route cost, for the cleaner), re-chosen at every step: V_task = 0.5 k d(q, U)^2."""
        dist = self.costs(learner, q)
        ok = self.candidates(claims=False) & np.isfinite(dist)
        options = [
            (float(dist[n]), int(n), "cover", "nearest uncovered") for n in np.flatnonzero(ok)
        ]
        if self.cleaner:
            for node, _ in self.spill_targets():
                if np.isfinite(dist[node]):
                    options.append(
                        (float(dist[node]) / SPILL_PRIORITY, int(node), "clean", "nearest spill")
                    )
        if not options:
            # U is empty: patrol, keeping a target until it is reached. Re-chosen every step, two
            # targets equally long unvisited can trade places as the robot nears one (it never
            # takes the node it is on), and it dithers between them.
            if self.mode != "patrol" or self._reached(q):
                self._patrol(learner, q, t, dist, claims=False)
            return
        _, node, mode, reason = min(options)
        self._set(learner, node, mode, reason, t)

    def _layer(self, learner, q, t):
        """Keep the plan unless something changed: a new run only when the run is done, the goal
        is reached, a spill turns up (the cleaner), wet floor or the other's claim cuts in."""
        covered = self.covered_nodes()
        targets = self.spill_targets() if self.cleaner else []
        repick = self.goal is None or self.mode in ("start", "idle")
        due = self.due(t)
        if self.mode == "clean":
            repick = repick or self._reached(q) or self.goal not in self.wet
        elif self.mode == "check":
            repick = repick or bool(targets) or self._looked()
        elif self.mode == "patrol":
            repick = (
                repick
                or self._reached(q)
                or bool(targets)
                or bool(self.candidates().any())
                or bool(due)
            )
        elif self.mode == "cover":
            for k in range(self.progress + 1, len(self.run)):
                if np.linalg.norm(q - self.nodes[self.run[k]]) < REACHED:
                    self.progress = k
            ahead = [n for n in self.run[self.progress + 1 :] if not covered[n]]
            if self.progress < 0:  # not at the run yet: its first uncovered node is the entry
                ahead = [n for n in self.run if not covered[n]]
            if targets or not ahead:
                repick = True  # a spill to clean, or nothing left ahead (missed blocks behind
                # it are ordinary candidates again)
            elif not self.cleaner and any(n in self.wet for n in ahead):
                repick = True
            elif self.agent == 1 and set(ahead) & set(self.claim_other):
                repick = True  # both claimed the same blocks: agent 1 yields
            else:
                goal = ahead[0] if self.progress < 0 else ahead[-1]
                if goal != self.goal:
                    self._set(learner, goal, "cover", "along the run", t, self.run)
        if not repick:
            return
        dist = self.costs(learner, q)
        best = None
        for node, group in targets:
            if np.isfinite(dist[node]) and (best is None or (dist[node], node) < best[0]):
                best = ((dist[node], node), node, group)
        if best is not None:
            _, node, group = best
            told = any(self.wet[n]["source"] == "told" for n in group)
            self._set(learner, node, "clean", "spill told" if told else "spill sensed", t)
            return
        ok = self.candidates() & np.isfinite(dist)
        if not ok.any():
            due = [n for n in due if np.isfinite(dist[n])]
            if due:
                # Nothing left to cover: a remembered spill site not seen dry for WATCH, rather
                # than the patrol's oldest block (the cleaner only). Looks taken while the cleaner
                # still had floor to cover (pilot, 2026-12-19) took it off its own runs: told the
                # true sites, it drove 32 m against 24 m and the team covered the floor 8 to 26 s
                # later, where cleaning was not what the episode waited for.
                self.checks += 1
                self._set(learner, min(due, key=lambda n: (dist[n], n)), "check", "spill site", t)
                return
            self._patrol(learner, q, t, dist, claims=True)
            return
        # the avoider covers remembered spill sites first, before their spills come
        early = set()
        if not self.cleaner and self.avoider_early and self.watching(t) and t < self.spills_by:
            early = set(self.sites)
        pull = self.pull_site(t, dist) if self.cleaner else None
        if pull is None:
            start = min(np.flatnonzero(ok), key=lambda n: (n not in early, dist[n], n))
        else:
            # the cleaner covers toward the site most overdue a look, rather than drive out to it
            toward = np.linalg.norm(self.nodes - self.nodes[pull], axis=1)
            start = min(np.flatnonzero(ok), key=lambda n: (dist[n] + SITE_PULL * toward[n], n))
            self.pulls += 1
        runs = []
        for axis in (0, 1):  # along x (the longer lanes) first, so ties go to x
            line = [int(start)]
            for step in (-1, 1):
                n = int(start)
                while True:
                    c, r = (int(round(v)) for v in self.nodes[n])
                    m = self.index.get((c + step, r) if axis == 0 else (c, r + step))
                    if m is None or m not in self.neighbours[n] or not ok[m]:
                        break  # the floor's edge, a blocked block, a wall, or no work there
                    n = m
                    line = line + [n] if step == 1 else [n] + line
            runs.append(line)
        run = max(runs, key=len)
        if dist[run[-1]] < dist[run[0]]:
            run = run[::-1]
        self.progress = 0 if np.linalg.norm(q - self.nodes[run[0]]) < REACHED else -1
        self._set(learner, run[-1] if self.progress == 0 else run[0], "cover", "new run", t, run)


# ── the other robot ────────────────────────────────────────────────────────────────────────────


def polyline_distance(p, points):
    """The distance from ``p`` to the polyline through ``points``."""
    p = np.asarray(p, float)
    points = np.asarray(points, float)
    if len(points) == 1:
        return float(np.linalg.norm(p - points[0]))
    a, b = points[:-1], points[1:]
    d = b - a
    k = np.clip(
        np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-20), 0, 1
    )
    return float(np.min(np.linalg.norm(a + k[:, None] * d - p, axis=1)))


def held_up(steps, track, dt):
    """Whether a robot is held up by the other going by its net movement: in sight of it and
    shaped by it for the last ``HELD[0]`` steps (``steps`` in a row), and it moved less than
    ``HELD[0] * dt * HELD[1]`` net over them (``track``: its positions, oldest first, the latest
    this step's). :data:`STANDOFF` of this in a row is a stand-off, and one of the two gives way.

    :data:`HELD`'s test is each step's speed, and two robots face to face in a doorway can jitter
    past it: on the floor ladder (spill sites series 6, seed 84604 on the rooms floor,
    2026-12-21) the cleaner, bound for a spill, and the avoider, bound for its next run, each
    moved at most 1.7 cm in any 8 steps from 90 s on, but one step in a few was faster than
    0.05 m/s, so neither count reached 8 until 270 s. The avoider gave way then, and the episode
    ran out at 300 s with 92 % of the floor covered. Net movement alone would have changed 208 of
    that day's 672 episodes, most by a step or two; :data:`STANDOFF` leaves the speed test as it
    was and changes only stand-offs it misses for 10 s: in those 672 episodes, only that one
    (176 s); the next longest was 7.7 s."""
    n = HELD[0]
    if steps < n or len(track) <= n:
        return False
    moved = float(np.linalg.norm(np.subtract(track[-1], track[-1 - n])[:2]))
    return moved < n * dt * HELD[1]


def give_way_turn(planners, agents, x, t, yielder, done, goals):
    """The two are held up and have told each other their ``goals``: one gives way. The avoider
    (``yielder``) is asked first and the cleaner if it has no way out, except after the avoider
    has given up on its last give-way: then the cleaner is asked first, that once. Returns the
    robot that gave way, or None. Either way, a cleaner giving way does so ``firm``
    (:meth:`Planner.give_way`): the avoider could not get out of its way, so it needs the lane
    clear, not just the cleaner out of sight.

    Seed 81003 (off) on the islands, 2026-12-18: both robots made for the node east of the second
    island. The avoider, pressed into the island's corner 0.77 m from the cleaner, gave way to a
    node it could reach only past the cleaner, gave up after :data:`GIVE_WAY_REACH`, and was asked
    again: every 20 s from 121 s to the horizon, the cleaner held all the while.

    Spill sites series 9 and 11, episode 5 on the aisles (seeds 84905 and 85105, every arm),
    2026-12-21: the cleaner, bound for node (5, 1) (in series 11, (5, 4)), which it had read wet
    across the wall from a spill in the next aisle, met the avoider in the aisle. The avoider gave
    way to the node past the cleaner's goal but stopped 0.39 m short of it, pinned to the aisle's
    wall 0.87 m from the cleaner, which stopped 0.28 m short of its own node: neither moved until
    the avoider gave up, 20 s on. The cleaner, asked first, gave way toward the hall, but not
    firm: it lost sight of the avoider following it out 6 s on, turned back into the aisle, met
    the avoider still in it, and the avoider gave way deeper again: every 39 s to the horizon
    (57 % and 92 % of the floor covered)."""
    first = yielder
    if planners[yielder].gave_up and not done[1 - yielder]:
        first = 1 - yielder
        planners[yielder].gave_up = False
    second = 1 - first
    if planners[first].give_way(
        agents[first], x[first], t, other_goal=goals[second], firm=first != yielder
    ):
        return first
    if not done[second] and planners[second].give_way(
        agents[second], x[second], t, other_goal=goals[first], firm=True
    ):
        return second
    return None


def other_robot(q, other, sensor_radius, cfg, walls=()):
    """What a robot at state ``q`` (x, y, vx, vy) gives its controller about the other robot
    (``navigation.guarded_control``): ``(projection, guard, offset)``, or None when it is out of
    sensor range. The discs are ``(x, y, r)``; each keeps the robot ``r + 0.12 + safety_margin``
    from its centre.

    With a wall (a slab of ``walls``) between the two, there is no lane to share: the projection
    has the guard's disc alone and there is no offset. Before 2026-12-17 two robots in
    neighbouring aisles, heading opposite ways, each moved over to its right, so both pressed to
    the wall between them, too close to pass, and held each other off for good (seed 81002 on
    the aisles).

    - The offset moves the routed target :data:`PASS` to the robot's right, across its heading
      (toward the other robot when it is standing), scaled by how far ahead the other robot is
      (the cosine between that heading and the line to it, none behind). Two robots meeting on a
      lane each move over to their right and pass; the routed controller would otherwise pull
      each back to the lane's centre line, into the other.

    - The projection's disc shapes the force: the robot is kept :data:`SEPARATION` from the other
      robot's centre shifted :data:`KEEP_RIGHT` to this robot's left (across the line between
      them), so a head-on approach turns right, and two robots meeting pass on their right.
    - The guard's disc is the hard limit, on the other's true centre at :data:`GUARD`. It joins
      the projection too (:func:`avoidance`), so the force never closes the gap past it, and the
      step guard keeps the robot's step and its straight braking path outside it. That leaves one
      step of the other robot's motion (at most 0.12 m at 1 m/s) before the bodies would touch.

    Already closer than either distance, its disc is the present gap: the robot may hold or open
    the gap, not close it."""
    state = np.asarray(q, float)
    q = state[:2]
    d = np.asarray(other[:2], float) - q
    gap = float(np.hypot(d[0], d[1]))
    if gap > sensor_radius:
        return None
    unit = d / max(gap, 1e-9)
    centre = q + d + KEEP_RIGHT * np.array([-unit[1], unit[0]])
    own = 0.12 + cfg.safety_margin

    def disc(c, distance, now):
        return (float(c[0]), float(c[1]), max(min(distance, now - 1e-6) - own, 0.0))

    if any(is_slab(w) and slab_sweep(q, q + d, w) <= 0.0 for w in walls):
        guard = disc(q + d, GUARD, gap)
        return guard, guard, (0.0, 0.0)
    v = state[2:4] if len(state) >= 4 else np.zeros(2)
    speed = float(np.hypot(v[0], v[1]))
    heading = v / speed if speed > 0.05 else unit
    ahead = max(float(heading @ unit), 0.0)
    offset = PASS * ahead * np.array([heading[1], -heading[0]])
    return (
        disc(centre, SEPARATION, float(np.hypot(*(centre - q)))),
        disc(q + d, GUARD, gap),
        (float(offset[0]), float(offset[1])),
    )


AVOIDANCE_KEYS = ("moving_obstacles", "moving_guard", "target_offset")


def avoidance(sensed):
    """The navigation context keys (:data:`AVOIDANCE_KEYS`) for the other robot as
    :func:`other_robot` senses it. Both discs join the projection: the shifted one steers the robot
    to the right, and the true one keeps the force from closing the gap past :data:`GUARD`, which a
    command nudged by the shifted disc alone could still do at the guard's distance (seed 81006,
    ``vtask_off``: both robots braked 0.72 m apart for 160 s). The guard has the true disc alone."""
    projection, guard, offset = sensed
    return dict(moving_obstacles=[projection, guard], moving_guard=[guard], target_offset=offset)


# ── the runner ─────────────────────────────────────────────────────────────────────────────────


#: What an episode can hand the next one (``coverage_series``): CoPH's learned controller (policy
#: and damping), CoPH's learned route field (its cells), and the coverage layer's division of
#: labour (who covered each block first).
CARRY_KINDS = ("controller", "field", "prior", "sites")


def wet_cells(agent, cells, now):
    """Note the cells of ``agent``'s CoPH route field (``TerrainLearner.local_cells``) that read
    wet now (a value at or above :data:`WET`) in ``cells``, {cell: [x, y, highest value, first
    time]}. Called after each learner update, so it keeps what the field held at any time, also
    once the robot has seen the floor dry again (a cleaned spill)."""
    for key, (_, anchor) in agent.local_cells.items():
        value = float(anchor[2])
        if value < WET:
            continue
        held = cells.get(key)
        if held is None:
            cells[key] = [float(anchor[0]), float(anchor[1]), value, float(now)]
        elif value > held[2]:
            held[0], held[1], held[2] = float(anchor[0]), float(anchor[1]), value


def field_sites(cells):
    """The spills a robot's route field held wet this episode (:func:`wet_cells`): its wet cells
    grouped about their peaks (a cell within :data:`SPILL_APART` of a stronger one joins it: a
    spill's field reads wet a metre or so across, and spills come 2.5 m apart), one [x, y, peak
    value, first time] per group, strongest first."""
    peaks = []
    for x, y, v, t in sorted(cells.values(), key=lambda c: (-c[2], c[3], c[0], c[1])):
        for p in peaks:
            if math.dist((x, y), p[:2]) <= SPILL_APART:
                p[3] = min(p[3], t)
                break
        else:
            peaks.append([x, y, v, t])
    return peaks


def remember_sites(memory, peaks):
    """``memory`` ([x, y, episodes seen wet, first seen wet] per site) with this episode's
    :func:`field_sites` added: a peak within :data:`SITE_MERGE` of a remembered site is that site
    again (one more episode, its place and time this episode's), any other a new site."""
    out = [list(m) for m in memory]
    for x, y, _, t in peaks:
        near = [m for m in out if math.dist((x, y), m[:2]) <= SITE_MERGE]
        if near:
            m = min(near, key=lambda m: math.dist((x, y), m[:2]))
            m[0], m[1], m[2], m[3] = x, y, m[2] + 1, t
        else:
            out.append([x, y, 1.0, t])
    return out


def carry_out(spec, agents, first, end, planners=None, wetcells=None):
    """What this episode can hand the next, every kind (JSON): per robot its CoPH learner's policy
    and damping and its route-field cells (``TerrainLearner.local_cells``, each with its time made
    relative to this episode's end, so never positive), per robot the blocks it covered first,
    as lattice positions (column, row), and per robot the spill sites it remembers: the sites it
    came in with, and the spills its route field held wet this episode (:func:`field_sites`),
    with how many there were (``expected``; the count carried in when there were none)."""
    robots = []
    for a in agents:
        cells = [
            [int(k[0]), int(k[1]), float(t) - float(end), *map(float, anchor)]
            for k, (t, anchor) in a.local_cells.items()
        ]
        robots.append(
            dict(policy=[float(v) for v in a.policy], damping=float(a.damping), cells=cells)
        )
    for i, r in enumerate(robots):
        p = planners[i] if planners else None
        peaks = field_sites(wetcells[i]) if wetcells else []
        r["sites"] = remember_sites(p.site_memory if p else [], peaks)
        r["sites_found"] = [[float(v) for v in k] for k in peaks]
        r["expected"] = len(peaks) if peaks else (p.expected if p else None)
    nodes = np.asarray(spec["network_nodes"], float)
    shares = [[], []]
    for node, cells in enumerate(block_cells(spec)):
        f = first[:, cells]
        firsts = [int(np.sum(np.isfinite(f[i]) & (f[i] <= f[1 - i]))) for i in range(2)]
        if not any(firsts):
            continue
        earliest = [float(np.min(f[i])) for i in range(2)]
        owner = max(range(2), key=lambda i: (firsts[i], -earliest[i], -i))
        shares[owner].append([int(round(nodes[node][0])), int(round(nodes[node][1]))])
    return dict(floor=spec.get("floor", "open"), end=float(end), robots=robots, shares=shares)


def carry_in(carry, spec, agents, planners):
    """Start this episode from an earlier one's :func:`carry_out`, only the kinds in
    ``carry["kinds"]``; what was carried (JSON). The route field is a map of one floor, so it is
    carried only onto that floor; the division of labour is by lattice position, so it carries to
    any floor on the lattice, less the blocks that floor does not have. Spill sites are places on
    the lattice too, so they carry to any floor (each to its nearest node there)."""
    from .model import tensor

    kinds = tuple(carry.get("kinds", ()))
    unknown = set(kinds) - set(CARRY_KINDS)
    if unknown:
        raise ValueError(f"no carry kind {sorted(unknown)}: {', '.join(CARRY_KINDS)}")
    state = carry.get("state")
    out = dict(kinds=list(kinds), applied=[], source_floor=None)
    if state is None or not kinds:
        return out
    out["source_floor"] = state["floor"]
    if "controller" in kinds:
        for a, r in zip(agents, state["robots"]):
            a.policy = tensor(r["policy"])
            a.damping = float(r["damping"])
        out["applied"].append("controller")
        out["controller"] = [
            dict(policy=r["policy"], damping=r["damping"]) for r in state["robots"]
        ]
    if "field" in kinds:
        if state["floor"] != spec.get("floor", "open"):
            out["field_dropped"] = "another floor"
        else:
            for a, r in zip(agents, state["robots"]):
                a.local_cells = {
                    (int(c[0]), int(c[1])): (float(c[2]), tuple(c[3:])) for c in r["cells"]
                }
                a.local_model_anchors = [v[1] for v in a.local_cells.values()]
                a.refresh_terrain()
            out["applied"].append("field")
            out["field_cells"] = [len(r["cells"]) for r in state["robots"]]
    if "prior" in kinds:
        for i, p in enumerate(planners):
            p.set_prior(state["shares"][i], state["shares"][1 - i])
        out["applied"].append("prior")
        out["shares"] = [len(p.prior_own) for p in planners]
    if "sites" in kinds:  # places on the lattice: each maps to its nearest node on any floor
        watch = carry.get("watch", "after")
        if watch not in WATCH_MODES:
            raise ValueError(f"no watch mode {watch!r}: {', '.join(WATCH_MODES)}")
        for p, r in zip(planners, state["robots"]):
            p.set_sites(r.get("sites", []), r.get("expected"))
            p.watch = watch
            p.avoider_early = bool(carry.get("avoider_early", True))
        out["applied"].append("sites")
        out["watch"] = watch
        out["avoider_early"] = bool(carry.get("avoider_early", True))
        out["sites"] = [len(p.sites) for p in planners]
        out["expected"] = [p.expected for p in planners]
        if state["floor"] != spec.get("floor", "open"):
            out["sites_from"] = state["floor"]
    return out


def execute(
    spec,
    arm,
    comm=None,
    config=None,
    boundary_callback=None,
    delivery_callback=None,
    progress=None,
    carry=None,
):
    """One episode of ``arm``. Follows ``staggered_demo.execute`` (both robots start at 0 s);
    returns its record (the runner's lists, plus goals, spills, coverage and metrics).

    ``carry`` (``coverage_series``): ``dict(kinds=..., state=...)``, an earlier episode's
    :func:`carry_out` as ``state`` and the kinds of it to start from (:func:`carry_in`). With a
    ``carry``, the record also holds what was carried in (``carried``) and what this episode can
    hand the next (``carry``). Without one, the episode is as it always was."""
    from .cooperative import advertise
    from .diagnostics import snapshot
    from .model import potential, tensor
    from .records import Transition
    from .staggered_demo import sense

    if arm not in ARMS:
        raise ValueError(f"coverage has no arm {arm!r}: {', '.join(ARMS)}")
    approach, shares = ARMS[arm]
    cfg = config or configuration(spec["steps"])
    comm = comm or communication()
    spills = SpillField(spec["spills"])
    walls = tuple(tuple(o) for o in spec.get("obstacles", ()))  # each robot's sensor sees them
    x = [np.array(z, dtype=float) for z in spec["initials"]]
    worlds, agents, planners = [], [], []
    for i in range(2):
        w = FloorWorld(
            dict(
                spec,
                initial=spec["initials"][i],
                goal=spec["goals"][i],
                risk_weight=spec["risk_weights"][i],
            ),
            cfg,
            spills,
        )
        w.seed = spec["seed"] * 2 + i
        worlds.append(w)
        agents.append(learner(spec, i, cfg, x[i], comm, "frozen" if arm in FROZEN else "full"))
        planners.append(Planner(spec, i, approach, cfg.sensor_radius))
    carried = None if carry is None else carry_in(carry, spec, agents, planners)
    wetcells = [{}, {}]  # each robot's route-field cells it held wet (wet_cells)
    centres = grid(spec)
    floor = floor_mask(spec)  # the cells to cover: every one but a blocked block's
    brush = spec["coverage"]["brush"]
    first = np.full((2, len(centres)), np.inf)
    pending, done, hits = [None, None], [False, False], [False, False]
    contact = None  # (time, centres' distance) when the robots touched
    held = [0, 0]  # steps in a row each robot was held up by the other
    near = [0, 0]  # steps in a row each robot had the other in sight and shaping it
    stand = [0, 0]  # steps in a row each robot was held up by its net movement (held_up)
    track = [deque(maxlen=HELD[0] + 1) for _ in range(2)]  # each robot's last positions
    yielder = 1 - spec["cleaner"]
    records, samples, updates, observations = [[], []], [[], []], [[], []], [[], []]
    sent = [dict(payload=0, status=0, ack=0, coverage=0) for _ in range(2)]
    told = [0, 0]  # bytes each robot sent telling the other its goal when they met (give way)
    packets, events, coverage_events, queues = [], [], [], [[], []]

    def spent(i):
        return sum(sent[i].values())

    def skip(now, sender, receiver, message):
        events.append(
            dict(kind="budget_skip", time=now, sender=sender, receiver=receiver, message=message)
        )

    parts = [dict(time=0.0, risk=0.0, effort=0.0, failure=0.0) for _ in range(2)]
    wet_time = [0.0, 0.0]
    appeared = set()
    dt_us = round(cfg.dt * 1e6)
    began = time.perf_counter()
    tick, complete, now = 0, False, 0.0
    while True:
        stamp = tick * dt_us
        now = stamp / 1e6
        for w in worlds:
            w.time = now
        for s in spills.spills:
            if s["time"] <= now + 1e-9 and s["id"] not in appeared:
                appeared.add(s["id"])
                events.append(
                    dict(
                        kind="spill",
                        time=s["time"],  # when it appeared; robots can sense it from now
                        spill=s["id"],
                        x=s["x"],
                        y=s["y"],
                        sigma=s["sigma"],
                        amplitude=s["amplitude"],
                    )
                )
        for i in range(2):
            a, w = agents[i], worlds[i]
            if done[i]:
                continue
            if pending[i] is not None:
                p = pending[i]
                after, hit, cost, energy = w.step(x[i], np.array(p["u"]))
                risk = float(w.risk_truth(after[:2]))
                components = dict(
                    time=cfg.dt,
                    risk=cfg.dt * 4 * spec["risk_weights"][i] * risk,
                    effort=cfg.dt * 0.03 * float(np.dot(p["u"], p["u"])),
                )
                for k, v in components.items():
                    parts[i][k] += v
                if risk >= WET:
                    wet_time[i] += cfg.dt
                records[i].append(
                    dict(
                        p,
                        after=after.tolist(),
                        end_time=now,
                        cost=cost,
                        components=components,
                        energy=energy,
                    )
                )
                mask = swept(centres, x[i][:2], after[:2], brush) & np.isinf(first[i])
                first[i][mask] = now
                if i == spec["cleaner"]:
                    for k in spills.clean(after[:2], now, i):
                        events.append(dict(kind="cleaned", time=now, spill=k, agent=i))
                tr = Transition(
                    tick - 1, now, tuple(x[i]), tuple(p["u"]), tuple(after), p["version"]
                )
                planners[i].visit(x[i][:2], after[:2], now)
                x[i] = after
                obs = sense(w, x[i], tick, now)
                st = a.stages[-1]
                before_v = float(
                    potential(
                        tensor(x[i][:2]),
                        tensor(a.control_target(st)),
                        st.weights,
                        st.centers,
                        cfg.rbf_width,
                        a.policy,
                        a.control_obstacles(st),
                        cfg,
                    )
                )
                a.observe(obs, tr)
                planners[i].sense(obs, now)
                observations[i].append(asdict(obs))
                after_v = float(
                    potential(
                        tensor(x[i][:2]),
                        tensor(a.control_target(st)),
                        st.weights,
                        st.centers,
                        cfg.rbf_width,
                        a.policy,
                        a.control_obstacles(st),
                        cfg,
                    )
                )
                records[i][-1]["observation_shaping_jump"] = after_v - before_v
                hits[i] = bool(hit)
                done[i] = hits[i] or tick >= cfg.steps
                if not done[i]:
                    a.advance(x[i])
            else:
                obs = sense(w, x[i], tick, now)
                a.observe(obs)
                planners[i].sense(obs, now)
                observations[i].append(asdict(obs))
                mask = swept(centres, x[i][:2], x[i][:2], brush)
                first[i][mask] = np.minimum(first[i][mask], now)
                planners[i].visit(x[i][:2], x[i][:2], now)
                events.append(dict(kind="activation", time=now, agent=i))
            samples[i].append(
                dict(
                    time=now,
                    x=x[i].tolist(),
                    stage=a.stages[-1].id,
                    version=a.version,
                    done=bool(done[i]),
                )
            )
        gap = float(np.hypot(*(x[0][:2] - x[1][:2])))
        if contact is None and gap < CONTACT:
            contact = (now, gap)
            events.append(
                dict(
                    kind="contact", time=now, distance=gap, q=[x[0][:2].tolist(), x[1][:2].tolist()]
                )
            )
            done = [True, True]
        complete = bool(np.all(np.isfinite(first).any(axis=0)[floor]) and spills.done(now))
        if boundary_callback is not None:
            boundary_callback(
                dict(
                    time=now,
                    agents=agents,
                    states=x,
                    worlds=worlds,
                    trajectories=records,
                    samples=samples,
                    updates=updates,
                    planners=planners,
                    events=events,
                    coverage_events=coverage_events,
                )
            )
        if complete or all(done):
            break
        exports = []
        if tick % cfg.update_every == 0:
            for i in range(2):
                j = 1 - i
                if done[i] or done[j]:
                    continue
                if "field" in shares:
                    m = agents[i].export(x[i], str(j))
                    if m is not None:
                        exports.append((i, j, m))
                if "coverage" in shares:
                    exports.append((i, j, planners[i].message(now, x[i], str(j))))
        for i, j, m in exports:
            if isinstance(m, CoverageMessage):
                if spent(i) + m.bytes() > comm.byte_budget:
                    planners[i].unsend()
                    skip(now, i, j, "coverage")
                    continue
                sent[i]["coverage"] += m.bytes()
                queues[j].append((stamp + comm.delay_ticks * dt_us, m))
                continue
            points = [z[:2] for z in m.anchors]
            query = len(json.dumps(points).encode())
            status = advertise(agents[j], x[j], str(i), points)
            reply = status.bytes() if status else 32
            if (
                spent(i) + query + m.bytes() > comm.byte_budget
                or spent(j) + reply > comm.byte_budget
            ):
                skip(now, i, j, "field")
                continue
            sent[i]["status"] += query
            sent[j]["status"] += reply
            sent[i]["payload"] += m.bytes()
            packets.append(asdict(m))
            queues[j].append((stamp + comm.delay_ticks * dt_us, m))
            events.append(
                dict(
                    kind="sent", time=now, sender=i, receiver=j, packet=m.identity, bytes=m.bytes()
                )
            )
        sensed = [other_robot(x[i], x[1 - i], cfg.sensor_radius, cfg, walls) for i in range(2)]
        for i in range(2):
            planners[i].see(x[1 - i] if sensed[i] is not None else None)
        if (
            (max(held) >= HELD[0] or max(stand) * cfg.dt >= STANDOFF - 1e-9)
            and not done[yielder]
            and not any(p.giving_way for p in planners)
        ):
            # the two tell each other their goals; the avoider gives way, clear of the cleaner's
            # route, and with no way out (deeper in an aisle than the cleaner's goal) the cleaner
            # does, clear of the avoider's
            goals = [planners[i].goal for i in range(2)]
            for i in range(2):
                told[i] += len(json.dumps(dict(goal=goals[i], time=now)).encode())
            give_way_turn(planners, agents, x, now, yielder, done, goals)
            held, near, stand = [0, 0], [0, 0], [0, 0]
        for i in range(2):
            a = agents[i]
            if done[i]:
                continue
            delivered = []
            due = [m for release, m in queues[i] if release <= stamp]
            queues[i] = [(release, m) for release, m in queues[i] if release > stamp]
            for m in sorted(due, key=lambda m: (m.timestamp, m.identity)):
                if isinstance(m, CoverageMessage):
                    planners[i].ingest(m, now)
                    coverage_events.append(
                        dict(
                            time=now,
                            sender=int(m.sender),
                            receiver=i,
                            identity=m.identity,
                            bytes=m.bytes(),
                            sender_q=list(m.q),
                            claim=list(m.claim),
                        )
                    )
                    continue
                if delivery_callback is not None:
                    delivery_callback(a, x[i], m, worlds[i], tick)
                event = a.assimilate(m)
                if event["reason"] == "eligible":
                    planners[i].told(m, now)
                delivered.append(m.identity)
                events.append(
                    dict(
                        kind="delivered",
                        time=now,
                        sender=int(m.sender),
                        receiver=i,
                        packet=m.identity,
                        reason=event["reason"],
                        version_before=a.version,
                    )
                )
                ack = len(json.dumps(event, sort_keys=True).encode())
                if spent(i) + ack <= comm.byte_budget:
                    sent[i]["ack"] += ack
            if tick % cfg.update_every == 0 or delivered:
                pre = snapshot(a)
                d = a.update(x[i])
                post = snapshot(a)
                if carry is not None:
                    wet_cells(a, wetcells[i], now)
                updates[i].append(
                    dict(
                        time=now,
                        tick=tick,
                        packets=delivered,
                        pre=pre,
                        post=post,
                        diagnostic=d,
                        audit_ids=[],
                    )
                )
                for e in events:
                    if e["kind"] == "delivered" and e["time"] == now and e["receiver"] == i:
                        e.update(
                            version_after=a.version,
                            accepted=d["accepted"],
                            update_reason=d["reason"],
                        )
            planners[i].decide(a, x[i], now, cfg.dt)
            if sensed[i] is not None:
                a.navigation.update(avoidance(sensed[i]))
            try:
                u, raw = a.action(x[i])
            finally:
                for key in AVOIDANCE_KEYS:
                    a.navigation.pop(key, None)
            slow = float(np.hypot(x[i][2], x[i][3])) < HELD[1]
            shaped = a.last_control.get("reason", "nominal") != "nominal"
            held[i] = held[i] + 1 if sensed[i] is not None and slow and shaped else 0
            near[i] = near[i] + 1 if sensed[i] is not None and shaped else 0
            track[i].append(np.array(x[i][:2], float))
            yielding = any(p.giving_way for p in planners)
            stand[i] = stand[i] + 1 if held_up(near[i], track[i], cfg.dt) and not yielding else 0
            pending[i] = dict(
                time=now,
                tick=tick,
                x=x[i].tolist(),
                u=u.tolist(),
                nominal=raw.tolist(),
                version=a.version,
                stage=a.stages[-1].id,
                navigation=copy.deepcopy(a.last_control),
                goal=list(a.goal),
                mode=planners[i].mode,
            )
            if progress is not None and tick % 80 == 0:
                progress(dict(agent=i, tick=tick, time=now, q=x[i][:2].tolist()))
        tick += 1
    for i in range(2):
        samples[i][-1]["done"] = True
        parts[i]["failure"] = 0.0 if complete and not any(hits) and contact is None else 40.0
    outcomes = []
    for i in range(2):
        outcomes.append(
            dict(
                agent=i,
                role=spec["roles"][i],
                success=bool(complete and not any(hits) and contact is None),
                collision=hits[i],
                contact=contact is not None,
                timeout=not complete and not any(hits) and contact is None,
                start_time=0.0,
                finish_time=samples[i][-1]["time"],
                active_seconds=len(records[i]) * cfg.dt,
                goal_gap=0.0,
                cost=sum(parts[i].values()),
                components=parts[i],
                bytes=sent[i],
                idle_seconds=planners[i].idle,
                gave_way=[list(g) for g in planners[i].gave_way],
                give_way_bytes=told[i],
                claims_lapsed=[[t, claim] for t, claim in planners[i].lapsed],
                wet_seconds=wet_time[i],
                max_energy_residual=max(
                    (abs(t["energy"]["residual"]) for t in records[i]), default=0.0
                ),
                context_jumps=agents[i].context_jumps,
                replay_work=agents[i].counterfactual_steps,
                identification_work=agents[i].identification_steps,
            )
        )
    record = dict(
        spec=spec,
        config=asdict(cfg),
        communication=asdict(comm),
        arm=arm,
        approach=approach,
        shares=list(shares),
        learning="frozen" if arm in FROZEN else "full",
        agents=outcomes,
        trajectories=records,
        samples=samples,
        observations=observations,
        updates=updates,
        packets=packets,
        events=events,
        coverage_events=coverage_events,
        planner_events=[p.events for p in planners],
        checks=[p.checks for p in planners],
        pulls=[p.pulls for p in planners],
        first_cover=[[None if math.isinf(v) else v for v in f] for f in first],
        cleaned={str(k): list(v) for k, v in spills.cleaned.items()},
        geometry_events=[getattr(a, "geometry_events", []) for a in agents],
        learner_events=[getattr(a, "terrain_events", []) for a in agents],
        pending_packets=sum(map(len, queues)),
        complete=complete,
        wall_seconds=time.perf_counter() - began,
        semantics="both robots start at 0 s; exports each .96 s; delivery at the receiver's next "
        "control boundary; the episode ends when every floor cell is covered and every spill cleaned, "
        "at a wall hit or a contact (centres under 0.6 m), or at the horizon; each robot's safety "
        "layer avoids the other once sensed (1.25 m); no contact dynamics",
    )
    if carry is not None:
        record["carried"] = carried
        record["carry"] = carry_out(spec, agents, first, now, planners, wetcells)
    record["metrics"] = metrics(record)
    return record


# ── what an episode measured ───────────────────────────────────────────────────────────────────


#: Yi Wang's "limited time with coverage rate": the share of the floor covered by these times (s).
COVERAGE_TIMES = (60.0, 120.0, 180.0)
#: A robot is stuck while slower than this (m/s) with work to do (covering, cleaning, starting);
#: an episode counts as stalled when a robot was stuck this long (s) in one stretch.
STUCK = (0.05, 10.0)
WORKING = ("start", "cover", "clean", "check")
#: Each episode's outcome, one of these: done; robots touched; a wall (or the floor's edge) hit;
#: the horizon reached with work left.
OUTCOMES = ("done", "contact", "wall", "timeout")


def _cover_time(first):
    team = np.min(first, axis=0)
    return float(team.max()) if np.all(np.isfinite(team)) else math.nan


def _finite(value):
    """``value`` with every non-finite float as None (JSON null): episode files are written with
    ``allow_nan=False``."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def number(value):
    """A metric as a float: NaN where it is None (the episode ended before the event)."""
    return math.nan if value is None else float(value)


def metrics(record):
    """An episode's numbers: time to cover and to clean, overlap, idle time, spill response,
    success and bytes. None where the episode ended before the event."""
    return _finite(_metrics(record))


def separation(samples):
    """The robots' centres' distance at each boundary both have a sample for."""
    a = {round(s["time"], 6): s["x"][:2] for s in samples[0]}
    b = {round(s["time"], 6): s["x"][:2] for s in samples[1]}
    return np.array([math.dist(a[t], b[t]) for t in sorted(set(a) & set(b))], float)


#: Why a robot stalled, from its navigation at the stall's start: its router found no way on
#: (``unsafe_connector``: no clear straight line to its waypoint. Beside a wall's end the router's
#: snap of the waypoint to its 0.1 m grid can pull that line within its 0.17 m clearance, and a
#: robot that has stopped gets the same answer every step: the ladder's run of 2026-12-11.
#: ``maze_no_route``: no lane to its goal), or the other robot held it (its safety layer had the
#: other's disc in it), or something else (the controller's own reason).
STALL_REASONS = ("unsafe_connector", "maze_no_route", "held by the other robot", "other")


def _stall_reason(step):
    nav = step.get("navigation", {})
    if nav.get("no_route"):
        reason = nav.get("route_reason")
        return reason if reason in STALL_REASONS else "other"
    return "held by the other robot" if nav.get("moving_obstacles") else "other"


def _stuck(trajectory, dt):
    """The longest stretch (s) a robot was slower than :data:`STUCK` with work to do, and why
    (:data:`STALL_REASONS`, at the stretch's start; None if it never was)."""
    longest = run = 0.0
    why = start = None
    for step in trajectory:
        v = step["x"][2:4]
        if step.get("mode") in WORKING and math.hypot(v[0], v[1]) < STUCK[0]:
            if run == 0.0:
                start = step
            run += dt
            if run > longest:
                longest, why = run, start
        else:
            run = 0.0
    return longest, (_stall_reason(why) if why is not None else None)


def wall_gap(spec, samples):
    """The closest any robot's centre came to a wall's drawn surface (m; None on a floor with no
    walls). Under the drawn robot's radius (0.3 m), the drawn robot overlapped the drawn wall."""
    walls = np.asarray(spec.get("walls") or [], float)
    if not len(walls):
        return None
    from .floor import WALL

    q = np.array([s["x"][:2] for agent in samples for s in agent], float)
    a, d = walls[:, :2], walls[:, 2:] - walls[:, :2]
    t = np.clip(np.einsum("nwk,wk->nw", q[:, None, :] - a, d) / np.sum(d * d, axis=1), 0.0, 1.0)
    gaps = np.linalg.norm(q[:, None, :] - (a + t[..., None] * d), axis=2) - WALL
    return float(gaps.min())


def _distance_by(samples, t):
    """How far a robot had driven (m) by time ``t``."""
    q = np.array([s["x"][:2] for s in samples if s["time"] <= t + 1e-9], float)
    return float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if len(q) > 1 else 0.0


def _metrics(record):
    spec = record["spec"]
    first = np.array([[math.inf if v is None else v for v in f] for f in record["first_cover"]])
    floor = floor_mask(spec)
    blocks = block_cells(spec)
    team_all = np.min(first, axis=0)
    first = first[:, floor]  # the floor's cells only: a blocked block has none to cover
    each = np.isfinite(first)
    union = each.any(axis=0)
    both = each.all(axis=0)
    n = first.shape[1]
    end = max(s[-1]["time"] for s in record["samples"])
    cleaned = {int(k): v[0] for k, v in record["cleaned"].items()}
    response, detect = [], []
    cleaner_events = record["planner_events"][spec["cleaner"]]
    for s in spec["spills"]:
        response.append(cleaned.get(s["id"], math.nan) - s["time"])
        known = [
            e["time"]
            for e in cleaner_events
            if e["kind"] == "wet"
            and e["time"] >= s["time"] - 1e-9
            and math.dist(spec["network_nodes"][e["node"]], (s["x"], s["y"])) <= 1.0
        ]
        detect.append(min(known) - s["time"] if known else math.nan)
    appeared = [s for s in spec["spills"] if s["time"] <= end + 1e-9]
    clean_time = (
        max(cleaned[s["id"]] for s in spec["spills"])
        if all(s["id"] in cleaned for s in spec["spills"])
        else math.nan
    )
    paths = []
    for samples in record["samples"]:
        q = np.array([s["x"][:2] for s in samples], float)
        paths.append(
            float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if len(q) > 1 else 0.0
        )
    cover = _cover_time(first)
    by = [int(e.sum()) for e in each]
    gaps = separation(record["samples"])
    avoiding = [
        sum(
            record["config"]["dt"]
            for t in trajectory
            if t["navigation"].get("moving_obstacles") and t["navigation"]["reason"] != "nominal"
        )
        for trajectory in record["trajectories"]
    ]
    budget = record["communication"]["byte_budget"]
    skips = [e for e in record["events"] if e["kind"] == "budget_skip"]

    def stopped(i, kinds):
        """When robot ``i`` first could not send a message of ``kinds`` (None: it always could)."""
        return min(
            (e["time"] for e in skips if e["sender"] == i and e["message"] in kinds), default=None
        )

    success = bool(
        record["complete"]
        and not any(a["collision"] or a.get("contact", False) for a in record["agents"])
    )
    team = np.min(first, axis=0)
    dt = record["config"]["dt"]
    stuck, stall_reasons = zip(*(_stuck(tr, dt) for tr in record["trajectories"]))
    rejected, judged = [], []
    for ups in record["updates"]:
        reasons = [u["diagnostic"]["reason"] for u in ups if u["diagnostic"]["reason"] != "frozen"]
        judged.append(len(reasons))
        rejected.append(sum(r != "accepted" for r in reasons))
    if success:
        outcome = "done"
    elif any(a.get("contact", False) for a in record["agents"]):
        outcome = "contact"
    elif any(a["collision"] for a in record["agents"]):
        outcome = "wall"
    else:
        outcome = "timeout"
    out = dict(
        arm=record["arm"],
        seed=spec["seed"],
        floor=spec.get("floor", "open"),
        learning=record.get("learning", "full"),
        success=success,
        outcome=outcome,
        end=end,
        time_to_cover=cover,
        cover_distance=(
            max(_distance_by(s, cover) for s in record["samples"])
            if math.isfinite(cover)
            else math.nan
        ),
        coverage_at={f"{t:g}": float(np.mean(team <= t + 1e-9)) for t in COVERAGE_TIMES},
        blocks_left=int(np.sum(~np.all(np.isfinite(team_all)[blocks], axis=1))),
        spills_left=len(appeared) - len(cleaned),
        spills_unseen=int(
            sum(
                not np.isfinite(d)
                for s, d in zip(spec["spills"], detect)
                if s["time"] <= end + 1e-9
            )
        ),
        stuck=list(stuck),
        stalled=bool(max(stuck) >= STUCK[1]),
        stall_reasons=[w if s >= STUCK[1] else None for s, w in zip(stuck, stall_reasons)],
        wall_gap=wall_gap(spec, record["samples"]),
        updates_judged=judged,
        updates_rejected=rejected,
        time_to_clean=clean_time,
        covered=float(union.mean()),
        overlap=float(both.sum() / n),
        redundancy=float(sum(by) / max(union.sum(), 1) - 1.0),
        efficiency=float(union.sum() / max(sum(by), 1)),
        cells_each=by,
        path=paths,
        idle=[a["idle_seconds"] for a in record["agents"]],
        spills=len(spec["spills"]),
        spills_appeared=len(appeared),
        spills_cleaned=len(cleaned),
        response=response,
        response_mean=float(np.nanmean(response)) if np.isfinite(response).any() else math.nan,
        detection=detect,
        checks=list(record.get("checks") or [0, 0]),
        pulls=list(record.get("pulls") or [0, 0]),
        avoider_wet_seconds=record["agents"][1 - spec["cleaner"]]["wet_seconds"],
        avoider_risk_cost=record["agents"][1 - spec["cleaner"]]["components"]["risk"],
        bytes=[dict(a["bytes"]) for a in record["agents"]],
        bytes_coverage=sum(a["bytes"]["coverage"] for a in record["agents"]),
        bytes_field=sum(
            a["bytes"]["payload"] + a["bytes"]["status"] + a["bytes"]["ack"]
            for a in record["agents"]
        ),
        byte_budget=None if budget >= UNBUDGETED else budget,
        budget_skips=[
            {k: sum(e["sender"] == i and e["message"] == k for e in skips) for k in SKIPPED}
            for i in range(2)
        ],
        field_stopped=[stopped(i, ("field",)) for i in range(2)],
        coverage_stopped=[stopped(i, ("coverage",)) for i in range(2)],
        claim_lapsed=[
            min((t for t, _ in a.get("claims_lapsed", ())), default=None) for a in record["agents"]
        ],
        collisions=sum(bool(a["collision"]) for a in record["agents"]),
        contacts=int(any(a.get("contact", False) for a in record["agents"])),
        closest=float(gaps.min()) if len(gaps) else math.nan,
        within_sensing=float(
            record["config"]["dt"] * np.sum(gaps <= record["config"]["sensor_radius"])
        ),
        avoiding=avoiding,
        gave_way=sum(len(a.get("gave_way", ())) for a in record["agents"]),
        bytes_give_way=sum(a.get("give_way_bytes", 0) for a in record["agents"]),
        max_energy_residual=max(a["max_energy_residual"] for a in record["agents"]),
    )
    return out


# ── the command ────────────────────────────────────────────────────────────────────────────────


def run(job):
    """One episode (``(seed, arm, root, steps, byte_budget[, floor])``, the budget None for none,
    the floor "open" if not given), written to ``root/episodes``; its metrics."""
    import torch

    seed, arm, root, steps, byte_budget, *rest = job
    floor = rest[0] if rest else "open"
    torch.set_num_threads(1)
    r = execute(specification(seed, steps, floor), arm, communication(byte_budget))
    path = Path(root) / "episodes" / f"{seed}_{arm}.json.gz"
    part = path.with_name(path.name + ".part")  # whole files only: a resumed run trusts these
    _dump_gz(part, r)
    part.replace(path)
    return r["metrics"]


def _dump_gz(path, data):
    """``evaluation.dump`` to a gzip file whatever ``path``'s suffix (a ``.part`` file)."""
    import gzip

    with gzip.open(path, "wt") as f:
        json.dump(data, f, allow_nan=False)


def manifest(seeds, steps, arms, floor="open", byte_budget=None):
    """A run's ``manifest.json``: its episodes' specs, its arms and what they are, the
    configuration, the channel and the sources' hashes."""
    from .cli import source_hashes

    return dict(
        specs=[specification(s, steps, floor) for s in seeds],
        arms=list(arms),
        arm_definitions={
            k: dict(approach=v[0], shares=list(v[1]), learning="frozen" if k in FROZEN else "full")
            for k, v in ARMS.items()
        },
        config=asdict(configuration(steps)),
        communication=asdict(communication(byte_budget)),
        source_hashes=source_hashes(),
        animation_seed=seeds[0],
    )


def worker_pool(workers):
    """A pool of ``workers`` processes that each run whole episodes, spawned on every OS, as the
    vendored demos' main() do (VENDORED.md, change 9). Each gets one OpenBLAS thread, unless the
    environment says otherwise: on 22 hardware threads, importing numpy commits 2.6 GB a process
    for the buffers of threads that episodes this small never use. The episodes are the same."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # read by numpy in the spawned workers
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))


def main(argv=None):
    from concurrent.futures import as_completed

    from .cli import archive_sources
    from .evaluation import dump

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument(
        "--arms", nargs="+", default=[a for a in ARMS if a not in FROZEN], choices=list(ARMS)
    )
    ap.add_argument(
        "--floor", default="open", choices=list(FLOORS), help="the floor (default open)"
    )
    ap.add_argument(
        "--byte-budget",
        type=int,
        default=None,
        help="bytes each robot may send in an episode (default: no budget); BUDGETS are measured",
    )
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.render_only:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "episodes").mkdir(exist_ok=True)
        dump(
            args.out / "manifest.json",
            manifest(args.seeds, args.steps, args.arms, args.floor, args.byte_budget),
        )
        archive_sources(args.out)
        jobs = [
            (s, a, str(args.out), args.steps, args.byte_budget, args.floor)
            for s in args.seeds
            for a in args.arms
            if not (args.out / "episodes" / f"{s}_{a}.json.gz").exists()
        ]
        done = []
        with worker_pool(args.workers) as pool:
            for f in as_completed([pool.submit(run, j) for j in jobs]):
                done.append(f.result())
                print(
                    json.dumps(
                        {
                            k: done[-1][k]
                            for k in (
                                "seed",
                                "arm",
                                "success",
                                "end",
                                "time_to_cover",
                                "time_to_clean",
                            )
                        }
                    ),
                    flush=True,
                )
    return summarize(args.out)


# ── the summary ────────────────────────────────────────────────────────────────────────────────

#: summarize()'s per-arm columns: (key, label, how a value is read from an episode's metrics).
COLUMNS = (
    ("success", "success", lambda m: float(m["success"])),
    ("time_to_cover", "time to cover (s)", lambda m: number(m["time_to_cover"])),
    (
        "cover_distance",
        "distance to cover (m, the longer robot)",
        lambda m: number(m.get("cover_distance")),
    ),
    ("covered_60", "covered by 60 s", lambda m: number(m.get("coverage_at", {}).get("60"))),
    ("covered_120", "covered by 120 s", lambda m: number(m.get("coverage_at", {}).get("120"))),
    ("time_to_clean", "time to clean (s)", lambda m: number(m["time_to_clean"])),
    ("end", "task time (s)", lambda m: m["end"] if m["success"] else math.nan),
    ("overlap", "overlap (floor share)", lambda m: m["overlap"]),
    ("efficiency", "coordination efficiency", lambda m: m["efficiency"]),
    ("idle_cleaner", "idle, cleaner (s)", lambda m: m["idle"][0]),
    ("idle_avoider", "idle, avoider (s)", lambda m: m["idle"][1]),
    ("response", "spill response (s)", lambda m: number(m["response_mean"])),
    ("detection", "spill detection (s)", lambda m: _nanmean(m["detection"])),
    ("wet", "avoider on wet floor (s)", lambda m: m["avoider_wet_seconds"]),
    ("contacts", "robots touched (share)", lambda m: float(m.get("contacts", 0))),
    ("closest", "closest approach (m)", lambda m: number(m.get("closest"))),
    ("avoiding", "avoiding the other robot (s, both)", lambda m: float(sum(m.get("avoiding", ())))),
    ("gave_way", "times a robot gave way", lambda m: float(m.get("gave_way", 0))),
    ("bytes_coverage", "coverage bytes", lambda m: float(m["bytes_coverage"])),
    ("bytes_field", "field bytes", lambda m: float(m["bytes_field"])),
    ("bytes_give_way", "give-way bytes", lambda m: float(m.get("bytes_give_way", 0))),
)

PRECISE = (
    "overlap",
    "efficiency",
    "success",
    "contacts",
    "closest",
    "covered_60",
    "covered_120",
)  # 3 places


def _nanmean(values):
    v = np.array([number(x) for x in values], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else math.nan


def _t95(n):
    # Two-sided 95 % Student t quantiles for small samples; 1.96 beyond the table.
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        19: 2.093,
        24: 2.064,
        29: 2.045,
    }
    return table.get(n, 1.96 if n > 29 else table[max(k for k in table if k <= n)])


def stats(values):
    """Mean, a 95 % t interval's half width, the count of the finite values, and their range."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return dict(mean=math.nan, ci=math.nan, n=0, min=math.nan, max=math.nan)
    ci = _t95(len(v) - 1) * float(v.std(ddof=1)) / math.sqrt(len(v)) if len(v) > 1 else math.nan
    return dict(mean=float(v.mean()), ci=ci, n=int(len(v)), min=float(v.min()), max=float(v.max()))


def summarize(root):
    """``results.json`` and ``REPORT.md`` from the episodes under ``root``: per arm, each column's
    mean with a 95 % interval over seeds; per comparison, the paired difference over the seeds
    both arms have."""
    from .evaluation import dump, load

    root = Path(root)
    rows = {}
    for path in sorted((root / "episodes").glob("*.json.gz")):
        m = load(path)["metrics"] if path.stat().st_size else None
        if m is None:
            continue
        rows.setdefault(m["arm"], {})[int(m["seed"])] = m
    arms = [a for a in ARMS if a in rows]
    table = {
        a: {k: stats([read(m) for m in rows[a].values()]) for k, _, read in COLUMNS} for a in arms
    }
    pairs = [
        ("off", "coverage"),
        ("coverage", "coverage_field"),
        ("off", "coverage_field"),
        ("vtask_off", "vtask_coverage"),
        ("vtask_coverage", "vtask_coverage_field"),
        ("vtask_off", "vtask_coverage_field"),
        ("off", "vtask_off"),
        ("coverage", "vtask_coverage"),
        ("coverage_field", "vtask_coverage_field"),
        ("coverage_frozen", "coverage"),
    ]
    paired = {}
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        seeds = sorted(set(rows[a]) & set(rows[b]))
        paired[f"{b} - {a}"] = {
            k: stats([read(rows[b][s]) - read(rows[a][s]) for s in seeds]) for k, _, read in COLUMNS
        }
    out = dict(arms=arms, seeds={a: sorted(rows[a]) for a in arms}, table=table, paired=paired)
    dump(root / "results.json", _finite(out))
    (root / "REPORT.md").write_text(report(out), encoding="utf-8")
    return out


def _fmt(s, digits=1):
    if not s["n"]:
        return "-"
    ci = "" if not np.isfinite(s["ci"]) else f" ± {s['ci']:.{digits}f}"
    return f"{s['mean']:.{digits}f}{ci} ({s['n']})"


def report(out):
    lines = [
        "# Demo 2c: coverage with spills",
        "",
        "Mean ± 95 % t interval over seeds (count of seeds with a value).",
        "",
    ]
    lines.append("| arm | " + " | ".join(label for _, label, _ in COLUMNS) + " |")
    lines.append("|---" * (len(COLUMNS) + 1) + "|")
    for a in out["arms"]:
        cells = [_fmt(out["table"][a][k], 3 if k in PRECISE else 1) for k, _, _ in COLUMNS]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += ["", "Paired differences (second arm minus first, same seeds):", ""]
    lines.append("| comparison | " + " | ".join(label for _, label, _ in COLUMNS) + " |")
    lines.append("|---" * (len(COLUMNS) + 1) + "|")
    for name, row in out["paired"].items():
        cells = [_fmt(row[k], 3 if k in PRECISE else 1) for k, _, _ in COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
