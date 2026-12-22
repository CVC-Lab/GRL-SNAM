"""Demo 2c's topology ladder: the floors (grl_snam.coph.floor), the full-knowledge references
(grl_snam.coph.coverage_reference), learning off (coverage_demo's ``coverage_frozen``), the
measures the ladder reports, and the ladder's own run and report (grl_snam.coph.coverage_ladder).

The floor and reference tests need numpy only; the episodes need torch, not pycvc_gl.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from grl_snam.coph import coverage_reference as R
from grl_snam.coph import floor as F
from grl_snam.coph.maze_geometry import obstacle_clear

SEED = 81000


def _spec(name):
    lay = F.layout(name)
    return dict(
        network_nodes=lay["nodes"],
        network_edges=lay["edges"],
        initials=[[0.0, 0.0, 0.0, 0.0], [7.0, 5.0, 0.0, 0.0]],
    )


def _neighbours(lay):
    out = [set() for _ in lay["nodes"]]
    for i, j in lay["edges"]:
        out[i].add(j)
        out[j].add(i)
    return out


# ── the floors ─────────────────────────────────────────────────────────────────────────────────


def test_the_open_floor_is_the_demos_own():
    lay = F.layout("open")
    assert tuple(lay["nodes"]) == F.NODES and tuple(lay["edges"]) == F.EDGES
    assert lay["walls"] == [] and lay["obstacles"] == []


@pytest.mark.parametrize("name", F.LADDER)
def test_every_floor_is_one_piece_with_both_starts_on_it(name):
    lay = F.layout(name)
    index = {n: k for k, n in enumerate(lay["nodes"])}
    assert (0.0, 0.0) in index and (7.0, 5.0) in index
    neighbours, seen, todo = _neighbours(lay), {0}, [0]
    while todo:
        for w in neighbours[todo.pop()]:
            if w not in seen:
                seen.add(w)
                todo.append(w)
    assert len(seen) == len(lay["nodes"])
    spec = dict(_spec(name), coverage=dict(x0=-0.5, y0=-0.5, cell=0.5, cols=16, rows=12))
    assert F.floor_mask(spec).sum() == 4 * len(lay["nodes"])  # a blocked block has no floor


def test_walls_cut_the_lanes_they_cross_and_no_others():
    rooms = F.layout("rooms")
    at = {n: k for k, n in enumerate(rooms["nodes"])}
    edges = {frozenset(e) for e in rooms["edges"]}
    across = [r for r in range(F.ROWS) if frozenset((at[(3.0, r)], at[(4.0, r)])) in edges]
    assert across == [4]  # the west room's one doorway
    up = [c for c in range(4, F.COLS) if frozenset((at[(c, 2.0)], at[(c, 3.0)])) in edges]
    assert up == [6]  # the east rooms' doorway
    aisles = F.layout("aisles")
    for i, j in aisles["edges"]:
        (x0, y0), (_, y1) = aisles["nodes"][i], aisles["nodes"][j]
        assert y0 == y1 or x0 < 2  # north lanes only in the hall
    assert len(aisles["edges"]) == len(F.EDGES) - 5 * 6


@pytest.mark.parametrize("name", F.LADDER)
def test_walls_leave_every_lane_and_node_clear(name):
    """The router's check (0.17 m from a wall's surface) keeps every lane, and a robot's drawn body
    on any node is clear of every drawn wall."""
    lay = F.layout(name)
    walls = [tuple(o) for o in lay["obstacles"]]
    for i, j in lay["edges"]:
        assert obstacle_clear(lay["nodes"][i], lay["nodes"][j], walls)
    for n in lay["nodes"]:
        for x0, y0, x1, y1 in lay["walls"]:
            t = np.clip(
                np.dot(np.subtract(n, (x0, y0)), (x1 - x0, y1 - y0))
                / ((x1 - x0) ** 2 + (y1 - y0) ** 2),
                0,
                1,
            )
            gap = math.dist(n, (x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
            assert gap - F.WALL >= F.ROBOT + 0.15
    assert F.WALL_REACH == F.WALL  # a wall collides at its drawn size


def test_the_floors_shapes():
    got = {name: F.topology(name) for name in F.LADDER}
    assert [got[n]["floor_blocks"] for n in F.LADDER] == [48, 44, 44, 48, 48]
    assert [got[n]["holes"] for n in F.LADDER] == [0, 1, 2, 0, 0]
    assert [got[n]["doorways"] for n in F.LADDER] == [0, 0, 0, 2, 0]
    assert [got[n]["dead_ends"] for n in F.LADDER] == [0, 0, 0, 0, 6]


# ── the references ─────────────────────────────────────────────────────────────────────────────


def test_the_shortest_routes_on_the_open_floor_meet_the_bound():
    spec = _spec("open")
    best = R.tsp(spec)
    assert R.lower_bound(spec) == 23.0  # 46 blocks besides the starts, a lane each, in two
    assert best["makespan"] == 23.0 and best["optimal"] and best["lengths"] == [23.0, 23.0]
    assert sorted(best["routes"][0] + best["routes"][1]) == sorted(set(range(48)) - {0, 47})


@pytest.mark.parametrize("name", F.LADDER)
def test_references_cover_every_block_no_faster_than_the_bound(name):
    spec = _spec(name)
    quick = name == "aisles"  # its bound is not met, so a full search runs every restart
    g = R.greedy(spec)
    s = R.tsp(spec, restarts=2, kicks=2) if quick else R.tsp(spec)
    bound = R.lower_bound(spec)
    for ref in (g, s):
        curve = ref["curve"]
        assert curve[-1] == 1.0 and all(a <= b for a, b in zip(curve, curve[1:]))
        assert ref["makespan"] >= bound and ref["seconds"] == ref["makespan"] / R.SPEED
    assert g["makespan"] >= s["makespan"]
    assert R.coverage_at(s, 0.0) == pytest.approx(2 / len(spec["network_nodes"]))
    assert R.coverage_at(s, 1e6) == 1.0


def test_the_aisles_bound_counts_the_dead_ends():
    # Six aisles 6 deep: the avoider starts at the end of one (6 m out), two routes can end in two
    # others (6 m each), the other three cost 12 m each, and 10 hall lanes: 64 m, 32 m a robot.
    assert R.lower_bound(_spec("aisles")) == 32.0


# ── the planner on a floor with walls ──────────────────────────────────────────────────────────


def test_a_run_never_crosses_a_wall():
    from grl_snam.coph import coverage_demo as C

    spec = C.specification(SEED, floor="aisles")
    p = C.Planner(spec, 0, "layer")
    lay = F.layout("aisles")
    here = lay["nodes"].index((3.0, 2.0))
    hops = np.full(len(lay["nodes"]), np.inf)
    hops[here], todo = 0.0, [here]
    neighbours = _neighbours(lay)
    while todo:  # lane distances, standing in for the router's priced graph
        v = todo.pop(0)
        for w in neighbours[v]:
            if math.isinf(hops[w]):
                hops[w] = hops[v] + 1
                todo.append(w)
    p.costs = lambda learner, q: hops
    stub = SimpleNamespace(goal=None)
    p.decide(stub, np.array([3.0, 2.0, 0.0, 0.0]), 0.0, 0.12)
    assert p.mode == "cover" and len(p.run) == 8  # along aisle 2 and the hall's row 2
    assert {lay["nodes"][n][1] for n in p.run} == {2.0}
    for a, b in zip(p.run, p.run[1:]):
        assert b in neighbours[a]


# ── the router beside a wall's end (VENDORED.md's local change 11) ─────────────────────────────

#: Where robots stopped for good in the ladder's run of 2026-12-11 (seed, floor, robot's position,
#: its goal): two aisle mouths and a doorway between the rooms.
STALLS = (
    (81001, "aisles", (1.297, 0.347), (4.0, 0.0)),
    (81004, "aisles", (1.259, 0.629), (3.0, 1.0)),
    (81005, "rooms", (5.711, 2.351), (4.0, 2.0)),
)


@pytest.mark.parametrize("seed,floor,q,goal", STALLS)
def test_the_router_finds_a_way_on_beside_a_walls_end(seed, floor, q, goal):
    """As vendored, the router snaps its clear waypoint to the 0.1 m grid, the line to the snapped
    one falls within its clearance of the wall's end, and it says there is no way on. Demo 2c's
    learners take the nearest clear corner of the waypoint's grid cell instead."""
    pytest.importorskip("torch")
    import copy

    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.maze_learning import maze_route
    from grl_snam.coph.model import tensor
    from grl_snam.coph.stage_prediction import FrozenStages

    spec = C.specification(seed, floor=floor)
    x = np.array([*q, 0.0, 0.0])
    a = C.learner(spec, 0, C.configuration(spec["steps"]), x, C.communication())
    a.goal = goal
    atlas = FrozenStages.freeze(a)
    walls = [tuple(o) for o in spec["obstacles"]]
    ways = {}
    for fallback in (False, True):
        ctx = copy.deepcopy(a.navigation)
        ctx["reported_geometry"] = walls
        if not fallback:
            del ctx[C.SNAP_FALLBACK]
        ways[fallback] = maze_route(atlas, tensor(x), ctx, 0)[1]
    assert ways[False]["no_route"] and ways[False]["route_reason"] == "unsafe_connector"
    way = ways[True]
    assert not way["no_route"] and way["route_reason"] == "maze_graph"
    w = np.asarray(way["waypoint"])
    assert obstacle_clear(np.asarray(q), w, walls)  # the router's own 0.17 m clearance
    assert np.allclose(w / 0.1, np.round(w / 0.1), atol=1e-6)  # still on the 0.1 m grid
    assert np.linalg.norm(w - np.asarray(q)) > 0.3  # a way on, not a step in place


def test_a_robot_pushed_past_the_corridors_edge_routes_back_in():
    """Seed 81004 (coverage_frozen) on the islands floor: the other robot pushed the cleaner
    0.17 m past the floor's top edge, 0.67 m from the nearest lane. As vendored, the router links
    a robot only to nodes within its corridor (0.68 m of the lanes, all the way), so it found no
    route and the cleaner braked for its last 225 s. Demo 2c's learners link it back (local
    change 13): the waypoint heads back in, never further out, and clear of every wall."""
    pytest.importorskip("torch")
    import copy

    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.maze_geometry import distance_to_network
    from grl_snam.coph.maze_learning import maze_route
    from grl_snam.coph.model import tensor
    from grl_snam.coph.stage_prediction import FrozenStages

    spec = C.specification(81004, floor="islands")
    q = (3.5867548272516117, 5.666139615432801)
    x = np.array([*q, 0.0, 0.0])
    a = C.learner(spec, 0, C.configuration(spec["steps"]), x, C.communication())
    a.goal = (2.0, 4.0)
    atlas = FrozenStages.freeze(a)
    walls = [tuple(o) for o in spec["obstacles"]]
    nodes, edges = spec["network_nodes"], spec["network_edges"]
    out = float(distance_to_network(np.array([q]), nodes, edges)[0])
    assert 0.66 < out < 0.67  # past the corridor (0.68 m less the sampling's padding)
    ways = {}
    for rejoin in (False, True):
        ctx = copy.deepcopy(a.navigation)
        ctx["reported_geometry"] = walls
        if not rejoin:
            del ctx[C.REJOIN]
        ways[rejoin] = maze_route(atlas, tensor(x), ctx, 0)[1]
    assert ways[False]["no_route"] and ways[False]["route_reason"] == "maze_no_route"
    way = ways[True]
    assert not way["no_route"] and way["route_reason"] == "maze_graph"
    w = np.asarray(way["waypoint"])
    assert np.linalg.norm(w - np.asarray(q)) > 0.3  # a way on, not a step in place
    assert float(distance_to_network(w[None], nodes, edges)[0]) < out - 0.3  # back in
    line = np.asarray(q) + np.linspace(0.0, 1.0, 41)[:, None] * (w - np.asarray(q))
    assert np.max(distance_to_network(line, nodes, edges)) <= out + 1e-9  # never further out
    assert obstacle_clear(np.asarray(q), w, walls)


def test_a_robot_inside_the_corridor_routes_as_vendored():
    """Change 13's second pass runs only for a robot past the corridor's edge: inside it, the
    router's answer is the same with the key set or unset."""
    pytest.importorskip("torch")
    import copy

    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.maze_learning import maze_route
    from grl_snam.coph.model import tensor
    from grl_snam.coph.stage_prediction import FrozenStages

    spec = C.specification(81004, floor="islands")
    for q in ((3.59, 5.4), (0.2, 0.1), (1.0, 2.6)):
        x = np.array([*q, 0.0, 0.0])
        a = C.learner(spec, 0, C.configuration(spec["steps"]), x, C.communication())
        a.goal = (6.0, 1.0)
        atlas = FrozenStages.freeze(a)
        ways = []
        for rejoin in (False, True):
            ctx = copy.deepcopy(a.navigation)
            ctx["reported_geometry"] = [tuple(o) for o in spec["obstacles"]]
            if not rejoin:
                del ctx[C.REJOIN]
            meta = maze_route(atlas, tensor(x), ctx, 0)[1]
            ways.append((meta["route_reason"], meta["waypoint"], ctx.get("route_nodes")))
        assert ways[0] == ways[1]
        assert ways[0][0] == "maze_graph"


def test_only_demo_2cs_learners_turn_on_the_snap_fallback():
    """The crossing and hazard demos (and the C++ port's parity cases) route and guard as vendored:
    not the snap fallback (local change 11), the braking-path wall check (12) or the corridor
    rejoin (13)."""
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.sharing import LedgerFieldLearner

    spec = C.specification(SEED, floor="rooms")
    cfg, x = C.configuration(spec["steps"]), np.array([0.0, 0.0, 0.0, 0.0])
    floor = C.learner(spec, 0, cfg, x, C.communication())
    for key in (C.SNAP_FALLBACK, C.BRAKE_PATH, C.REJOIN):
        assert floor.navigation[key] is True
        assert floor.stages[0].entry_navigation[key] is True  # so replays route and guard alike
    hazard = LedgerFieldLearner(
        cfg,
        x,
        (7.0, 5.0),
        agent_id="0",
        communication=C.communication(),
        network=(
            tuple(map(tuple, spec["network_nodes"])),
            tuple(map(tuple, spec["network_edges"])),
        ),
    )
    for key in (C.SNAP_FALLBACK, C.BRAKE_PATH, C.REJOIN):
        assert key not in hazard.navigation
        assert key not in hazard.stages[0].entry_navigation


def test_a_robot_at_a_walls_clearance_may_slide_along_it():
    """Seed 81005 (coverage) on the rooms floor: the cleaner, 0.1703 m from the end of the
    doorway's wall, braked at every step for 164 s. As vendored, the step guard wants the robot a
    stopping distance beyond the 0.17 m clearance all round, so a robot at the clearance cannot
    move along the wall either. Checked along its straight braking path (local change 12, as
    change 10 checks the other robot's disc), it goes on, and its step keeps the clearance."""
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.shapes import slab_sweep
    from grl_snam.coph.staggered_demo import sense

    spec = C.specification(81005, floor="rooms")
    cfg = C.configuration(spec["steps"])
    x = np.array([3.5248851276761517, 4.281110059529793, 0.0, 0.0])
    goal = (2.0, 5.0)  # the spill it was heading for, through the doorway
    world = C.FloorWorld(
        dict(spec, initial=list(x), goal=list(goal), risk_weight=spec["risk_weights"][0]),
        cfg,
        C.SpillField([]),
    )
    walls = [tuple(o) for o in spec["obstacles"]]
    steps = {}
    for on in (False, True):
        a = C.learner(spec, 0, cfg, x, C.communication())
        if not on:
            del a.navigation[C.BRAKE_PATH]
        a.goal = goal
        a.observe(sense(world, x, 0, 0.0))
        u = a.action(x)[0]
        steps[on] = (a.last_control["reason"], world.step(x, u)[0])
    assert steps[False][0] == "brake"
    reason, after = steps[True]
    assert reason != "brake" and np.linalg.norm(after[:2] - x[:2]) > 1e-3
    assert min(slab_sweep(x[:2], after[:2], w) for w in walls) >= 0.17 - 1e-9


# ── the robots in each other's way ─────────────────────────────────────────────────────────────


def _planners(floor, seed=SEED):
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_demo as C

    spec = C.specification(seed, floor=floor)
    return C, spec, [C.Planner(spec, i, "layer") for i in range(2)]


def test_the_avoider_backs_out_of_an_aisle_and_steps_aside():
    """Seed 81000 (off) on the aisles: the cleaner, leaving aisle 2 westward, met the avoider
    coming in. The avoider gave way to (4, 2), behind the cleaner in the 1 m aisle, so neither
    could move until the horizon. It now backs out along the aisle to the hall and steps off the
    aisle's line."""
    C, spec, (cleaner, avoider) = _planners("aisles")
    learner = SimpleNamespace(goal=None)
    avoider.see((3.66, 2.28, -0.1, 0.0))  # the cleaner, heading west
    avoider.see((3.39, 2.28, 0.0, 0.0))  # held now: its last heading is kept
    assert avoider.give_way(learner, np.array([2.74, 1.72]), 197.6)
    assert tuple(avoider.nodes[avoider.goal]) == (1.0, 1.0)
    assert avoider.mode == "give way" and learner.goal == (1.0, 1.0)


def test_at_an_aisles_closed_end_the_cleaner_backs_out_instead():
    """An avoider at the closed end of an aisle, the cleaner coming in, has no way out: the
    cleaner backs out to the hall and steps aside."""
    C, spec, (cleaner, avoider) = _planners("aisles")
    learner = SimpleNamespace(goal=None)
    avoider.see((6.1, 2.0, 0.3, 0.0))  # the cleaner, coming in
    assert not avoider.give_way(learner, np.array([6.9, 2.0]), 50.0)
    assert avoider.giving_way is None and learner.goal is None
    cleaner.see((6.9, 2.0, 0.0, 0.0))  # the avoider, not seen moving
    assert cleaner.give_way(learner, np.array([6.1, 2.0]), 50.0)
    assert tuple(cleaner.nodes[cleaner.goal]) == (1.0, 1.0)
    assert cleaner.events[-1]["reason"] == "the avoider has no way out"


def test_in_an_aisle_the_avoider_clears_the_cleaners_route_past_its_goal():
    """Seed 81002 (coverage_field) on the aisles, re-run with the first give-way fix: the cleaner,
    heading for a spill at (6, 2), met the avoider coming out of aisle 2. Jiggling face to face,
    neither had a steady heading, so nodes further along the aisle passed for clear of the
    cleaner's line: they took turns giving way inside the aisle from 112 s to the horizon. Told
    the cleaner's goal, the avoider goes on past it, to the aisle's end."""
    C, spec, (cleaner, avoider) = _planners("aisles")
    learner = SimpleNamespace(goal=None)
    avoider.see((3.09, 1.72, 0.02, 0.06))  # the cleaner, jiggling
    spill = avoider.index[(6, 2)]
    assert avoider.give_way(learner, np.array([3.94, 2.09]), 112.9, other_goal=spill)
    assert tuple(avoider.nodes[avoider.goal]) == (7.0, 2.0)
    route = avoider.route((3.09, 1.72), spill)
    assert C.polyline_distance(avoider.nodes[avoider.goal], route) >= C.SEPARATION


def test_already_clear_of_the_cleaners_route_the_avoider_stays_put():
    C, spec, (cleaner, avoider) = _planners("aisles")
    learner = SimpleNamespace(goal=None)
    avoider.see((6.0, 2.0, 0.0, 0.0))  # the cleaner, cleaning at its goal
    assert avoider.give_way(learner, np.array([7.0, 2.0]), 130.0, other_goal=avoider.index[(6, 2)])
    assert tuple(avoider.nodes[avoider.goal]) == (7.0, 2.0)


def test_deeper_than_the_cleaners_goal_the_avoider_has_it_back_out():
    """The cleaner's goal is the aisle's end, the avoider between it and the end: the avoider has
    no node clear of the cleaner's route, so the cleaner backs out to the hall, clear of the
    avoider's route out to aisle 3."""
    C, spec, (cleaner, avoider) = _planners("aisles")
    learner = SimpleNamespace(goal=None)
    avoider.see((5.4, 2.0, 0.3, 0.0))
    assert not avoider.give_way(learner, np.array([6.3, 2.0]), 90.0, avoider.index[(7, 2)])
    out = cleaner.index[(4, 3)]
    cleaner.see((6.3, 2.0, 0.0, 0.0))
    assert cleaner.give_way(learner, np.array([5.4, 2.0]), 90.0, other_goal=out)
    node = cleaner.nodes[cleaner.goal]
    assert node[0] <= 1.0  # in the hall
    assert C.polyline_distance(node, cleaner.route((6.3, 2.0), out)) >= C.SEPARATION


def test_a_route_runs_along_the_lanes_and_never_through_a_wall():
    C, spec, (cleaner, _) = _planners("aisles")
    route = cleaner.route((3.2, 2.1), cleaner.index[(4, 3)])
    assert tuple(route[0]) == (3.2, 2.1)
    lanes = [tuple(map(float, p)) for p in route[1:]]
    assert lanes == [
        (3.0, 2.0),
        (2.0, 2.0),
        (1.0, 2.0),
        (1.0, 3.0),
        (2.0, 3.0),
        (3.0, 3.0),
        (4.0, 3.0),
    ]
    assert C.polyline_distance((2.0, 2.5), route) == pytest.approx(0.5)


def test_a_robot_finds_a_node_it_believes_wet_dry_only_close_up():
    """Seed 81002 (off) on the aisles: the cleaner, covering aisle 1, read node (5, 2) across the
    wall at a spill's edge, 0.31 from one spot and 0.146 from the next on the sensor's moving
    grid, and turned to clean it and back 65 times. In seed 81000 (off) the avoider did the same
    with (5, 1) in its own aisle, between covering it and leaving it to the cleaner. A node either
    robot believes wet is now found dry only from within LOOK, or on clean floor from anywhere:
    once a spill is cleaned, its edge nodes read the background and no robot goes to look."""
    C, spec, (cleaner, avoider) = _planners("aisles")
    node = cleaner.index[(5, 2)]

    def look(here, q, value):
        return SimpleNamespace(readings=(SimpleNamespace(q=q, value=value),), sensor_center=here)

    for planner in (cleaner, avoider):
        planner.sense(look((5.18, 1.0), (5.18, 1.62), 0.31), 72.12)
        assert node in planner.wet
        planner.sense(look((4.97, 1.0), (4.97, 1.62), 0.146), 73.56)
        assert node in planner.wet  # 1.0 m away: still wet
        planner.sense(look((4.97, 1.0), (4.97, 1.62), 0.038), 74.0)
        assert node in planner.wet  # the lowest far reading of a live spill's tail seen: still wet
        planner.sense(look((5.1, 2.2), (4.97, 1.62), 0.10), 90.0)  # close up: dry
        assert node not in planner.wet
        planner.sense(look((5.18, 1.0), (5.18, 1.62), 0.31), 100.0)
        planner.sense(look((4.97, 1.0), (4.97, 1.62), C.BACKGROUND + 0.004), 110.0)
        assert node not in planner.wet  # 1.0 m away, but clean floor: dry
    assert C.BACKGROUND < C.CLEAR < 0.038
    far = cleaner.index[(2, 4)]  # never believed wet: a far reading still says dry
    cleaner.sense(look((1.0, 4.0), (1.9, 4.0), 0.01), 91.0)
    assert far in cleaner.cleaned


def test_clean_floor_far_from_where_a_node_read_wet_does_not_dry_it():
    """Seed 81008 (coverage_frozen) on the aisles: the cleaner, in aisle 3, read node (3, 4) wet
    at its sensor's edge, 0.31 at (3.28, 3.61) from a spill at (4.01, 3.96) in aisle 4. It turned
    back toward the hall to go round to it, and a step on read (2.63, 3.63), 0.65 m from the wet
    spot and as near (3, 4), clean: dry. It turned back to its run, read the node wet again, and
    so on every 2.6 s for a minute; the spill took 188 s to clean. A clean reading now dries a
    node from afar only within SPOT of where it read wet, which rules out the spill that wet it."""
    C, spec, (cleaner, _) = _planners("aisles")
    node = cleaner.index[(3, 4)]

    def look(here, q, value):
        return SimpleNamespace(readings=(SimpleNamespace(q=q, value=value),), sensor_center=here)

    assert C.SPOT == pytest.approx(C.R_CLEAR - C.R_WET) and 0.5 < C.SPOT < 0.6
    cleaner.sense(look((2.65, 2.98), (3.275, 3.605), 0.31), 60.0)
    assert node in cleaner.wet
    cleaner.sense(look((2.0, 3.0), (2.625, 3.625), C.BACKGROUND + 0.01), 62.76)
    assert node in cleaner.wet  # clean, but 0.65 m from where it read wet: the spill may be there
    cleaner.sense(look((2.6, 3.0), (3.2, 3.7), C.BACKGROUND + 0.01), 70.0)
    assert node not in cleaner.wet  # clean 0.12 m from it: no spill could have wet it


def test_a_robot_that_cannot_reach_its_give_way_node_gives_up():
    C, spec, (cleaner, avoider) = _planners("aisles")
    cfg = C.configuration(spec["steps"])
    x = np.array([2.74, 1.72, 0.0, 0.0])
    a = C.learner(spec, 1, cfg, x, C.communication())
    avoider.see((3.66, 2.28, -0.1, 0.0))
    avoider.see((3.39, 2.28, 0.0, 0.0))
    assert avoider.give_way(a, x, 197.6)
    avoider.decide(a, x, 197.6 + C.GIVE_WAY_REACH - 0.12, 0.12)  # still on its way: it waits
    assert avoider.mode == "give way"
    avoider.decide(a, x, 197.6 + C.GIVE_WAY_REACH + 0.12, 0.12)  # not there in time: it gives up
    assert avoider.giving_way is None and avoider.mode != "give way"


def test_after_the_avoider_gives_up_the_cleaner_gives_way_first():
    """Seed 81003 (off) on the islands: both robots made for node (6, 4), east of the second
    island. The avoider, pressed into the island's corner, gave way to a node it could reach only
    past the cleaner, gave up, and was asked again every 20 s to the horizon. After it gives up,
    the cleaner is asked first, once, and steps away from the avoider's route."""
    C, spec, planners = _planners("islands", 81003)
    cleaner, avoider = planners
    cfg = C.configuration(spec["steps"])
    x = [np.array([6.47, 4.56, 0.0, 0.0]), np.array([5.70, 4.60, 0.0, 0.0])]
    agents = [C.learner(spec, i, cfg, x[i], C.communication()) for i in range(2)]
    node = int(np.argmin(np.linalg.norm(avoider.nodes - (6.0, 4.0), axis=1)))
    for i in range(2):
        planners[i]._set(agents[i], node, "cover", "new run", 141.2)
        planners[i].see(x[1 - i])
    goals, done = [node, node], [False, False]
    assert C.give_way_turn(planners, agents, x, 141.4, 1, done, goals) == 1  # the avoider first
    t = 141.4 + C.GIVE_WAY_REACH + 0.12
    avoider.decide(agents[1], x[1], t, 0.12)  # never got there: it gives up
    assert avoider.giving_way is None and avoider.gave_up
    assert C.give_way_turn(planners, agents, x, t, 1, done, goals) == 0  # now the cleaner
    assert cleaner.mode == "give way" and not avoider.gave_up
    assert tuple(cleaner.nodes[cleaner.goal]) in ((7.0, 4.0), (7.0, 5.0))  # away from it
    cleaner.giving_way = None
    assert C.give_way_turn(planners, agents, x, t + 5.0, 1, done, goals) == 1  # then as before


def test_after_the_avoider_gives_up_in_an_aisle_the_cleaner_backs_out_of_it():
    """Spill sites series 9, episode 5 on the aisles (seed 84905, every arm), 2026-12-21: the
    cleaner, bound for (5, 1), met the avoider in aisle 1. The avoider gave way to (6, 1), past
    the cleaner's goal, but stopped 0.39 m short of it, and gave up. The cleaner, asked first,
    gave way to the hall, lost sight of the avoider following it out, and turned back into the
    aisle, where the avoider gave way deeper again: every 39 s to the horizon. It now keeps on to
    its node, as for an avoider with no way out."""
    C, spec, planners = _planners("aisles", 84905)
    cleaner, avoider = planners
    cfg = C.configuration(spec["steps"])
    x = [np.array([5.06, 0.72, 0.0, 0.0]), np.array([5.73, 1.28, 0.0, 0.0])]
    agents = [C.learner(spec, i, cfg, x[i], C.communication()) for i in range(2)]
    cleaner._wet(cleaner.index[(5, 1)], 30.96, 0.316, "sensed")  # across the wall from the spill
    cleaner._set(agents[0], cleaner.index[(5, 1)], "clean", "spill sensed", 30.96)
    run = [avoider.index[(c, 2)] for c in (1, 2, 3)]
    avoider._set(agents[1], run[0], "cover", "new run", 47.16, run)
    for i in range(2):
        planners[i].see(x[1 - i])
    done = [False, False]
    goals = [cleaner.goal, avoider.goal]
    assert C.give_way_turn(planners, agents, x, 74.16, 1, done, goals) == 1  # the avoider first
    assert tuple(avoider.nodes[avoider.goal]) == (6.0, 1.0)  # past the cleaner's goal
    t = 74.16 + C.GIVE_WAY_REACH + 0.12
    avoider.decide(agents[1], x[1], t, 0.12)  # pinned 0.39 m short of it: it gives up
    assert avoider.gave_up and avoider.mode == "cover"
    goals = [cleaner.goal, avoider.goal]
    assert C.give_way_turn(planners, agents, x, t + 0.12, 1, done, goals) == 0  # now the cleaner
    assert tuple(cleaner.nodes[cleaner.goal]) == (1.0, 0.0)  # in the hall, off the avoider's way
    assert cleaner.giving_way["firm"]
    cleaner.see(None)  # the avoider, following it out, out of sensor range
    cleaner.decide(agents[0], np.array([3.79, 0.93, -0.3, 0.0]), 100.08, 0.12)
    assert cleaner.mode == "give way"  # keeps on out of the aisle
    cleaner.decide(agents[0], np.array([1.0, 0.1, 0.0, 0.0]), 108.0, 0.12)  # there, none in sight
    assert cleaner.giving_way is None and cleaner.mode == "clean"  # back to its spill node


def test_a_cleaner_cut_off_from_a_spill_by_a_wall_goes_round_to_it():
    """Seed 81006 (all three coverage arms) on the rooms floor: a spill at (3.89, 2.14), just
    south of the wall at y = 2.5, read wet at (4, 3) across it, a group of its own. The cleaner
    went there, found it still wet, and picked it again at every step to the horizon. A group
    it has tried in full now waits while another has a node to try, so it goes round to the
    spill's own nodes (the same on the aisles, 81000 coverage_field, a wall between aisles)."""
    C, spec, (cleaner, _) = _planners("rooms", 81006)
    cfg = C.configuration(spec["steps"])
    x = np.array([4.0, 3.0, 0.0, 0.0])
    a = C.learner(spec, 0, cfg, x, C.communication())
    for xy, value in (((4, 3), 0.59), ((4, 2), 1.02), ((5, 2), 0.34)):
        cleaner._wet(cleaner.index[xy], 69.0, value, "sensed")
    cleaner._set(a, cleaner.index[(4, 3)], "clean", "spill sensed", 69.7)
    cleaner.decide(a, x, 75.0, 0.12)  # there, and still wet
    assert cleaner.mode == "clean" and tuple(cleaner.nodes[cleaner.goal]) == (4.0, 2.0)
    # once every group is tried, all are tried again
    cleaner.tried |= {cleaner.index[(4, 2)], cleaner.index[(5, 2)]}
    assert len(cleaner.spill_targets()) == 2 and not cleaner.tried


def test_a_robot_backing_out_for_one_with_no_way_out_keeps_on_out_of_sight():
    """Seed 81002 (coverage_frozen) on the aisles: the avoider, deeper in aisle 1 than the
    cleaner's goal at its closed end, had no way out, and the cleaner gave way toward the hall.
    It lost sight of the avoider 0.4 m on and took its goal up again, every 6 s to the horizon.
    It now keeps on to its node; a robot stepping aside still stops once the other is gone."""
    C, spec, planners = _planners("aisles", 81002)
    cleaner, avoider = planners
    cfg = C.configuration(spec["steps"])
    x = [np.array([5.02, 0.73, 0.0, 0.0]), np.array([5.76, 1.24, 0.0, 0.0])]
    agents = [C.learner(spec, i, cfg, x[i], C.communication()) for i in range(2)]
    goals = [cleaner.index[(7, 1)], avoider.index[(0, 0)]]
    cleaner._set(agents[0], goals[0], "cover", "along the run", 180.5)
    avoider._set(agents[1], goals[1], "patrol", "oldest visit", 180.7)
    for i in range(2):
        planners[i].see(x[1 - i])
    assert C.give_way_turn(planners, agents, x, 183.1, 1, [False, False], goals) == 0
    assert cleaner.mode == "give way" and cleaner.giving_way["firm"]
    cleaner.see(None)  # out of sensor range
    cleaner.decide(agents[0], np.array([4.6, 0.8, 0.0, 0.0]), 184.6, 0.12)
    assert cleaner.mode == "give way"  # keeps on to its node
    cleaner.giving_way["firm"] = False  # stepping aside: once the other is gone, it is done
    cleaner.decide(agents[0], np.array([4.5, 0.8, 0.0, 0.0]), 184.7, 0.12)
    assert cleaner.giving_way is None and cleaner.mode != "give way"


def test_through_a_wall_the_robots_keep_apart_without_moving_over():
    """Seed 81002 (coverage) on the aisles: the robots, in aisles 1 and 2 heading past each other,
    each moved over to its right, into the wall between them, too close to pass, and held each
    other off for 211 s. With the wall between, each keeps the guard's distance and no more."""
    C, spec, _ = _planners("aisles")
    cfg = C.configuration(spec["steps"])
    walls = [tuple(o) for o in spec["obstacles"]]
    a, b = (4.4, 1.0, -0.3, 0.0), (3.7, 2.0)
    assert C.other_robot(a, b, cfg.sensor_radius, cfg)[2] != (0.0, 0.0)  # as if no wall
    projection, guard, offset = C.other_robot(a, b, cfg.sensor_radius, cfg, walls)
    assert offset == (0.0, 0.0) and projection == guard
    assert guard[:2] == pytest.approx(b)
    # in one lane, with no wall between, it still moves over to pass on the right
    assert C.other_robot(a, (3.7, 1.3), cfg.sensor_radius, cfg, walls)[2] != (0.0, 0.0)


# ── episodes: learning off, and the measures on a floor with an island ─────────────────────────


@pytest.fixture(scope="module")
def short_runs():
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_demo as C

    frozen = C.execute(C.specification(SEED, 40), "coverage_frozen")
    island = C.execute(C.specification(SEED, 40, "island"), "coverage")
    return frozen, island


def test_learning_off_never_updates_the_learners(short_runs):
    frozen, _ = short_runs
    assert frozen["learning"] == "frozen" and frozen["arm"] == "coverage_frozen"
    reasons = {u["diagnostic"]["reason"] for ups in frozen["updates"] for u in ups}
    assert reasons == {"frozen"}
    assert all(s["version"] == 0 for agent in frozen["samples"] for s in agent)
    assert frozen["metrics"]["updates_judged"] == [0, 0]
    assert frozen["metrics"]["learning"] == "frozen"


def test_an_islands_floor_counts_only_its_floor(short_runs):
    _, island = short_runs
    m = island["metrics"]
    assert m["floor"] == "island" and m["outcome"] == "timeout"
    assert set(m["coverage_at"]) == {"60", "120", "180"}
    assert 0.0 < m["covered"] < 1.0
    first = np.array([[math.inf if v is None else v for v in f] for f in island["first_cover"]])
    floor = F.floor_mask(island["spec"])
    assert floor.sum() == 176
    assert m["covered"] == pytest.approx(np.isfinite(first).any(axis=0)[floor].mean())
    assert m["blocks_left"] == 44 - int(
        np.all(np.isfinite(first).any(axis=0)[F.block_cells(island["spec"])], axis=1).sum()
    )
    assert m["cover_distance"] is None  # not covered: no distance (JSON null)
    assert len(m["stuck"]) == 2 and m["stalled"] is False and m["stall_reasons"] == [None, None]


def test_the_ladder_runs_and_reports(tmp_path):
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_ladder as L

    out = L.main(
        [
            "--out", str(tmp_path), "--floors", "island", "--arms", "coverage_frozen",
            "--seeds", str(SEED), "--steps", "20", "--workers", "1",
        ]
    )  # fmt: skip
    floor = out["floors"]["island"]
    assert floor["topology"]["holes"] == 1
    assert floor["references"]["tsp"]["optimal"] and floor["references"]["tsp"]["makespan"] == 21.0
    arm = floor["arms"]["coverage_frozen"]
    assert arm["n"] == 1 and arm["outcomes"]["timeout"] == 1
    text = (tmp_path / "LADDER.md").read_text(encoding="utf-8")
    assert "| island | coverage_frozen | 0/1 |" in text
    assert (tmp_path / "floors" / "island.svg").read_text().startswith("<svg")
    assert (tmp_path / "island" / "REPORT.md").exists()
