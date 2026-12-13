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


def test_only_demo_2cs_learners_turn_on_the_snap_fallback():
    """The crossing and hazard demos (and the C++ port's parity cases) route as vendored."""
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_demo as C
    from grl_snam.coph.sharing import LedgerFieldLearner

    spec = C.specification(SEED, floor="rooms")
    cfg, x = C.configuration(spec["steps"]), np.array([0.0, 0.0, 0.0, 0.0])
    floor = C.learner(spec, 0, cfg, x, C.communication())
    assert floor.navigation[C.SNAP_FALLBACK] is True
    assert floor.stages[0].entry_navigation[C.SNAP_FALLBACK] is True  # so replays route alike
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
    assert C.SNAP_FALLBACK not in hazard.navigation
    assert C.SNAP_FALLBACK not in hazard.stages[0].entry_navigation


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
