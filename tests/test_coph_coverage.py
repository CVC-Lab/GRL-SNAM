"""Demo 2c (grl_snam.coph.coverage_demo): coverage with spills, two robots on CoPH.

The floor's cells and how a move covers them, the spills, each robot's planner (what it knows, and
its goal under both approaches), short episodes of the three default arms through the feed (a live
run's messages equal its replay's), the timeline the viewer draws from, a run file, and the
walkthrough's steps. The episodes use two early spills (``SPILLS``) in place of the seed's, so
that 60 steps (7.2 s) reach them. These tests need torch, not pycvc_gl.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from grl_snam.ariadne import coph
from grl_snam.coph import coverage_demo as C
from grl_snam.coph import feed, runfile
from grl_snam.coph import timeline as coph_timeline
from grl_snam.coph.evaluation import load
from grl_snam.coph.floor import block_cells, first_cover, grid, spill_risk, swept
from grl_snam.coph.records import Observation, Reading
from grl_snam.coph.timeline import Timeline

STEPS = 60  # 7.2 s
SEED = 81000
#: Two early spills: one on the cleaner's first lane (row 0), one beside the avoider's start.
SPILLS = [
    dict(id=0, time=1.0, x=2.05, y=0.1, sigma=0.45, amplitude=1.5),
    dict(id=1, time=2.0, x=6.0, y=4.95, sigma=0.45, amplitude=1.5),
]


def _spec(steps=STEPS):
    return dict(C.specification(SEED, steps), spills=[dict(s) for s in SPILLS])


# ── the floor ──────────────────────────────────────────────────────────────────────────────────


def test_the_floor_is_8_by_6_blocks_of_4_cells():
    spec = C.specification(SEED)
    assert grid(spec).shape == (192, 2)
    blocks = block_cells(spec)
    assert blocks.shape == (48, 4)
    assert sorted(blocks.ravel().tolist()) == list(range(192))  # each cell in one block


def test_a_pass_along_a_lane_covers_its_blocks():
    spec = C.specification(SEED)
    centres, blocks = grid(spec), block_cells(spec)
    row0 = set(blocks[:8].ravel().tolist())
    for off in (0.0, 0.1):  # on the lane, and 0.1 m off it
        hit = swept(centres, (0.0, off), (7.0, off), spec["coverage"]["brush"])
        assert set(np.flatnonzero(hit).tolist()) == row0
    # first_cover is the runner's rule over poses: the start covers its own block.
    t = first_cover(spec, [(0.0, [0.0, 0.0]), (1.0, [1.0, 0.0])])
    assert np.isfinite(t).sum() == 8 and set(t[np.isfinite(t)]) == {0.0, 1.0}


def test_spills_are_seeded_and_kept_apart():
    a, b = C.draw_spills(SEED), C.draw_spills(SEED)
    assert a == b and a != C.draw_spills(SEED + 1)
    assert len(a) == C.SPILL_COUNT
    times = [s["time"] for s in a]
    assert times == sorted(times) and all(
        C.SPILL_WINDOW[0] <= t <= C.SPILL_WINDOW[1] for t in times
    )
    slack = 2 * math.hypot(C.SPILL_JITTER, C.SPILL_JITTER)
    for s in a:
        assert min(math.dist((s["x"], s["y"]), p) for p in C.STARTS) >= C.SPILL_CLEARANCE[0] - slack
    for s, t in zip(a, a[1:]):
        assert math.dist((s["x"], s["y"]), (t["x"], t["y"])) >= C.SPILL_CLEARANCE[1] - slack


def test_a_spill_is_out_from_its_time_until_it_is_cleaned():
    field = C.SpillField(SPILLS)
    at = np.array([2.05, 0.1])
    assert field.risk(at, 0.5) == pytest.approx(0.02)
    assert field.risk(at, 1.0) == pytest.approx(1.52)
    assert field.clean((2.05, 0.7), 1.5, 0) == []  # 0.6 m away: outside the brush
    assert field.clean((2.0, 0.0), 1.5, 0) == [0]
    assert field.risk(at, 1.6) == pytest.approx(0.02) and not field.done(1.6)
    assert spill_risk(SPILLS, at, 1.4, {0: 1.5}) == pytest.approx(1.52)  # before its cleaning
    field.clean((6.0, 5.0), 2.5, 0)
    assert field.done(2.5) and field.cleaned == {0: (1.5, 0), 1: (2.5, 0)}


# ── the planner ────────────────────────────────────────────────────────────────────────────────


def _robot(agent, approach="layer", spec=None):
    """A robot's planner and its CoPH learner at its start."""
    spec = spec or _spec()
    cfg, comm = C.configuration(spec["steps"]), C.communication()
    x = np.array(spec["initials"][agent], float)
    planner = C.Planner(spec, agent, approach, cfg.sensor_radius)
    planner.visit(x[:2], x[:2], 0.0)
    return planner, C.learner(spec, agent, cfg, x, comm), x


def _observation(t, points, values):
    return Observation(t, tuple(Reading(f"r:{k}", t, tuple(q), float(v))
                                for k, (q, v) in enumerate(zip(points, values))), ())  # fmt: skip


def test_a_robot_believes_what_it_senses():
    p, _, _ = _robot(0)
    p.sense(_observation(1.0, [(2.0, 0.0), (1.0, 0.0)], [1.2, 0.02]), 1.0)
    assert set(p.wet) == {2}
    assert p.events[-1] == dict(kind="wet", time=1.0, node=2, source="sensed", value=1.2)
    p.sense(_observation(3.0, [(2.1, 0.1)], [0.02]), 3.0)
    assert not p.wet and p.dried == {2: 3.0} and p.events[-1]["kind"] == "dry"


def test_a_stale_report_does_not_wet_a_node_found_dry():
    p, _, _ = _robot(0)
    p.sense(_observation(5.0, [(4.0, 2.0)], [0.02]), 5.0)  # node 20, dry at 5 s
    far = SimpleNamespace(q=(0.0, 5.0), timestamp=9.0, anchors=((4.0, 2.0, 1.0, 0.0, 0.0),))
    p.told(far, 9.0)  # outside the sender's sensor disc: its older evidence
    assert 20 not in p.wet
    near = SimpleNamespace(q=(4.5, 2.5), timestamp=9.0, anchors=((4.0, 2.0, 1.0, 0.0, 0.0),))
    p.told(near, 9.0)  # sensed when sent, after the robot found it dry: a new spill
    assert p.wet[20]["source"] == "told"


def test_a_coverage_message_carries_what_changed():
    a, la, xa = _robot(0)
    b, _, _ = _robot(1)
    a.decide(la, xa, 0.0, 0.12)  # a run along row 0
    m = a.message(0.0, xa, "1")
    assert m.claim == tuple(range(1, 8)) and len(m.visits) == 4 and m.dried == ()
    assert a.message(0.12, xa, "1").visits == ()  # nothing new since
    b.ingest(m, 0.0)
    assert b.covered_nodes()[0] and b.claim_other == tuple(range(1, 8))
    a.sense(_observation(1.0, [(3.0, 0.0)], [1.0]), 1.0)
    a.sense(_observation(2.0, [(3.0, 0.0)], [0.02]), 2.0)
    m = a.message(2.0, xa, "1")
    assert m.dried == ((3, 2.0),) and json.loads(json.dumps(m.dried)) == [[3, 2.0]]
    assert m.bytes() == len(json.dumps(m.__dict__, sort_keys=True, separators=(",", ":")))


def test_a_coverage_message_not_sent_goes_in_the_next_one():
    a, la, xa = _robot(0)
    a.decide(la, xa, 0.0, 0.12)
    a.sense(_observation(1.0, [(3.0, 0.0)], [1.0]), 1.0)
    a.sense(_observation(2.0, [(3.0, 0.0)], [0.02]), 2.0)
    m = a.message(2.0, xa, "1")
    a.unsend()  # over the byte budget
    a.visit(xa[:2], np.array([0.5, 0.0]), 2.12)
    again = a.message(2.12, xa, "1")
    assert {c for c, _ in m.visits} < {c for c, _ in again.visits} and again.dried == m.dried
    assert a.message(2.24, xa, "1").visits == () and a.message(2.36, xa, "1").dried == ()


def test_a_byte_budget_caps_what_each_robot_sends():
    """20 kB a robot: its first field packet (about 14 kB) fits and its second does not. Coverage
    messages (about 230 B each) still go after that, until the budget runs out."""
    budget = 20_000
    r = C.execute(_spec(), "coverage_field", C.communication(budget))
    m = r["metrics"]
    assert r["communication"]["byte_budget"] == budget and m["byte_budget"] == budget
    assert all(sum(b.values()) <= budget for b in m["bytes"])
    assert all(b["payload"] > 0 and b["coverage"] > 0 for b in m["bytes"])
    assert all(t is not None for t in m["field_stopped"]) and m["coverage_stopped"] == [None, None]
    assert m["claim_lapsed"] == [None, None]  # coverage messages still go
    assert all(s["field"] > 0 and s["coverage"] == 0 for s in m["budget_skips"])
    for i in range(2):
        after = [
            e
            for e in r["coverage_events"]
            if e["sender"] == i and e["time"] > m["field_stopped"][i]
        ]
        assert after, i  # coverage messages went on after the field's stopped
    unbudgeted = C.execute(_spec(12), "coverage_field")["metrics"]
    assert unbudgeted["byte_budget"] is None and unbudgeted["field_stopped"] == [None, None]
    assert unbudgeted["claim_lapsed"] == [None, None]


def test_the_layer_takes_a_lane_and_leaves_the_others_claim():
    p, learner, x = _robot(0)
    p.decide(learner, x, 0.0, 0.12)
    assert (p.mode, p.goal, p.run) == ("cover", 1, list(range(1, 8)))
    assert learner.goal == (1.0, 0.0)
    q, learner, x = _robot(0)
    q.ingest(SimpleNamespace(visits=(), claim=tuple(range(1, 8)), dried=()), 0.0)
    q.decide(learner, x, 0.0, 0.12)
    assert q.goal == 8 and q.run == list(range(8, 16))  # row 1 instead


def test_a_silent_robots_claim_lapses():
    """Past its byte budget a robot sends nothing; the other drops its last claim after
    CLAIM_LAPSE, and keeps what it last heard visited."""
    said = SimpleNamespace(visits=((5, 0.0),), claim=tuple(range(1, 8)), dried=())
    p, learner, x = _robot(0)
    p.ingest(said, 0.0)
    p.decide(learner, x, C.CLAIM_LAPSE, 0.12)
    assert p.goal == 8 and p.lapsed == []  # row 1: row 0 is still claimed
    q, learner, x = _robot(0)
    q.ingest(said, 0.0)
    t = C.CLAIM_LAPSE + 0.12
    q.decide(learner, x, t, 0.12)
    assert q.claim_other == () and q.lapsed == [(t, list(range(1, 8)))]
    assert q.goal == 1 and q.run == list(range(1, 8))  # row 0 is its to cover again
    assert q.heard[5] == 0.0


def test_vtask_goes_to_the_nearest_uncovered_block_every_step():
    p, learner, x = _robot(0, "vtask")
    p.claim_other = tuple(range(1, 8))  # vtask has no claims: it ignores this
    p.decide(learner, x, 0.0, 0.12)
    assert (p.mode, p.goal, p.run) == ("cover", 1, [])
    p.visit((0.0, 0.0), (1.0, 0.0), 1.0)
    p.decide(learner, np.array([1.0, 0.0, 0.0, 0.0]), 1.0, 0.12)
    assert p.goal == 2


def test_vtask_keeps_its_patrol_target_until_it_gets_there():
    """With the floor covered, a vtask robot patrols. Re-chosen every step, its two oldest
    targets traded places as it neared one, which it then never reached (seed 81002)."""
    p, learner, x = _robot(1, "vtask")
    p.visits[:] = 10.0
    p.visits[p.blocks[0]] = 1.0  # (0, 0): visited long ago
    p.visits[p.blocks[47]] = 0.0  # (7, 5): longer ago still
    p.decide(learner, np.array([6.5, 4.5, 0.0, 0.0]), 20.0, 0.12)
    assert (p.mode, p.goal) == ("patrol", 47)
    p.visit((6.5, 4.5), (6.6, 4.6), 20.12)
    p.decide(learner, np.array([6.6, 4.6, 0.0, 0.0]), 20.12, 0.12)  # (7, 5) is its nearest now
    assert p.goal == 47
    p.visit((6.6, 4.6), (6.9, 4.9), 20.24)
    p.decide(learner, np.array([6.9, 4.9, 0.0, 0.0]), 20.24, 0.12)  # there: the next oldest
    assert p.goal == 0


def test_a_patrol_goal_is_reached_once_its_block_is_swept():
    """A patrol goal used to count as reached 0.3 m from its node. A robot that came in at an
    angle turned back with a far cell unswept, so the block stayed the oldest, and the cleaner went
    back and forth between two such blocks (seed 81001, coverage at 15 kB)."""
    p, learner, x = _robot(0)
    p.visits[:] = 10.0
    p.visits[p.blocks[5]] = 0.0  # (5, 0): visited longest ago
    p.visits[p.blocks[35]] = 1.0  # (3, 4): next
    p.decide(learner, np.array([4.0, 1.0, 0.0, 0.0]), 20.0, 0.12)
    assert (p.mode, p.goal) == ("patrol", 5)
    p.visit((4.0, 1.0), (4.8, 0.2), 22.0)  # in at an angle, 0.28 m from (5, 0)
    assert np.sum(p.visits[p.blocks[5]] == 22.0) == 3  # the far cell, (5.25, -0.25), unswept
    p.decide(learner, np.array([4.8, 0.2, 0.0, 0.0]), 22.0, 0.12)
    assert (p.mode, p.goal) == ("patrol", 5)
    p.visit((4.8, 0.2), (4.95, 0.05), 22.12)
    p.decide(learner, np.array([4.95, 0.05, 0.0, 0.0]), 22.12, 0.12)
    assert (p.mode, p.goal) == ("patrol", 35)
    q, learner, x = _robot(0)  # the other robot's sweep counts too, once it has been heard
    q.visits[:] = 10.0
    q.visits[q.blocks[5]] = 0.0
    q.visits[q.blocks[35]] = 1.0
    q.decide(learner, np.array([4.0, 1.0, 0.0, 0.0]), 20.0, 0.12)
    cells = tuple((int(c), 21.0) for c in q.blocks[5])
    q.ingest(SimpleNamespace(visits=cells, claim=(), dried=()), 21.5)
    q.decide(learner, np.array([4.0, 1.0, 0.0, 0.0]), 21.5, 0.12)
    assert (q.mode, q.goal) == ("patrol", 35)


def test_the_cleaner_goes_to_a_spill_and_the_avoider_leaves_wet_floor_to_it():
    p, learner, x = _robot(0)
    p.decide(learner, x, 0.0, 0.12)
    p.sense(_observation(1.0, [(3.0, 1.0)], [1.4]), 1.0)
    p.decide(learner, x, 1.0, 0.12)
    assert (p.mode, p.goal) == ("clean", 11) and p.events[-1]["reason"] == "spill sensed"
    a, learner, x = _robot(1)
    a.sense(_observation(1.0, [(6.0, 4.0)], [1.4]), 1.0)
    assert not a.candidates()[38]
    a.decide(learner, x, 1.0, 0.12)
    assert a.mode == "cover" and 38 not in a.run


# ── episodes ───────────────────────────────────────────────────────────────────────────────────


# ── the other robot ────────────────────────────────────────────────────────────────────────────


def test_the_other_robot_is_two_discs_once_sensed():
    cfg = C.configuration(STEPS)
    own = 0.12 + cfg.safety_margin
    assert (
        C.other_robot((0.0, 0.0), (cfg.sensor_radius + 0.01, 0.0), cfg.sensor_radius, cfg) is None
    )
    (px, py, pr), (gx, gy, gr), offset = C.other_robot(
        (0.0, 0.0), (1.2, 0.0), cfg.sensor_radius, cfg
    )
    assert (px, py) == pytest.approx((1.2, C.KEEP_RIGHT))  # left of the robot, looking east
    assert offset == pytest.approx((0.0, -C.PASS))  # standing, the other dead ahead: step right
    moving = C.other_robot((0.0, 0.0, 0.0, 0.5), (1.2, 0.0), cfg.sensor_radius, cfg)[2]
    assert moving == pytest.approx((0.0, 0.0))  # heading north, the other abeam: no offset
    behind = C.other_robot((0.0, 0.0, -0.5, 0.0), (1.2, 0.0), cfg.sensor_radius, cfg)[2]
    assert behind == pytest.approx((0.0, 0.0))
    assert pr + own == pytest.approx(C.SEPARATION)
    assert (gx, gy) == pytest.approx((1.2, 0.0)) and gr + own == pytest.approx(C.GUARD)
    assert C.GUARD - 0.12 >= C.CONTACT - 1e-12  # one step of the other's motion to spare
    # Already closer: each disc's distance is the present gap, which the robot may hold.
    (px, py, pr), (gx, gy, gr), _ = C.other_robot((0.0, 0.0), (0.0, 0.7), cfg.sensor_radius, cfg)
    assert (px, py) == pytest.approx((-C.KEEP_RIGHT, 0.7))
    assert pr + own == pytest.approx(min(C.SEPARATION, math.hypot(C.KEEP_RIGHT, 0.7)), abs=1e-5)
    assert gr + own == pytest.approx(min(C.GUARD, 0.7), abs=1e-5)


def test_no_moving_disc_leaves_the_controller_as_it_was():
    planner, a, x = _robot(0)
    planner.decide(a, x, 0.0, 0.12)
    u0, raw0 = a.action(x)
    meta0 = dict(a.last_control)
    other, b, _ = _robot(0)
    other.decide(b, x, 0.0, 0.12)
    b.navigation["moving_obstacles"], b.navigation["moving_guard"] = [], []
    u1, raw1 = b.action(x)
    assert np.array_equal(u0, u1) and np.array_equal(raw0, raw1)
    assert "moving_obstacles" not in meta0 and "moving_obstacles" not in b.last_control


def _meet(initials, goals, steps):
    """Two robots, each driving to its goal with the runner's sensing and avoidance, no planner:
    their tracks and the safety layer's reasons."""
    from grl_snam.coph.records import Transition
    from grl_snam.coph.staggered_demo import sense

    spec = dict(_spec(steps), spills=[], initials=[[*map(float, z), 0.0, 0.0] for z in initials])
    cfg, comm = C.configuration(steps), C.communication()
    spills = C.SpillField([])
    x = [np.array(z, float) for z in spec["initials"]]
    worlds, agents = [], []
    for i in range(2):
        w = C.FloorWorld(
            dict(
                spec,
                initial=spec["initials"][i],
                goal=list(goals[i]),
                risk_weight=spec["risk_weights"][i],
            ),
            cfg,
            spills,
        )
        w.seed = i
        worlds.append(w)
        a = C.learner(spec, i, cfg, x[i], comm)
        a.goal = goals[i]
        a.observe(sense(w, x[i], 0, 0.0))
        agents.append(a)
    tracks, reasons, hits = [[x[0][:2].copy()], [x[1][:2].copy()]], [], []
    for tick in range(1, steps + 1):
        u = []
        for i in range(2):
            sensed = C.other_robot(x[i], x[1 - i], cfg.sensor_radius, cfg)
            if sensed is not None:
                agents[i].navigation.update(C.avoidance(sensed))
            try:
                u.append(agents[i].action(x[i])[0])
            finally:
                for key in C.AVOIDANCE_KEYS:
                    agents[i].navigation.pop(key, None)
            if sensed is not None:
                reasons.append(agents[i].last_control["reason"])
        for i in range(2):
            worlds[i].time = tick * cfg.dt
            after, hit, _, _ = worlds[i].step(x[i], u[i])
            tr = Transition(
                tick - 1, tick * cfg.dt, tuple(x[i]), tuple(u[i]), tuple(after), agents[i].version
            )
            x[i] = after
            hits.append(hit)
            agents[i].observe(sense(worlds[i], x[i], tick, tick * cfg.dt), tr)
            agents[i].advance(x[i])
            tracks[i].append(x[i][:2].copy())
    return np.array(tracks), reasons, hits


def _head_on(steps=160):
    """Two robots on lane row 0, each driving to the other's start."""
    return _meet([(1.0, 0.0), (5.0, 0.0)], [(5.0, 0.0), (1.0, 0.0)], steps)


def test_two_robots_meeting_head_on_pass_on_the_right():
    tracks, reasons, hits = _head_on()
    gaps = np.linalg.norm(tracks[0] - tracks[1], axis=1)
    assert gaps.min() > C.CONTACT  # they never touch
    assert not any(hits)
    assert any(r != "nominal" for r in reasons)  # the safety layer shaped the approach
    # They got past each other: each is beyond the other's start side of the meeting point.
    assert tracks[0][-1][0] > tracks[1][-1][0] + 1.0
    # Each kept to its own right while passing: the eastbound one went south (y < 0), the
    # westbound one north.
    meet = int(np.argmin(gaps))
    assert tracks[0][meet][1] < tracks[1][meet][1]


def test_robots_held_at_the_guards_distance_slide_apart():
    # Seed 81006 (vtask_off): the cleaner heading for (2, 0) and the avoider giving way to (2, 2),
    # standing 0.72 m apart, each command a little toward the other. Both braked for 160 s until
    # the projection held the true disc too and the guard checked the braking path.
    tracks, reasons, hits = _meet([(1.566, 0.517), (2.288, 0.573)], [(2.0, 0.0), (2.0, 2.0)], 40)
    gaps = np.linalg.norm(tracks[0] - tracks[1], axis=1)
    assert gaps.min() > C.CONTACT and not any(hits)
    assert np.linalg.norm(tracks[0][-1] - (2.0, 0.0)) < 0.3
    assert np.linalg.norm(tracks[1][-1] - (2.0, 2.0)) < 0.3


def test_the_avoider_gives_way_off_the_cleaners_line():
    # Pilot seed 81001 (coverage): the cleaner, heading north up column 4, met the avoider coming
    # down it; both held each other off at 0.73 m until the horizon.
    planner, a, _ = _robot(1)
    q = np.array([3.71, 3.12])
    planner.see((4.33, 2.74, 0.12, 0.29))  # moving north
    planner.see((4.33, 2.74, 0.0, 0.0))  # now stopped: its last heading is kept
    planner.give_way(a, q, 154.0)
    assert planner.mode == "give way"
    assert tuple(planner.nodes[planner.goal]) == (3.0, 3.0)  # west, off column 4
    assert tuple(a.goal) == (3.0, 3.0)
    planner.decide(a, np.array([3.0, 3.0, 0.0, 0.0]), 156.0, 0.12)  # there: it waits
    assert planner.giving_way["until"] == pytest.approx(156.0 + C.GIVE_WAY_HOLD)
    planner.see(None)  # the cleaner is out of range: it takes up its own goal again
    planner.decide(a, np.array([3.0, 3.0, 0.0, 0.0]), 157.0, 0.12)
    assert planner.giving_way is None and planner.mode != "give way"
    # Head on in a lane, the avoider steps aside, never back along the lane ahead of the cleaner.
    planner, a, _ = _robot(1)
    planner.see((3.0, 0.0, 0.5, 0.0))
    planner.give_way(a, np.array([4.0, 0.0]), 10.0)
    assert tuple(planner.nodes[planner.goal]) == (4.0, 1.0)


def test_robots_jittering_face_to_face_are_held_up():
    # Floor ladder, spill sites series 6, seed 84604 on the rooms floor: the cleaner's 9 steps from
    # 149.04 s, face to face with the avoider beside a doorway. It moved 1.5 cm net, but every few
    # steps it was faster than 0.05 m/s, so HELD's test of each step's speed never counted 8 slow
    # steps in a row: neither gave way until 270 s, and the episode ran out with 92 % covered.
    # Held up by its net movement for STANDOFF in a row, one of the two gives way.
    track = np.array(
        [
            (5.696, 3.168, 0.021, 0.019),
            (5.701, 3.173, 0.062, 0.055),
            (5.704, 3.176, -0.009, -0.007),
            (5.703, 3.174, -0.019, -0.017),
            (5.700, 3.172, -0.027, -0.024),
            (5.700, 3.172, 0.026, 0.022),
            (5.705, 3.176, 0.065, 0.056),
            (5.709, 3.179, -0.007, -0.006),
            (5.707, 3.178, -0.018, -0.016),
        ]
    )
    assert (np.hypot(track[:, 2], track[:, 3]) > C.HELD[1]).sum() == 2
    assert C.held_up(C.HELD[0], list(track), 0.12)
    assert not C.held_up(C.HELD[0] - 1, list(track), 0.12)  # not in sight and shaped for 8 steps
    assert not C.held_up(C.HELD[0], list(track[1:]), 0.12)  # not 8 steps of track yet
    # Moving on at 1.2 times the test's speed, it is not held up, however close the other.
    moving = [(1.2 * C.HELD[1] * 0.12 * k, 0.0) for k in range(C.HELD[0] + 1)]
    assert not C.held_up(C.HELD[0], moving, 0.12)
    assert C.STANDOFF == 10.0  # in 672 episodes on 2026-12-21, only this stand-off reached it


def test_encounters_counts_the_bodies_overlapping():
    def timeline(demo, path0, path1):
        spec = dict(initials=[[*path0[0], 0, 0], [*path1[0], 0, 0]], goals=[path0[-1], path1[-1]])
        tl = Timeline(demo, spec, "arm")
        for i, path in enumerate((path0, path1)):
            prev = np.array(path[0], float)
            for k, q in enumerate(path):
                v = (np.array(q, float) - prev) / 0.12
                tl.agents[i].poses.append((0.12 * k, [q[0], q[1], *v], 0, 0, False))
                prev = np.array(q, float)
            tl.agents[i]._dirty = True
        return tl

    east = [(0.1 * k, 0.0) for k in range(41)]
    west = [(4.0 - 0.1 * k, 0.0) for k in range(41)]
    beside = [(4.0 - 0.1 * k, 0.65) for k in range(41)]
    e = timeline("coverage", east, west).encounters()
    assert len(e["contacts"]) == 1 and e["closest"] == pytest.approx(0.0, abs=1e-9)
    assert timeline("coverage", east, beside).encounters()["contacts"] == []  # 0.65 m > 0.60 m
    # Demo 2a's agents are the same round robots: 0.65 m apart they clear, 0.35 m apart they touch.
    assert timeline("crossing", east, beside).encounters()["contacts"] == []
    alongside = [(4.0 - 0.1 * k, 0.35) for k in range(41)]
    assert len(timeline("crossing", east, alongside).encounters()["contacts"]) == 1


@pytest.fixture(scope="module")
def episodes(tmp_path_factory):
    """The three default arms at 60 steps with SPILLS: each live through the feed (its messages
    and its episode file), and the run file baked from them."""
    mp = pytest.MonkeyPatch()
    mp.setattr(C, "draw_spills", lambda seed, nodes=None: [dict(s) for s in SPILLS])
    root = tmp_path_factory.mktemp("coph-coverage")
    out = {}
    try:
        for arm in feed.DEFAULT_ARMS["coverage"]:
            live = []
            feed.run("coverage", arm, SEED, STEPS, sink=live.extend, out=root / "run")
            record = load(root / "run" / "episodes" / f"{SEED}_{arm}.json.gz")
            out[arm] = dict(live=live, record=record)
        path = coph.bake(root / "coverage.coph.npz", "coverage", feed.DEFAULT_ARMS["coverage"],
                         SEED, STEPS, "severe", root / "run")  # fmt: skip
    finally:
        mp.undo()
    return dict(arms=out, path=path, root=root)


def test_live_messages_equal_the_replay(episodes):
    for arm, e in episodes["arms"].items():
        live, replay = e["live"], feed.messages(e["record"])
        assert sorted(json.dumps(m) for m in live) == sorted(json.dumps(m) for m in replay), arm


def test_the_episodes_run_cleanly(episodes):
    for arm, e in episodes["arms"].items():
        m = e["record"]["metrics"]
        assert m["collisions"] == 0 and m["max_energy_residual"] < 1e-12, arm
        assert m["contacts"] == 0 and m["closest"] > C.CONTACT, arm
        assert 0.05 < m["covered"] < 1.0 and not m["success"]  # 7.2 s: not done
        bytes_ = {k: sum(b[k] for b in m["bytes"]) for k in ("payload", "coverage")}
        assert (bytes_["coverage"] > 0) == (arm != "off"), arm
        assert (bytes_["payload"] > 0) == (arm == "coverage_field"), arm
        assert m["claim_lapsed"] == [None, None], arm  # unbudgeted, messages never stop


def test_the_cleaner_cleans_the_spill_on_its_lane(episodes):
    for arm, e in episodes["arms"].items():
        r = e["record"]
        cleaned = [ev for ev in r["events"] if ev["kind"] == "cleaned"]
        assert [(c["spill"], c["agent"]) for c in cleaned] == [(0, 0)], arm
        modes = [ev["mode"] for ev in r["planner_events"][0] if ev["kind"] == "goal"]
        assert "clean" in modes, arm
        assert r["metrics"]["response"][0] < 6.0, arm


def test_shared_field_tells_the_cleaner_of_the_far_spill(episodes):
    def told(arm):
        events = episodes["arms"][arm]["record"]["planner_events"][0]
        return any(e["kind"] == "wet" and e["source"] == "told" and e["node"] in (38, 45, 46, 47)
                   for e in events)  # fmt: skip

    assert told("coverage_field") and not told("coverage") and not told("off")


def test_the_timeline_answers_what_the_runner_counted(episodes):
    for arm, e in episodes["arms"].items():
        r = e["record"]
        tl = Timeline("coverage", r["spec"], arm).ingest(e["live"])
        end = tl.duration
        for i in range(2):
            ours = np.array([math.inf if v is None else v for v in r["first_cover"][i]])
            assert np.array_equal(tl.first_cover(i), ours), arm
        state = tl.coverage_state(end)
        assert state["covered"] == pytest.approx(r["metrics"]["covered"])
        assert state["both"] == pytest.approx(r["metrics"]["overlap"])
        assert tl.metrics == r["metrics"]
        goals = [ev for ev in r["planner_events"][1] if ev["kind"] == "goal"]
        g = tl.goal(1, goals[-1]["time"])
        assert g[1] == goals[-1]["mode"] and tuple(g[0]) == C.NODES[goals[-1]["node"]]
        out, gone = tl.spills_at(end)
        assert [s["id"] for s in gone] == [0] and [s["id"] for s in out] == [1]
        assert tl.risk_at(np.array([[6.0, 4.95]]), end)[0] == pytest.approx(1.52)
        assert tl.idle(0, end) == pytest.approx(r["agents"][0]["idle_seconds"], abs=0.13)


def test_a_run_file_holds_the_three_arms(episodes):
    run = runfile.read(episodes["path"])
    assert run.demo == "coverage" and [a.arm for a in run.arms] == list(
        feed.DEFAULT_ARMS["coverage"]
    )
    for a, (arm, e) in zip(run.arms, episodes["arms"].items()):
        tl = a.timeline("coverage")
        assert tl.metrics == e["record"]["metrics"]
        assert np.array_equal(tl.covered(tl.duration)[0], np.isfinite(
            [math.inf if v is None else v for v in e["record"]["first_cover"][0]]))  # fmt: skip
        assert len(a.learning) == 2 and len(a.learning[0]["t"]) == len(tl.agents[0].updates)
    floor = run.floors()[0]
    assert floor.vmax == pytest.approx(1.5)  # the spills' peak, not the dry floor's
    image = floor.coverage_base(
        run.timelines()[0].covered(7.0), np.full(floor.points.shape[:2], 0.02)
    )
    assert image.shape == (floor.h, floor.w, 3) and image.dtype == np.uint8


def test_the_walkthrough_reads_the_episodes(episodes):
    timelines = runfile.read(episodes["path"]).timelines()
    steps = coph.tour_steps("coverage", timelines, SEED, "severe")
    assert len(steps) == 8 and steps[-1].learn == (0, "field")
    assert all(s.speed <= 1.0 and s.idle <= 1.0 for s in steps)  # real time, never faster
    ends = [s.until for s in steps if s.until is not None]
    assert ends == sorted(ends)
    assert "1.0 s: a spill appears" in steps[2].caption
    assert "Spill cleaned: left at" in steps[4].caption
    rows = coph.robot_rows(timelines, 7.0)
    assert [r["arm"] for r in rows] == ["off", "cov", "cov+field"]
    assert rows[0]["spills"] == "1/2" and rows[0]["coverage"] == "0 / 0"
    gate = coph.coverage_gate_line(timelines)
    assert "rejects an update" in gate and "demo 2a's none" in gate
    assert "10 paired seeds" in coph.MEASURED["coverage"] and coph.REFERENCE["coverage"] == ""


def test_summarize_pairs_the_arms_by_seed(episodes, tmp_path):
    (tmp_path / "episodes").mkdir()
    for arm, e in episodes["arms"].items():
        for seed in (SEED, SEED + 1):
            r = dict(e["record"], metrics=dict(e["record"]["metrics"], seed=seed))
            from grl_snam.coph.evaluation import dump

            dump(tmp_path / "episodes" / f"{seed}_{arm}.json.gz", r)
    out = C.summarize(tmp_path)
    assert out["arms"] == list(feed.DEFAULT_ARMS["coverage"])
    assert out["table"]["off"]["overlap"]["n"] == 2
    d = out["paired"]["coverage - off"]["overlap"]
    m = {a: episodes["arms"][a]["record"]["metrics"]["overlap"] for a in ("off", "coverage")}
    assert d["mean"] == pytest.approx(m["coverage"] - m["off"]) and d["ci"] == pytest.approx(0.0)
    assert "| coverage - off |" in (tmp_path / "REPORT.md").read_text()


def test_the_run_file_plays_back_without_torch(episodes):
    """What the page does with demo 2c's run file, in a Python where torch and Pillow cannot
    import: the floor, the walkthrough, the Robots table and the result line."""
    script = textwrap.dedent(f"""
        import importlib.abc, sys

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("torch", "PIL"):
                    raise ImportError(name + " is blocked")

        sys.meta_path.insert(0, Block())
        from grl_snam.ariadne import coph

        src = coph.Source.from_runfile({str(episodes["path"])!r}, "coverage")
        tls, floor = src.timelines, src.floors[2]
        t = tls[2].duration
        image = floor.coverage_base(tls[2].covered(t), tls[2].risk_at(floor.points, t))
        steps = coph.tour_steps("coverage", tls, {SEED}, "severe")
        print(len(steps), image.shape == (floor.h, floor.w, 3), len(coph.robot_rows(tls, t)))
        print(coph.coverage_result(tls, {SEED}))
        print("torch" in sys.modules, "PIL" in sys.modules)
        """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=False)  # fmt: skip
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "8 True 3"
    assert lines[1].startswith(f"This run (seed {SEED}): the task") and "not done" in lines[1]
    assert lines[2] == "False False"


class _Graphics:
    """A scene node: where it was last put."""

    def __init__(self):
        self.where = None

    def setTransform(self, matrix):
        self.where = list(matrix)


class _SceneHost:
    """The calls View makes on a Host, its scene and its Lab, counted a frame at a time."""

    def __init__(self):
        self.state, self.nodes, self.work = {}, {}, []
        self.scene = self.lab = self

    # the Host
    def get(self, key, default=None):
        return self.state.get(key, default)

    def set(self, key, value):
        self.state[key] = str(value)

    def set_many(self, values, prefix=""):
        self.state.update({f"{prefix}.{k}": str(v) for k, v in values.items()})

    def frame_bounds(self, lo, hi):
        pass

    # the scene
    def getGraphics(self, name):
        return self.nodes.setdefault(name, _Graphics())

    def hasGraphics(self, name):
        return name in self.nodes

    def removeGraphics(self, name):
        self.nodes.pop(name, None)

    # the Lab
    def add_mesh(self, name, *mesh, **kw):
        self.nodes[name] = _Graphics()

    def add_path(self, name, points, colour):
        self.nodes[name] = _Graphics()
        self.work.append(("path", name))

    def set_texture(self, name, image):
        self.work.append(("texture", name))


class _Camera:
    def update(self, target):
        pass


def test_each_frame_redraws_at_most_one_floor_and_one_track(episodes, monkeypatch):
    """The page plays evenly when no frame does much more than the others: a floor's image is
    redrawn only when what it shows changed, one arm's a frame, and one robot's track a frame.
    The sensor rings are meshes that follow the robots, so their floors need no redraw."""
    import grl_snam.fog_scene

    monkeypatch.setattr(grl_snam.fog_scene, "_style", lambda *a, **k: None)
    timelines = [
        Timeline("coverage", e["record"]["spec"], arm).ingest(e["live"])
        for arm, e in episodes["arms"].items()
    ]
    host = _SceneHost()
    view = coph.View(host, "coverage", timelines)
    host.work.clear()
    end, frames, redrawn = max(tl.duration for tl in timelines), 0, set()
    t = 0.0
    while t <= end:
        view.draw(t, _Camera())
        textures = [n for kind, n in host.work if kind == "texture"]
        tracks = [n for kind, n in host.work if kind == "path" and n.startswith("track_")]
        assert len(textures) <= 1 and len(tracks) <= 1, (t, host.work)
        redrawn.update(textures)
        host.work.clear()
        for k, tl in enumerate(timelines):  # each moving robot's ring sits under it, as drawn
            for i in range(2):
                s = tl.state(i, t, smooth=True)
                ring = host.nodes[f"ring_{k}_{i}"].where
                if s.active and s.outcome is None:
                    assert ring[3] == pytest.approx(s.q[0] + view.offsets[k]), (t, k, i)
                    assert ring[7] == pytest.approx(s.q[1]), (t, k, i)
        t, frames = t + 1.0 / coph.FPS, frames + 1
    assert redrawn == {f"floor_{k}" for k in range(len(timelines))}
    for _ in range(len(timelines)):  # the end: each floor catches up once
        view.draw(end, _Camera())
    host.work.clear()
    for _ in range(10):  # then, with nothing changing, no floor is redrawn
        view.draw(end, _Camera())
    assert not [n for kind, n in host.work if kind == "texture"]


def _arc_points(a, b, z, rise, ox):
    """An arc's points as the viewer drew them before it placed :data:`coph.UNIT_ARC`."""
    return [(a[0] + (b[0] - a[0]) * n / 16 + ox, a[1] + (b[1] - a[1]) * n / 16,
             z + rise * 4 * (n / 16) * (1 - n / 16)) for n in range(17)]  # fmt: skip


def _placed(matrix, points):
    m = matrix
    return [(m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7],
             m[8] * x + m[9] * y + m[10] * z + m[11]) for x, y, z in points]  # fmt: skip


def test_arcs_are_made_while_loading_and_then_only_moved(episodes, monkeypatch):
    """A message's arc costs a transform, not a new path: the arc nodes a run needs at once are
    made with the view, and each delivery's arc is the unit arc laid from sender to receiver,
    where the viewer used to draw it point by point."""
    import grl_snam.fog_scene

    monkeypatch.setattr(grl_snam.fog_scene, "_style", lambda *a, **k: None)
    timelines = [
        Timeline("coverage", e["record"]["spec"], arm).ingest(e["live"])
        for arm, e in episodes["arms"].items()
    ]
    host = _SceneHost()
    view = coph.View(host, "coverage", timelines)
    made = {n for kind, n in host.work if kind == "path" and "arc_" in n}
    assert made  # the run sends coverage messages
    host.work.clear()
    end, t, shown = max(tl.duration for tl in timelines), 0.0, 0
    while t <= end:
        view.draw(t, _Camera())
        assert not [n for kind, n in host.work if kind == "path" and "arc_" in n], t
        host.work.clear()
        for k, tl in enumerate(timelines):
            slots = view.arc_slots.get(("carc", k), {})
            recent = tl.coverage_between(t - coph.ARC_SECONDS, t)[-coph.ARCS :]
            assert sorted(slots.values()) == sorted((d[3], d[0]) for d in recent), (t, k)
            for j, (identity, when) in slots.items():
                d = next(d for d in recent if (d[3], d[0]) == (identity, when))
                a, b = d[5], tl.state(d[2], when).q
                want = _arc_points(a, b, 0.2, 0.2 + 0.06 * math.dist(a, b), view.offsets[k])
                got = _placed(host.nodes[f"carc_{k}_{j}"].where, coph.UNIT_ARC)
                assert np.allclose(got, want, atol=1e-5), (t, k, j)
                shown += 1
        t += 1.0 / coph.FPS
    assert shown


def test_most_at_once_counts_the_busiest_window():
    assert coph._most_at_once([], 2.5, 12) == 0
    assert coph._most_at_once([0.0, 1.0, 2.0, 2.5, 3.0], 2.5, 12) == 4  # (0.5, 3.0] holds 4
    assert coph._most_at_once([0.0, 1.0, 2.4], 2.5, 12) == 3
    assert coph._most_at_once([float(i) / 10 for i in range(100)], 2.5, 12) == 12  # capped


def test_the_floor_repaints_only_changed_cells_to_the_same_pixels(episodes):
    """coverage_image keeps its last image and repaints the cells whose coverage changed: the
    same pixels as coverage_base, forward, back (a seek) and under another heat map."""
    run = runfile.read(episodes["path"])
    tl, floor = run.timelines()[-1], run.floors()[-1]
    rng = np.random.default_rng(3)
    n = len(tl.covered(0.0)[0])
    for field in (None, tl.risk_at(floor.points, tl.duration)):
        ts = list(np.linspace(0.0, tl.duration, 40)) + list(np.linspace(tl.duration, 0.0, 7))
        for cov in [tl.covered(t) for t in ts] + [
            (rng.random(n) < 0.5, rng.random(n) < 0.3) for _ in range(10)
        ]:
            got = floor.coverage_image(cov, field)
            assert np.array_equal(got, floor.coverage_base(cov, field))
    with pytest.raises(ValueError):
        got[0, 0, 0] = 0  # the held image is the floor's own


def test_another_heat_map_repaints_only_where_it_differs_to_the_same_pixels(episodes):
    """A spill comes or is cleaned: coverage_image repaints the window where the new field's heat
    map differs from the last one's, to the same pixels as coverage_base, in the run's order,
    back (a seek) and with the coverage changing in the same call."""
    run = runfile.read(episodes["path"])
    tl, floor = run.timelines()[-1], run.floors()[-1]
    times = sorted({0.0} | {float(s[k]) for s in tl.spills.values() for k in ("time", "cleaned")
                            if s.get(k) is not None})  # fmt: skip
    fields = {}
    for t in times:  # one field per set of spills out, as the viewer keeps them
        fields.setdefault(tuple(s["id"] for s in tl.spills_at(t)[0]), tl.risk_at(floor.points, t))
    assert len(fields) >= 3
    order = list(fields.values())
    for k, field in enumerate(order + order[::-1]):
        cov = tl.covered(times[min(k, len(times) - 1)])
        got = floor.coverage_image(cov, field)
        assert np.array_equal(got, floor.coverage_base(cov, field))
    a, b = order[0], order[1]
    window = coph_timeline._differ(floor.heat_layer(a), floor.heat_layer(b))
    r0, r1, c0, c1 = window
    assert (r1 - r0) * (c1 - c0) < floor.h * floor.w  # a patch about the spill, not the floor
    assert coph_timeline._differ(floor.heat_layer(a), floor.heat_layer(a)) is None


class _StateHost:
    """A Host's state as ``set`` and ``set_table`` leave it, and how often each was called."""

    def __init__(self):
        self.state, self.calls = {}, []

    def set(self, key, value):
        self.calls.append(("set", key))
        self.state[key] = str(value)

    def set_table(self, key, rows):
        self.calls.append(("set_table", key))
        for k in [k for k in self.state if k == key or k.startswith(f"{key}.")]:
            del self.state[k]
        self.state[key] = str(len(rows))
        for i, row in enumerate(rows):
            for column, value in row.items():
                self.state[f"{key}.{i}.{column}"] = str(value)


def test_said_gives_the_host_only_what_changed(episodes):
    """The readouts and the Robots table, handed over through :class:`coph.Said`, leave the
    host's state as handing all of them over each frame does, with far fewer calls."""
    timelines = runfile.read(episodes["path"]).timelines()
    source = SimpleNamespace(timelines=timelines, finished=True, origin="replay")
    every, said_host = _StateHost(), _StateHost()
    said = coph.Said(said_host)
    end = max(tl.duration for tl in timelines)
    for t in np.linspace(0.0, end, 200):
        coph.publish(every, "coverage", source, float(t), SEED, "severe")
        coph.publish(said, "coverage", source, float(t), SEED, "severe")
        assert said_host.state == every.state, t
    assert len(said_host.calls) < len(every.calls) / 4
    rows = coph.robot_rows(timelines, end)
    said.set_table("robots", rows[:2])  # fewer rows: the whole table again
    every.set_table("robots", rows[:2])
    assert said_host.state == every.state
