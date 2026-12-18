"""Demo 2c's episode series (grl_snam.coph.coverage_series): what an episode hands the next
(coverage_demo's ``carry_out`` and ``carry_in``), each kind of it, and the series' own run, resume
and report.

The division-of-labour tests need numpy only; the episodes need torch, not pycvc_gl.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from grl_snam.coph import coverage_demo as C
from grl_snam.coph import floor as F

SEED = 82000


def _quiet(record):
    """A record without its wall-clock timings, as JSON."""
    r = {k: v for k, v in record.items() if k not in ("wall_seconds", "carry", "carried")}
    r = json.loads(json.dumps(r, default=str))
    for ups in r["updates"]:
        for u in ups:
            u["diagnostic"].pop("wall_seconds", None)
    return json.dumps(r, sort_keys=True)


@pytest.fixture(scope="module")
def runs():
    pytest.importorskip("torch")
    spec = C.specification(SEED, 40, "rooms")
    plain = C.execute(spec, "coverage")
    carrying = C.execute(spec, "coverage", carry=dict(kinds=[], state=None))
    return plain, carrying


# ── an episode with nothing carried ────────────────────────────────────────────────────────────


def test_an_episode_carrying_nothing_is_as_it_was(runs):
    plain, carrying = runs
    assert "carry" not in plain and "carried" not in plain
    assert _quiet(plain) == _quiet(carrying)
    assert carrying["carried"] == dict(kinds=[], applied=[], source_floor=None)


def test_what_an_episode_hands_on(runs):
    _, carrying = runs
    c = carrying["carry"]
    assert c["floor"] == "rooms" and c["end"] == pytest.approx(carrying["metrics"]["end"])
    for robot, ups in zip(c["robots"], carrying["updates"]):
        assert robot["policy"] == pytest.approx(ups[-1]["diagnostic"]["policy"])
        assert robot["damping"] == pytest.approx(ups[-1]["diagnostic"]["damping"])
        assert robot["cells"], "a robot that updated has route-field cells"
        assert all(cell[2] <= 0.0 for cell in robot["cells"])  # times before this episode's end
        assert all(len(cell) == 8 for cell in robot["cells"])  # key (2), time, anchor (x y v gx gy)
    own, other = map(set, map(lambda s: map(tuple, s), c["shares"]))
    assert own and other and not own & other
    first = np.array([[math.inf if v is None else v for v in f] for f in carrying["first_cover"]])
    touched = np.isfinite(first).any(axis=0)[F.block_cells(carrying["spec"])].any(axis=1)
    nodes = carrying["spec"]["network_nodes"]
    assert own | other == {
        (round(nodes[k][0]), round(nodes[k][1])) for k in np.flatnonzero(touched)
    }


# ── each kind carried in ───────────────────────────────────────────────────────────────────────


def _state(**robot):
    base = dict(policy=[1.0, 2.0], damping=0.6, cells=[])
    return dict(floor="rooms", end=100.0, robots=[dict(base, **robot)] * 2, shares=[[], []])


def _team(floor="rooms"):
    spec = C.specification(SEED, 40, floor)
    cfg = C.configuration(40)
    agents = [
        C.learner(spec, i, cfg, np.array(spec["initials"][i], float), C.communication())
        for i in range(2)
    ]
    planners = [C.Planner(spec, i, "layer") for i in range(2)]
    return spec, agents, planners


def test_the_controller_carries_in():
    pytest.importorskip("torch")
    spec, agents, planners = _team()
    out = C.carry_in(
        dict(kinds=["controller"], state=_state(policy=[1.25, 2.5], damping=0.85)),
        spec,
        agents,
        planners,
    )
    assert out["applied"] == ["controller"]
    for a in agents:
        assert a.policy.tolist() == [1.25, 2.5] and a.damping == 0.85
        assert not a.local_cells
    assert planners[0].prior_other == ()


def test_the_field_carries_onto_its_own_floor_only_and_gives_way_to_fresh_evidence():
    pytest.importorskip("torch")
    cell = [10, 5, -12.0, 2.0, 1.0, 0.8, 0.0, 0.0]
    spec, agents, planners = _team("rooms")
    out = C.carry_in(dict(kinds=["field"], state=_state(cells=[cell])), spec, agents, planners)
    assert out["applied"] == ["field"] and out["field_cells"] == [1, 1]
    for a in agents:
        assert a.local_cells == {(10, 5): (-12.0, (2.0, 1.0, 0.8, 0.0, 0.0))}
        assert (2.0, 1.0, 0.8, 0.0, 0.0) in [tuple(x) for x in a.navigation["terrain_anchors"]]
    # The learner keeps its newest 256 cells: a carried cell is older than any of its own.
    a = agents[0]
    for k in range(300):
        a.local_cells[(k, 99)] = (float(k), (0.0, 0.0, 0.0, 0.0, 0.0))
        while len(a.local_cells) > 256:
            del a.local_cells[min(a.local_cells, key=lambda key: a.local_cells[key][0])]
    assert (10, 5) not in a.local_cells
    spec, agents, planners = _team("aisles")
    out = C.carry_in(dict(kinds=["field"], state=_state(cells=[cell])), spec, agents, planners)
    assert out["applied"] == [] and out["field_dropped"] == "another floor"
    assert all(not a.local_cells for a in agents)


def test_an_unknown_kind_is_refused():
    pytest.importorskip("torch")
    spec, agents, planners = _team()
    with pytest.raises(ValueError, match="no carry kind"):
        C.carry_in(dict(kinds=["policy"], state=_state()), spec, agents, planners)


# ── the division of labour ─────────────────────────────────────────────────────────────────────


def _planner(floor="open", agent=0):
    spec = C.specification(SEED, 40, floor)
    return spec, C.Planner(spec, agent, "layer")


def test_the_layer_leaves_the_others_share_until_its_own_is_done():
    spec, p = _planner()
    own = [(c, r) for c in range(4) for r in range(6)]
    other = [(c, r) for c in range(4, 8) for r in range(6)]
    assert p.candidates().all()
    p.set_prior(own, other)
    ok = p.candidates()
    assert all(ok[p.index[q]] for q in own) and not any(ok[p.index[q]] for q in other)
    assert p.candidates(claims=False).all()  # vtask keeps no claims and no shares
    # Its own share covered: the other's is open to it again.
    centres = F.grid(spec)
    for q in own:
        p.visits[F.block_cells(spec)[p.index[q]]] = 1.0
    ok = p.candidates()
    assert not any(ok[p.index[q]] for q in own) and all(ok[p.index[q]] for q in other)
    assert len(centres) == 192


def test_a_share_drops_the_blocks_a_floor_does_not_have():
    _, p = _planner("island")
    hole = [tuple(map(int, b)) for b in F.layout("island")["blocked"]]
    p.set_prior([(0, 0), *hole], [(7, 5)])
    assert p.prior_own == (p.index[(0, 0)],) and p.prior_other == (p.index[(7, 5)],)


def test_who_covered_a_block_first_owns_it():
    spec = C.specification(SEED, 40, "open")
    blocks = F.block_cells(spec)
    first = np.full((2, len(F.grid(spec))), np.inf)
    first[0, blocks[0]] = 1.0  # robot 0 alone covered block (0, 0)
    first[1, blocks[0][:1]] = 0.5  # robot 1 came first to one of its cells
    first[1, blocks[47]] = 2.0  # robot 1 covered block (7, 5)
    first[0, blocks[47][:2]] = 3.0
    shares = C.carry_out(spec, [], first, 10.0)["shares"]
    assert shares == [[[0, 0]], [[7, 5]]]


# ── the series ─────────────────────────────────────────────────────────────────────────────────


def test_a_series_runs_resumes_and_reports(tmp_path):
    pytest.importorskip("torch")
    from grl_snam.coph import coverage_series as S

    argv = [
        "--out", str(tmp_path), "--floors", "island", "--episodes", "2", "--series", "1",
        "--arms", "controller", "prior", "--steps", "20", "--workers", "2",
    ]  # fmt: skip
    result = S.main(argv)
    first = tmp_path / "s00" / "fresh" / f"01_island_{S.FIRST_SEED}.json.gz"
    later = {a: tmp_path / "s00" / a / f"02_island_{S.FIRST_SEED + 1}.json.gz" for a in S.ARMS}
    assert first.exists() and later["fresh"].exists() and later["controller"].exists()
    assert later["prior"].exists() and not later["field"].exists()
    carried = json.loads(
        later["controller"]
        .with_name(later["controller"].name.replace(".json.gz", ".metrics.json"))
        .read_text(encoding="utf-8")
    )["carried"]
    assert carried["applied"] == ["controller"] and carried["source_floor"] == "island"
    assert result["arms"] == dict(fresh=[], controller=["controller"], prior=["prior"])
    assert result["curves"]["fresh"]["done"][0]["n"] == 1
    assert set(result["paired"]) == {"controller", "prior"}
    text = (tmp_path / "SERIES.md").read_text(encoding="utf-8")
    assert "| controller - fresh |" in text and "## What was carried" in text
    assert (tmp_path / "curves" / "time_to_cover.svg").read_text().startswith("<svg")
    # An episode counted done (its metrics) is whole: its record and its carry are there too.
    for metrics in tmp_path.rglob("*.metrics.json"):
        for kind in (".json.gz", ".carry.json"):
            assert metrics.with_name(metrics.name.replace(".metrics.json", kind)).exists()
    assert not list(tmp_path.rglob("*.part"))
    stamp = first.stat().st_mtime_ns
    S.main(argv)  # resumed: nothing left to run
    assert first.stat().st_mtime_ns == stamp
    # An episode whose metrics were never written runs again, from the same carry.
    before = later["prior"].stat().st_mtime_ns
    later["prior"].with_name(later["prior"].name.replace(".json.gz", ".metrics.json")).unlink()
    S.main(argv)
    assert first.stat().st_mtime_ns == stamp and later["prior"].stat().st_mtime_ns > before
