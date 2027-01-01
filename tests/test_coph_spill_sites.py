"""Demo 2c with spills that recur (grl_snam.coph.spill_sites): the leak sites and the spills drawn
at them, what a robot's route field remembers of them, the coverage layer's use of what it carries
(the cleaner's looks, the avoider's early runs), and the series' own run, resume and report.

The drawing, memory and planner tests need numpy only; the episodes need torch, not pycvc_gl.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from grl_snam.coph import coverage_demo as C
from grl_snam.coph import floor as F

SEED = 84000


def test_sites_are_drawn_apart_and_spills_recur_at_them():
    nodes = F.layout("open")["nodes"]
    sites = C.draw_sites(SEED, nodes)
    assert sites == C.draw_sites(SEED, nodes) and sites != C.draw_sites(SEED + 100, nodes)
    assert len(sites) == C.SITE_COUNT
    for i, a in enumerate(sites):
        assert min(math.dist(a, s) for s in C.STARTS) >= C.SPILL_CLEARANCE[0]
        assert all(math.dist(a, b) >= C.SPILL_CLEARANCE[1] for b in sites[i + 1 :])
    for seed in range(SEED + 1, SEED + 6):
        spills = C.draw_recurring(seed, sites)
        # the same times as demo 2c's own spills for the seed; places at three of the sites
        assert [s["time"] for s in spills] == [s["time"] for s in C.draw_spills(seed, nodes)]
        assert len({s["site"] for s in spills}) == C.SPILL_COUNT
        for s in spills:
            x, y = sites[s["site"]]
            assert abs(s["x"] - x) <= C.SPILL_JITTER and abs(s["y"] - y) <= C.SPILL_JITTER


def test_a_spec_with_sites_differs_only_in_its_spills():
    plain = C.specification(SEED + 1, 30)
    sites = C.draw_sites(SEED)
    recurring = C.specification(SEED + 1, 30, sites=sites)
    assert "sites" not in plain and recurring["sites"] == sites
    assert recurring["spills"] == C.draw_recurring(SEED + 1, sites)
    for key in ("sites", "spills"):
        recurring.pop(key), plain.pop(key, None)
    assert recurring == plain


def test_the_field_remembers_one_place_per_spill():
    cells = {}
    # two spills' wet cells, the first's spread 1.1 m (a cleaned spill's field reads it so)
    for k, (x, y, v) in enumerate(
        [(5.0, 1.0, 1.2), (5.6, 0.8, 0.5), (4.5, 1.0, 0.6), (2.0, 4.0, 0.9), (2.2, 4.1, 0.4)]
    ):
        cells[(k, 0)] = [x, y, v, 10.0 + k]
    peaks = C.field_sites(cells)
    assert [p[:3] for p in peaks] == [[5.0, 1.0, 1.2], [2.0, 4.0, 0.9]]
    assert [p[3] for p in peaks] == [10.0, 13.0]  # each group's first wet time
    memory = C.remember_sites([[5.1, 0.9, 2.0, 30.0], [0.0, 5.0, 1.0, 40.0]], peaks)
    assert memory == [[5.0, 1.0, 3.0, 10.0], [0.0, 5.0, 1.0, 40.0], [2.0, 4.0, 1.0, 13.0]]


class _Agent:
    def __init__(self, cells):
        self.local_cells = cells


def test_wet_cells_keeps_what_the_field_once_held_wet():
    seen = {}
    C.wet_cells(
        _Agent({(1, 1): (5.0, (1.0, 1.0, 0.8, 0, 0)), (2, 2): (5.0, (2.0, 2.0, 0.1, 0, 0))}),
        seen,
        5.0,
    )
    assert seen == {(1, 1): [1.0, 1.0, 0.8, 5.0]}
    C.wet_cells(_Agent({(1, 1): (9.0, (1.0, 1.0, 0.02, 0, 0))}), seen, 9.0)  # cleaned: still kept
    C.wet_cells(_Agent({(1, 1): (12.0, (1.05, 1.0, 1.1, 0, 0))}), seen, 12.0)
    assert seen == {(1, 1): [1.05, 1.0, 1.1, 5.0]}


def _planner(agent):
    spec = C.specification(SEED + 1, 30, sites=C.draw_sites(SEED))
    return spec, C.Planner(spec, agent, "layer")


def test_the_cleaner_looks_at_remembered_sites_until_it_has_found_as_many_spills():
    spec, p = _planner(C.CLEANER)
    assert p.due(30.0) == [] and not p.watching(30.0)  # nothing carried: as before
    p.set_sites([[*s, 1.0, 60.0] for s in spec["sites"]], expected=2)
    nodes = list(p.sites)
    assert len(nodes) == C.SITE_COUNT and p.watching(30.0) and p.spills_by == 60.0
    assert p.due(C.WATCH - 1) == [] and p.due(C.WATCH) == nodes
    p.cleaned[nodes[0]] = 25.0  # seen dry at 25 s: due again at 45 s
    assert nodes[0] not in p.due(44.0) and nodes[0] in p.due(45.0)
    p._wet(nodes[1], 30.0, 1.0, "sensed")  # wet: a spill to clean, not a look
    assert nodes[1] not in p.due(60.0)
    near = p.neighbours[nodes[1]][0]  # a node beside it, read wet half a metre off: the same spill
    p._wet(near, 30.5, 1.0, "sensed", at=p.nodes[nodes[1]] + [0.5, 0.0])
    assert len(p.found) == 1 and p.watching(31.0)
    p._wet(nodes[2], 31.0, 1.0, "sensed")
    assert len(p.found) == 2 and not p.watching(31.0) and p.due(50.0) == []


def test_once_spills_came_by_each_site_takes_one_more_look():
    """Spills came by the latest time a remembered site was first seen wet. Past it, a site last
    seen dry before then is due at once, and one seen dry since is never due again, even with
    spills it expected still unfound."""
    spec, p = _planner(C.CLEANER)
    p.set_sites([[*s, 1.0, t] for s, t in zip(spec["sites"], (12.0, 30.0, 25.0, 18.0))], 3)
    nodes = list(p.sites)
    assert p.spills_by == 30.0 and p.due(29.0) == nodes  # 29 s since the start: WATCH passed
    p.cleaned[nodes[0]], p.cleaned[nodes[1]] = 29.0, 30.0
    assert p.due(29.5) == nodes[2:]  # nodes[0] seen dry 0.5 s ago
    assert p.due(30.0) == [nodes[0], *nodes[2:]]  # past 30 s: nodes[0] may have had one since
    for n in nodes:
        p.cleaned[n] = 31.0
    assert p.watching(500.0) and p.due(500.0) == []


def test_only_the_cleaner_looks():
    spec, p = _planner(1 - C.CLEANER)
    p.set_sites([[*s, 1.0, 60.0] for s in spec["sites"]], expected=3)
    assert p.watching(30.0) and p.due(30.0) == []


def test_with_pull_the_cleaner_starts_runs_toward_the_site_longest_unseen():
    """``watch="pull"``: a new coverage run starts toward the site due a look that the cleaner
    has not seen dry for longest. ``"after"`` (spill_sites' first rule) never pulls, nor does the
    avoider, and a site it cannot reach is not pulled toward."""
    spec, p = _planner(C.CLEANER)
    p.set_sites([[*s, 1.0, 60.0] for s in spec["sites"]], expected=3)
    nodes = list(p.sites)
    dist = np.zeros(len(p.nodes))
    assert p.watch == "after" and p.pull_site(30.0, dist) is None
    p.watch = "pull"
    assert p.pull_site(C.WATCH - 1, dist) is None  # none due yet
    p.cleaned[nodes[0]], p.cleaned[nodes[1]], p.cleaned[nodes[3]] = 5.0, 2.0, 9.0
    assert p.pull_site(30.0, dist) == nodes[2]  # never seen dry
    p.cleaned[nodes[2]] = 12.0
    assert p.pull_site(30.0, dist) == nodes[1]  # seen dry at 2 s, the longest ago
    dist[nodes[1]] = np.inf
    assert p.pull_site(30.0, dist) == nodes[0]
    _, a = _planner(1 - C.CLEANER)
    a.set_sites([[*s, 1.0, 60.0] for s in spec["sites"]], expected=3)
    a.watch = "pull"
    assert a.pull_site(30.0, np.zeros(len(a.nodes))) is None


def test_the_watch_mode_is_carried_in_with_the_sites():
    from grl_snam.coph import spill_sites as S

    p = S.plan(1, 1)[0]
    sites = S.sites_of(p)
    spec = C.specification(p["seeds"][0], 30, "open", sites)
    planners = [C.Planner(spec, a, "layer") for a in (0, 1)]
    state = S.oracle_state(p, sites)
    out = C.carry_in(dict(kinds=["sites"], state=state), spec, [None, None], planners)
    assert out["watch"] == "after" and out["avoider_early"] is True
    assert [q.watch for q in planners] == ["after", "after"]
    carry = dict(kinds=["sites"], state=state, watch="pull", avoider_early=False)
    out = C.carry_in(carry, spec, [None, None], planners)
    assert out["watch"] == "pull" and [q.watch for q in planners] == ["pull", "pull"]
    assert [q.avoider_early for q in planners] == [False, False]
    with pytest.raises(ValueError, match="no watch mode"):
        C.carry_in(dict(carry, watch="sometimes"), spec, [None, None], planners)


def test_on_a_floor_ladder_the_sites_are_on_every_floor_and_carry_between_them():
    from grl_snam.coph import spill_sites as S
    from grl_snam.coph.floor import LADDER, layout

    p = S.plan(2, 99, floors=LADDER)[1]
    assert len(p["seeds"]) == len(LADDER) and [S.floor_of(p, k) for k in range(5)] == list(LADDER)
    sites = S.sites_of(p)
    for f in LADDER:
        have = {tuple(n) for n in layout(f)["nodes"]}
        assert all(tuple(s) in have for s in sites), f
    state = S.oracle_state(p, sites, 0)  # remembered on the open floor
    spec = C.specification(p["seeds"][3], 30, LADDER[3], sites)  # taken into rooms
    planners = [C.Planner(spec, a, "layer") for a in (0, 1)]
    out = C.carry_in(dict(kinds=["sites"], state=state), spec, [None, None], planners)
    assert out["applied"] == ["sites"] and out["sites_from"] == LADDER[0]
    nodes = [tuple(n) for n in np.asarray(spec["network_nodes"], float)]
    assert sorted(tuple(nodes[n]) for n in planners[0].sites) == sorted(map(tuple, sites))
    assert S.plan(1, 3)[0]["floors"] == ["open"] * 3  # one floor: every episode on it


# ── episodes ───────────────────────────────────────────────────────────────────────────────────


def test_an_episode_carries_the_sites_its_field_held_wet():
    pytest.importorskip("torch")
    from grl_snam.coph import spill_sites as S

    p = S.plan(1, 1)[0]
    sites = S.sites_of(p)
    spec = C.specification(p["seeds"][0], 40, "open", sites)
    told = C.execute(spec, "coverage", carry=dict(kinds=["sites"], state=S.oracle_state(p, sites)))
    assert told["carried"]["applied"] == ["sites"] and told["carried"]["sites"] == [4, 4]
    for r in told["carry"]["robots"]:
        # nothing wet yet (the first spill comes at 8 s): the told sites carry on as they were
        assert r["sites"] == [[x, y, 1.0, 60.0] for x, y in sites] and r["expected"] == 3
        assert r["sites_found"] == []
    fresh = C.execute(spec, "coverage", carry=dict(kinds=[], state=None))
    assert fresh["carried"]["applied"] == [] and fresh["checks"] == [0, 0]
    assert all(r["sites"] == [] and r["expected"] is None for r in fresh["carry"]["robots"])
    assert fresh["metrics"]["checks"] == [0, 0]


def test_a_series_runs_resumes_and_reports(tmp_path):
    pytest.importorskip("torch")
    from grl_snam.coph import spill_sites as S

    argv = [
        "--out", str(tmp_path), "--series", "1", "--episodes", "2", "--steps", "20",
        "--workers", "3",
    ]  # fmt: skip
    result = S.main(argv)
    p = S.plan(1, 2)[0]
    seeds = p["seeds"]
    root = tmp_path / "recurring" / "s00"
    assert (root / "fresh" / f"01_{seeds[0]}.json.gz").exists()
    assert not (root / "sites" / f"01_{seeds[0]}.json.gz").exists()  # fresh's first episode
    for arm in ("fresh", "sites", "frozen", "oracle"):
        assert (root / arm / f"02_{seeds[1]}.json.gz").exists()
    for arm in ("frozen", "oracle"):
        assert (root / arm / f"01_{seeds[0]}.json.gz").exists()
    assert not (tmp_path / "fresh" / "s00" / "oracle").exists()
    metrics = json.loads((root / "sites" / f"02_{seeds[1]}.metrics.json").read_text("utf-8"))
    assert metrics["carried"]["applied"] == ["sites"]
    assert metrics["series"]["sites"] == S.sites_of(p)
    oracle = json.loads((root / "oracle" / f"01_{seeds[0]}.metrics.json").read_text("utf-8"))
    assert oracle["carried"]["sites"] == [4, 4]
    assert set(result["scenes"]) == {"recurring", "fresh"}
    assert set(result["scenes"]["recurring"]["paired"]) == {"sites", "frozen", "oracle"}
    assert set(result["scenes"]["fresh"]["paired"]) == {"sites"}
    assert result["scenes"]["recurring"]["curves"]["fresh"]["done"][0]["n"] == 1
    # 20 steps: every episode runs out of time, so every pair is left out of task time, and said.
    assert result["scenes"]["recurring"]["left_out"] == {"sites": 1, "frozen": 1, "oracle": 1}
    text = (tmp_path / "SITES.md").read_text(encoding="utf-8")
    assert "| oracle - fresh |" in text and "## fresh spills" in text
    assert "are left out: sites 1, frozen 1, oracle 1." in text
    assert (tmp_path / "curves" / "recurring_task_time.svg").read_text().startswith("<svg")
    for m in tmp_path.rglob("*.metrics.json"):
        for kind in (".json.gz", ".carry.json"):
            assert m.with_name(m.name.replace(".metrics.json", kind)).exists()
    assert not list(tmp_path.rglob("*.part"))
    first = root / "fresh" / f"01_{seeds[0]}.json.gz"
    stamp = first.stat().st_mtime_ns
    S.main(argv)  # resumed: nothing left to run
    assert first.stat().st_mtime_ns == stamp


def test_decoy_starts_from_the_next_series_memory(tmp_path):
    pytest.importorskip("torch")
    from grl_snam.coph import spill_sites as S

    arms = ["fresh", "sites", "decoy"]
    plans = S.plan(3, 3, arms=arms)
    # Episode 1 is fresh's; each later one starts where the next series' sites arm does.
    assert ("recurring", 0, "decoy", 0) not in set(S._keys(plans, ["recurring"]))
    assert S._previous(plans, ("recurring", 0, "decoy", 1)) == ("recurring", 1, "fresh", 0)
    assert S._previous(plans, ("recurring", 2, "decoy", 2)) == ("recurring", 0, "sites", 1)
    assert S._previous(plans, ("recurring", 2, "sites", 2)) == ("recurring", 2, "sites", 1)
    assert S.scene_arms(plans, "fresh") == ("fresh", "sites")  # the spills there have no sites
    assert "decoy" not in S.plan(1, 2)[0]["arms"]  # asked for, not run by default
    for series, chosen in ((1, arms), (2, ["fresh", "decoy"])):
        with pytest.raises(ValueError, match="another series' sites"):
            S.plan(series, 2, arms=chosen)

    plans = S.plan(2, 2, arms=arms)
    seeds = [p["seeds"] for p in plans]
    for s in range(2):  # a first episode's memory each, without running one
        first = S.episode_path(tmp_path, "recurring", s, "fresh", 0, seeds[s][0])
        first.parent.mkdir(parents=True)
        robots = [dict(sites=[[1.0 + s, 2.0, 1.0, 20.0 + s]], expected=3 + s)] * 2
        state = dict(floor="open", robots=robots)
        S.CS._side(first, "carry").write_text(json.dumps(state), encoding="utf-8")
    key = ("recurring", 0, "decoy", 1)
    _, bs, barm, bk = S._previous(plans, key)
    previous = str(S.episode_path(tmp_path, "recurring", bs, barm, bk, seeds[bs][bk]))
    line = S._job((str(tmp_path), *key, plans[0], 20, previous, None))
    assert line["arm"] == "decoy" and line["seed"] == seeds[0][1]  # its own series' episode
    path = S.episode_path(tmp_path, "recurring", 0, "decoy", 1, seeds[0][1])
    m = json.loads(S.CS._side(path, "metrics").read_text("utf-8"))
    assert m["carried"]["applied"] == ["sites"] and m["carried"]["expected"] == [4, 4]  # series 1's
    assert m["true_sites"] == S.sites_of(plans[0])  # the spills come at its own


def test_workers_get_one_blas_thread_unless_told(monkeypatch):
    import os

    from grl_snam.coph import coverage_demo as C

    for told, got in ((None, "1"), ("4", "4")):
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", told or "")  # restored after, set or not
        if told is None:
            monkeypatch.delenv("OPENBLAS_NUM_THREADS")
        with C.worker_pool(1) as pool:
            assert pool.submit(os.getenv, "OPENBLAS_NUM_THREADS").result() == got


def test_a_ladder_series_carries_the_sites_up_the_floors_by_the_pilots_rule(tmp_path):
    pytest.importorskip("torch")
    from grl_snam.coph import spill_sites as S

    argv = [
        "--out", str(tmp_path), "--series", "1", "--floors", "open", "island", "--steps", "20",
        "--workers", "3", "--scenes", "recurring", "--arms", "fresh", "sites", "oracle",
    ]  # fmt: skip
    result = S.main(argv)
    p = S.plan(1, 0, floors=["open", "island"], arms=["fresh", "sites", "oracle"])[0]
    root = tmp_path / "recurring" / "s00"
    assert not (root / "frozen").exists()
    sites = json.loads((root / "sites" / f"02_{p['seeds'][1]}.metrics.json").read_text("utf-8"))
    assert sites["series"]["floor"] == "island" and sites["carried"]["applied"] == ["sites"]
    assert sites["carried"]["sites_from"] == "open"
    assert sites["carried"]["watch"] == "pull" and sites["carried"]["avoider_early"] is False
    oracle = json.loads((root / "oracle" / f"02_{p['seeds'][1]}.metrics.json").read_text("utf-8"))
    assert oracle["carried"]["sites"] == [4, 4] and "sites_from" not in oracle["carried"]
    assert result["floors"] == ["open", "island"] and result["watch"] == "pull"
    assert set(result["scenes"]["recurring"]["paired"]) == {"sites", "oracle"}
    assert "one per floor, in the order open, island" in (tmp_path / "SITES.md").read_text("utf-8")
    with pytest.raises(ValueError, match="include fresh"):
        S.plan(1, 2, arms=["sites"])


def test_the_cli_walks_a_ladder_with_the_arms_and_rule_given(tmp_path):
    pytest.importorskip("torch")
    from click.testing import CliRunner

    from grl_snam.cli import main

    r = CliRunner().invoke(main, [
        "coph", "spill-sites", "--out", str(tmp_path), "--series", "1", "--steps", "20",
        "--scenes", "recurring", "--arms", "fresh,sites", "--floors", "open,island",
        "--workers", "2",
    ])  # fmt: skip
    assert r.exit_code == 0, r.output
    result = json.loads((tmp_path / "sites.json").read_text("utf-8"))
    assert result["floors"] == ["open", "island"] and set(result["arms"]) == {"fresh", "sites"}
    assert result["watch"] == "pull" and result["avoider_early"] is False
