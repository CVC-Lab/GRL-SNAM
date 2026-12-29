"""Demo 2c with spills that recur in the CoPH viewer (grl_snam.ariadne.coph's ``sites``): one
spill-sites series' episode 5 twice, remembering nothing and from the sites learned before it,
baked into a run file with the sites each robot started from, and its walkthrough.

The episodes need torch, not pycvc_gl. They are 40 steps, so they end at the horizon unfinished;
the run file, the replay and the walkthrough read them all the same.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("torch")

from grl_snam.ariadne import coph  # noqa: E402
from grl_snam.coph import coverage_series as CS  # noqa: E402
from grl_snam.coph import runfile  # noqa: E402
from grl_snam.coph import spill_sites as SS  # noqa: E402

STEPS = 40


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    root = tmp_path_factory.mktemp("coph-sites")
    path = coph.bake(root / "sites.coph.npz", coph.SITES, coph.SITES_ARMS, coph.SITES_SEED, STEPS,
                     None, root)  # fmt: skip
    return dict(root=root, path=path)


def test_the_demo_is_the_published_runs_series_and_episode():
    p = SS.plan(coph.SITES_SERIES + 1, coph.SITES_EPISODE)[coph.SITES_SERIES]
    assert p["seeds"][coph.SITES_EPISODE - 1] == coph.SITES_SEED
    assert p["watch"] == "pull" and p["avoider_early"] is False
    # the cleaner's remembered sites are each near one of the series' leak sites
    truth = SS.sites_of(p)
    for x, y, *_ in coph.SITES_CARRY["robots"][0]["sites"]:
        assert min(math.dist((x, y), s) for s in truth) < 0.7
    assert coph.base(coph.SITES) == "coverage" and coph.SITES in coph.DEMO_NAMES


def test_both_episodes_are_computed_in_spill_sites_layout(baked):
    fresh, sites = coph.sites_paths(baked["root"])
    for path, arm in ((fresh, "fresh"), (sites, "sites")):
        m = json.loads(CS._side(path, "metrics").read_text("utf-8"))
        assert m["seed"] == coph.SITES_SEED and m["series"]["arm"] == arm
        assert m["series"]["episode"] == coph.SITES_EPISODE
    carried = [json.loads(CS._side(p, "metrics").read_text("utf-8"))["carried"]
               for p in (fresh, sites)]  # fmt: skip
    assert carried[0]["applied"] == [] and carried[1]["applied"] == ["sites"]
    assert carried[1]["sites"] == [4, 6] and carried[1]["watch"] == "pull"


def test_the_run_file_holds_both_episodes_and_the_sites_each_started_from(baked):
    run = runfile.read(baked["path"])
    assert run.demo == "coverage" and run.seed == coph.SITES_SEED and run.scene is None
    assert tuple(a.arm for a in run.arms) == coph.SITES_ARMS
    fresh, remembered = (a.carried for a in run.arms)
    assert [c.shape for c in fresh] == [(0, 3), (0, 3)]
    for got, robot in zip(remembered, coph.SITES_CARRY["robots"]):
        np.testing.assert_allclose(got, [s[:3] for s in robot["sites"]], rtol=1e-6, atol=1e-6)


def test_the_viewer_plays_it_as_its_own_demo(baked):
    src = coph.Source.from_runfile(baked["path"], coph.SITES)
    assert [tl.label for tl in src.timelines] == ["remembering nothing", "remembering the sites"]
    assert len(src.carried[1][0]) == 4
    with pytest.raises(ValueError, match="crossing"):
        coph.Source.from_runfile(baked["path"], "crossing")
    with pytest.raises(ValueError, match="hazard"):
        coph.Source.from_runfile(baked["path"], coph.EPISODES)
    replayed = coph.Source.sites(baked["root"])
    assert [tl.arm for tl in replayed.timelines] == list(coph.SITES_ARMS)
    assert not replayed.live_running and replayed.done == set(coph.SITES_ARMS)


def test_a_whole_run_supplies_its_own_carry(tmp_path):
    assert coph.sites_state(tmp_path) is coph.SITES_CARRY
    k = coph.SITES_EPISODE - 2
    p = SS.plan(coph.SITES_SERIES + 1, coph.SITES_EPISODE)[coph.SITES_SERIES]
    before = SS.episode_path(tmp_path, "recurring", coph.SITES_SERIES, "sites", k, p["seeds"][k])
    before.parent.mkdir(parents=True)
    state = dict(floor="open", robots=[dict(sites=[[1.0, 2.0, 1.0, 9.0]], expected=1),
                                       dict(sites=[], expected=None)])  # fmt: skip
    CS._side(before, "carry").write_text(json.dumps(state), "utf-8")
    assert coph.sites_state(tmp_path) == state
    carried = coph.sites_carried(tmp_path)
    assert carried[1][0].tolist() == [[1.0, 2.0, 1.0]] and carried[1][1].shape == (0, 3)


def test_the_walkthrough_tells_the_events_in_time_order(baked):
    src = coph.Source.from_runfile(baked["path"], coph.SITES)
    sites = [s[:2] for s in coph.SITES_CARRY["robots"][0]["sites"]]
    events = coph._sites_events(src.timelines, sites)
    assert [t for t, _ in events] == sorted(t for t, _ in events)
    steps = coph.tour_steps(coph.SITES, src.timelines, coph.SITES_SEED, None)
    assert all(s.caption for s in steps) and "magenta rings" in steps[0].caption
    untils = [s.until for s in steps if s.until is not None]
    assert untils == sorted(untils)
    line = coph._result_line(coph.SITES, src.timelines, coph.SITES_SEED, None)
    assert "remembering the sites" in line or "once both episodes finish" in line


def test_spill_sites_job_runs_an_episode_from_the_carry_before(tmp_path):
    """spill_sites._job reads the episode before's carry and runs it with :func:`episode`: the
    sites arm starts from what it names, fresh from nothing."""
    p = SS.plan(1, 2)[0]
    first = SS._job((str(tmp_path), "recurring", 0, "fresh", 0, p, STEPS, None, None))
    assert first["episode"] == 1
    previous = SS.episode_path(tmp_path, "recurring", 0, "fresh", 0, p["seeds"][0])
    SS._job((str(tmp_path), "recurring", 0, "sites", 1, p, STEPS, str(previous), None))
    second = SS.episode_path(tmp_path, "recurring", 0, "sites", 1, p["seeds"][1])
    m = json.loads(CS._side(second, "metrics").read_text("utf-8"))
    assert m["carried"]["applied"] == ["sites"] and m["carried"]["watch"] == "pull"
