"""The hazard demo across episodes (grl_snam.coph.hazard_series): the control scene, the route
memory that starts from carried cells, and the series' own run, resume and report.

The episodes need torch, not pycvc_gl. They are 40 steps (4.8 s, about five learner updates) with
both robots starting at once, so a test sees cells fitted and carried without a full crossing.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from grl_snam.coph import hazard_demo as H  # noqa: E402
from grl_snam.coph import hazard_series as S  # noqa: E402

STEPS = 40


def _components(record):
    return [a["components"] for a in record["agents"]]


def test_clear_is_the_crossing_without_a_hazard():
    clear, mild = S.specification(S.CLEAR, 30), H.specification("mild", S.SEED, 30)
    assert clear["patches"] == [] and clear["scene"] == S.CLEAR
    for key in ("name", "scene", "patches"):
        clear.pop(key), mild.pop(key)
    assert clear == mild
    assert S.specification("severe", 30) == H.specification("severe", S.SEED, 30)
    assert S.specification("severe", 30, stagger=0)["start_seconds"] == [0.0, 0.0]


def test_carrying_nothing_runs_the_demos_own_learner():
    """With nothing carried and neither switch, the route memory is the hazard demo's learner."""
    import functools

    from grl_snam.coph.crossing_demo import configuration
    from grl_snam.coph.maze_family import NetworkWorld
    from grl_snam.coph.staggered_demo import execute

    spec = S.specification("severe", STEPS, stagger=0)
    mine, _ = S._episode(spec, "disabled", "full", "recent", None)
    net = (tuple(map(tuple, spec["network_nodes"])), tuple(map(tuple, spec["network_edges"])))
    facs = [
        functools.partial(
            H.MODES["field"],
            network=net,
            risk_weight=spec["risk_weights"][i],
            unknown_risk=spec["unknown_risk"],
        )
        for i in range(2)
    ]

    def factory(cfg, x, goal, agent_id, communication):
        return facs[int(agent_id)](cfg, x, goal, agent_id=agent_id, communication=communication)

    theirs = execute(
        spec,
        "disabled",
        H.communication("field"),
        learner_factory=factory,
        world_factory=NetworkWorld,
        config=configuration(STEPS),
    )
    assert _components(mine) == _components(theirs)
    assert mine["trajectories"] == theirs["trajectories"]


def test_the_episode_memory_keeps_what_it_carried_and_recent_ages_it():
    spec = S.specification("severe", STEPS, stagger=0)
    _, first = S._episode(spec, "disabled", "full", "episode", None)
    assert all(first) and all(c[2] <= 0 for cells in first for c in cells)
    _, second = S._episode(spec, "disabled", "full", "episode", first)
    for before, after in zip(first, second):
        kept = {(c[0], c[1]) for c in after}
        assert {(c[0], c[1]) for c in before} <= kept  # nothing carried was evicted
    _, recent = S._episode(spec, "disabled", "full", "recent", first)
    assert all(len(cells) <= 256 for cells in recent)
    assert all(c[2] <= 0 for cells in recent for c in cells)


def test_a_frozen_learner_carries_a_flat_field_above_the_unknown_risk():
    """Frozen, the stage weights stay at their start (-1/16 each), so every cell it carries reads
    about 0.155, above the 0.02 it assumes for floor it has not seen: carried forward, that steers
    it off wherever it drove. Learning, the same floor fits the background, 0.02."""
    spec = S.specification("severe", STEPS, stagger=0)
    values = {}
    for learner in ("frozen", "full"):
        _, cells = S._episode(spec, "disabled", learner, "episode", None)
        values[learner] = [c[5] for c in cells[1]]  # [kx, ky, age, x, y, value, gx, gy]
        assert values[learner]
    frozen, full = values["frozen"], values["full"]
    assert 0.14 < min(frozen) and max(frozen) < 0.17 and max(frozen) - min(frozen) < 0.01
    assert max(full) < 0.05 < 0.14 < min(frozen)
    assert spec["unknown_risk"] == pytest.approx(0.02)


def test_a_series_runs_resumes_and_reports(tmp_path):
    runs = (("full", "episode"), ("frozen", "episode"))
    result = S.run(tmp_path, chains=("clear",), steps=STEPS, workers=2, stagger=0, runs=runs)
    eps = result["chains"]["clear"]["full-episode"]
    assert [m["episode"] for m in eps] == [1, 2, 3]
    assert eps[0]["carried_in"] is None and all(m["carried_in"] for m in eps[1:])
    assert "clear" in result["shared"]
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "## clear" in report and "frozen-episode" in report and "shared (1 episode)" in report
    assert (tmp_path / "curves" / "clear.svg").read_text(encoding="utf-8").startswith("<svg")
    stamps = {p: p.stat().st_mtime_ns for p in tmp_path.glob("chains/**/*.metrics.json")}
    again = S.run(tmp_path, chains=("clear",), steps=STEPS, workers=2, stagger=0, runs=runs)
    assert {p: p.stat().st_mtime_ns for p in stamps} == stamps  # resumed: nothing re-run
    assert json.dumps(again["chains"], sort_keys=True) == json.dumps(
        result["chains"], sort_keys=True
    )
