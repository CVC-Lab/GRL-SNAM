"""The hazard demo across episodes in the CoPH viewer (grl_snam.ariadne.coph's ``episodes``):
episode 1 of a hazard series' chain beside episode 2, baked into a run file with the route-field
cells the robots carried in, and its walkthrough.

The episodes need torch, not pycvc_gl. They are 40 steps with both robots starting at once, as in
test_coph_hazard_series, so the carrier fits and carries cells without a full crossing.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from grl_snam.ariadne import coph  # noqa: E402
from grl_snam.coph import hazard_series as HS  # noqa: E402
from grl_snam.coph import runfile  # noqa: E402

STEPS = 40


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    root = tmp_path_factory.mktemp("coph-episodes")
    HS.chain(root, *coph.EPISODE_CHAIN, STEPS, stagger=0, episodes=2)
    path = coph.bake(root / "episodes.coph.npz", coph.EPISODES, coph.EPISODE_ARMS, None, STEPS,
                     None, root)  # fmt: skip
    return dict(root=root, path=path)


def test_the_chain_stops_at_the_episodes_asked_for(baked):
    done = sorted(p.name for p in baked["root"].glob("chains/**/*.metrics.json"))
    assert done == ["01_severe.metrics.json", "02_severe.metrics.json"]


def test_the_run_file_holds_both_episodes_and_what_each_carried_in(baked):
    run = runfile.read(baked["path"])
    assert run.demo == "hazard" and run.scene == "severe"
    assert tuple(a.arm for a in run.arms) == coph.EPISODE_ARMS
    first, second = (a.carried for a in run.arms)
    assert [c.shape for c in first] == [(0, 3), (0, 3)]  # episode 1 starts from nothing
    want = coph.series_carried(baked["root"], 1)
    assert sum(len(c) for c in want) > 0
    for got, cells in zip(second, want):
        np.testing.assert_allclose(got, cells, rtol=1e-6, atol=1e-6)


def test_a_run_file_without_carried_cells_reads_none(tmp_path, baked):
    run = runfile.read(baked["path"])
    for arm in run.arms:
        arm.carried = []
    again = runfile.read(runfile.write(tmp_path / "plain.coph.npz", run))
    assert all(a.carried == [] for a in again.arms)


def test_the_viewer_plays_it_as_its_own_demo_and_no_other(baked):
    src = coph.Source.from_runfile(baked["path"], coph.EPISODES)
    assert [tl.label for tl in src.timelines] == ["episode 1", "episode 2"]
    assert len(src.carried) == 2 and len(src.carried[1][1]) > 0
    with pytest.raises(ValueError, match="crossing"):
        coph.Source.from_runfile(baked["path"], "crossing")
    replayed = coph.Source.series(baked["root"])
    assert [tl.arm for tl in replayed.timelines] == list(coph.EPISODE_ARMS)
    assert not replayed.live_running and replayed.done == set(coph.EPISODE_ARMS)


def test_the_carried_field_marks_each_cell_and_nothing_else(baked):
    src = coph.Source.from_runfile(baked["path"], coph.EPISODES)
    floor = src.floors[1]
    assert np.isnan(floor.cells_field(())).all()
    x, y = (floor.x0 + floor.x1) / 2, (floor.y0 + floor.y1) / 2
    field = floor.cells_field([(x, y, 0.7)])
    r, c = int((y - floor.y0) * floor.px), int((x - floor.x0) * floor.px)
    assert field[r, c] == pytest.approx(0.7)
    marked = np.isfinite(field).sum()
    assert 0 < marked <= (2 * 0.11 * floor.px + 2) ** 2  # one cell's square, no more
    cells = src.carried[1][1]
    assert np.isfinite(floor.cells_field(cells)).sum() >= min(len(cells), 1)


def test_the_walkthrough_shows_the_carried_field_then_the_learning(baked):
    src = coph.Source.from_runfile(baked["path"], coph.EPISODES)
    steps = coph.tour_steps(coph.EPISODES, src.timelines, 79000, "severe")
    assert steps[0].heat == "carried1" and steps[-1].learn == (1, "field")
    assert all(s.caption for s in steps)
    assert "episode 1" in coph._result_line(coph.EPISODES, src.timelines, 79000, "severe") or (
        "once both arms finish" in coph._result_line(coph.EPISODES, src.timelines, 79000, "severe")
    )
