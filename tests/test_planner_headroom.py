"""The planner headroom's route followers (``experiments/learning_proof/planner_headroom.py``) on
a world where the answer is known: a cup that opens toward the start. The seek drive at the best
constant drives into it and stays; each planner arm goes round it."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
#: The planning grid and the cost to go use scipy, which CI does not install.
needs_scipy = pytest.mark.skipif(
    importlib.util.find_spec("scipy") is None, reason="the planning grid needs scipy"
)

import grl_snam.sdf_nav as sdf_nav  # noqa: E402
from grl_snam import nav_native  # noqa: E402
from grl_snam.tools import sdf_eval  # noqa: E402

#: The fog arm senses through libcvc (pycvc's nav_sense_batch).
needs_sense = pytest.mark.skipif(
    not nav_native.HAS_SENSE_BATCH, reason="the fog arm needs pycvc's nav_sense_batch"
)

HERE = Path(__file__).resolve().parents[1] / "experiments" / "learning_proof"
MPU = 20.0


def _mod():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("planner_headroom", HERE / "planner_headroom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cup():
    """A 240 m world on 2 m cells: a cup 100 m wide and 40 m deep, its back at x = 0, open toward
    -x. The start is in front of its mouth, the goal behind its back."""
    n, half = 121, 120.0
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs)
    occ = ((X >= 0) & (X <= 6) & (np.abs(Y) <= 50)) | (
        (X >= -40) & (X <= 6) & (np.abs(Y) >= 44) & (np.abs(Y) <= 50)
    )
    bounds = (-half, -half, half, half)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / MPU)
    field = sdf_nav.SDFField(phi, nx, ny, bounds, (0.0, 0.0), 1.0 / MPU)
    scene = sdf_eval.SdfScene(field, phi, list(bounds), [0.0, 0.0], 1.0 / MPU, 0.9 * half)
    s = torch.tensor([[-70.0, 0.0], [-70.0, 10.0]]) / MPU
    g = torch.tensor([[70.0, 0.0], [70.0, -10.0]]) / MPU
    return scene, s, g


def _drive(H, scene, s, g, arms, ticks=500):
    import b2_family_training as B

    scale = 1.0 / MPU
    drive = B.drive_settings(scale, ticks)
    grid = H.Grid(scene)
    s_w = grid.to_world(s.numpy().astype(np.float64))
    g_w = grid.to_world(g.numpy().astype(np.float64))
    kinds = [a for a in ("astar", "clearance") if a in arms]
    routes = {a: H.plan_routes(grid, s_w, g_w, a) for a in kinds}
    fns = H.carrots(arms, grid, type("WS", (), {"scene": scene}), s, g, routes, scale, drive["rr"],
                    drive["reach_tol"])  # fmt: skip
    model = B.load_arm(H.BEST)
    n = len(s)
    with torch.no_grad():
        d = sdf_eval.seek_drive(model, scene, s.repeat(len(arms), 1), g.repeat(len(arms), 1),
                                carrot_fn=H.Blocks(fns, n, drive["carrot"]), **drive)  # fmt: skip
    out = {}
    for k, a in enumerate(arms):
        r = {key: np.asarray(v)[k * n : (k + 1) * n] for key, v in d.items()}
        r["clean"] = sdf_eval.clean_reach(r)
        if isinstance(fns[k], H.FogCarrot):
            r.update(fns[k].stats())
        out[a] = r
    return out, (model, drive, grid, routes)


@needs_scipy
def test_the_seek_drive_stays_in_the_cup_and_every_planner_goes_round():
    H = _mod()
    scene, s, g = _cup()
    out, _ = _drive(H, scene, s, g, ["seek", "astar", "clearance", "field"])
    assert not out["seek"]["reached"].any()
    for a in ("astar", "clearance", "field"):
        assert out[a]["clean"].all(), a


@needs_scipy
def test_a_batched_follower_drives_each_arm_as_it_drives_alone():
    H = _mod()
    scene, s, g = _cup()
    arms = ["seek", "astar", "field"]
    out, (model, drive, grid, routes) = _drive(H, scene, s, g, arms)
    for a in arms:
        fn = H.carrots([a], grid, type("WS", (), {"scene": scene}), s, g, routes, 1.0 / MPU,
                       drive["rr"], drive["reach_tol"])[0]  # fmt: skip
        with torch.no_grad():
            e = sdf_eval.seek_drive(model, scene, s, g, carrot_fn=fn, **drive)
        for key in ("reached", "pen_ticks", "gap_m", "path_m"):
            assert np.array_equal(np.asarray(e[key]), out[a][key]), (a, key)


def test_no_carrot_function_is_the_seek_carrot():
    H = _mod()
    scene, s, g = _cup()
    import b2_family_training as B

    drive = B.drive_settings(1.0 / MPU, 200)
    model = B.load_arm(H.BEST)
    with torch.no_grad():
        a = sdf_eval.seek_drive(model, scene, s, g, **drive)
        b = sdf_eval.seek_drive(model, scene, s, g, carrot_fn=lambda o, gg: sdf_eval.carrot_of(
            o, gg, drive["carrot"]), **drive)  # fmt: skip
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


def test_resample_keeps_the_ends_and_the_spacing():
    H = _mod()
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 5.0]])
    r = H.resample(pts, 2.0)
    assert np.allclose(r[0], [0, 0]) and np.allclose(r[-1], [10, 5])
    step = np.linalg.norm(np.diff(r, axis=0), axis=1)
    assert step.max() <= 2.0 + 1e-9 and step.min() > 1.0


@needs_scipy
@needs_sense
def test_under_fog_the_route_runs_into_the_cup_and_is_planned_again_round_it():
    """The cup's back is 70 m from the start, past the sensor's 60 m: the first route on belief
    runs straight through it. Seen on the way in, it blocks the route, and the replan goes round."""
    H = _mod()
    scene, s, g = _cup()
    out, (_, _, grid, _) = _drive(H, scene, s, g, ["seek", "clearance", "fog"])
    assert not out["seek"]["reached"].any()
    assert out["clearance"]["clean"].all() and out["fog"]["clean"].all()
    assert (out["fog"]["replans"] >= 1).all()
    assert (out["fog"]["path_m"] > out["clearance"]["path_m"]).all()
    # The first route on belief is about the straight line (140 m); the cup's is longer.
    assert (out["fog"]["first_route_m"] < 160.0).all()
    assert (out["fog"]["seen"] > 0).all() and (out["fog"]["seen"] < 1).all()


@needs_scipy
@needs_sense
def test_a_fog_follower_drives_batched_as_it_drives_alone():
    H = _mod()
    scene, s, g = _cup()
    arms = ["seek", "clearance", "fog"]
    out, (model, drive, grid, routes) = _drive(H, scene, s, g, arms)
    fn = H.carrots(["fog"], grid, type("WS", (), {"scene": scene}), s, g, routes, 1.0 / MPU,
                   drive["rr"], drive["reach_tol"])[0]  # fmt: skip
    with torch.no_grad():
        e = sdf_eval.seek_drive(model, scene, s, g, carrot_fn=fn, **drive)
    for key in ("reached", "pen_ticks", "gap_m", "path_m"):
        assert np.array_equal(np.asarray(e[key]), out["fog"][key]), key
    assert np.array_equal(fn.stats()["replans"], out["fog"]["replans"])


@needs_scipy
@needs_sense
def test_a_belief_that_has_seen_every_wall_plans_p0s_clearance_route():
    from grl_snam import belief

    H = _mod()
    scene, s, g = _cup()
    grid = H.Grid(scene)
    s_w = grid.to_world(s.numpy().astype(np.float64))
    g_w = grid.to_world(g.numpy().astype(np.float64))
    fog = H.FogCarrot(grid, scene.field, s, g, scale=1.0 / MPU, rr=0.15, reach_tol=0.75)
    fog.lo[:] = np.where(fog.walls > 0, belief.L_OCC, belief.L_FREE).astype(np.float32)
    fog._plan(range(len(s)), s_w)
    want = H.plan_routes(grid, s_w, g_w, "clearance")
    for i in range(len(s)):
        assert np.allclose(grid.to_world(fog.rc.dense[i]), H.resample(want[i], H.ROUTE_STEP_M))
