"""The state net (``CoefMLP(use_state=True)``), the start bias, and the stacked field.

A state net reads the drive's state beside the five local features: the distance left over the
leg's first, the speed, the progress rate and the time on the leg (``sdf_nav.STATE_FEATS``),
from a ``sdf_nav.DriveState`` the torch drives keep (docs/learning-validation.md §13). libcvc's
C++ drive does not compute them, so a state net has no ``.cvcnav``. ``StackedSDFField`` drives
several worlds' pairs at once, each world's rows sampling its own field.

The fixture is synthetic geometry (no pycvc): two random block layouts on one 288 m frame.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import grl_snam.sdf_nav as sdf_nav
from grl_snam.learning.arms import constant_coef_mlp
from grl_snam.tools import sdf_eval
from grl_snam.tools.coef_export import write_coef_mlp
from grl_snam.tools.scorecard_eval import load_model
from grl_snam.tools.train import train_sdf

MPU = 20.0
RUN = dict(steps=3, batch=8, horizon=8, threads=1, device="cpu", log_every=1000, seed=0)
DRIVE = dict(rr=3.0 / MPU, d_hat=0.35, dt=0.06, vmax=0.9, nsub=3, ticks=120, reach_tol=15.0 / MPU,
             carrot=36.0 / MPU)  # fmt: skip


def _layout(seed, n=96, half=144.0):
    rng = np.random.default_rng(seed)
    occ = np.zeros((n, n), bool)
    for _ in range(n * n // 110):
        w, h = rng.integers(4, 12, 2)
        x, y = rng.integers(0, n - 12, 2)
        occ[y : y + h, x : x + w] = True
    return occ, (-half, -half, half, half), 0.9 * half


def _scene(seed):
    occ, bounds, region = _layout(seed)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / MPU)
    field = sdf_nav.SDFField(phi, nx, ny, bounds, (0.0, 0.0), 1.0 / MPU)
    return sdf_eval.SdfScene(field, phi, list(bounds), [0.0, 0.0], 1.0 / MPU, region)


def _pairs(scene, n, seed):
    pool = sdf_eval.free_pool(scene, DRIVE["rr"])
    rng = np.random.default_rng(seed)
    s = pool[rng.integers(0, len(pool), n)]
    g = pool[rng.integers(0, len(pool), n)]
    return torch.from_numpy(np.ascontiguousarray(s)), torch.from_numpy(np.ascontiguousarray(g))


@pytest.fixture(scope="module")
def npz(tmp_path_factory):
    occ, bounds, region = _layout(0)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / MPU)
    path = tmp_path_factory.mktemp("sdf") / "nav_sdf.npz"
    np.savez(path, phi=phi, normal_x=nx, normal_y=ny, bounds=np.array(bounds, np.float32),
             center=np.zeros(2, np.float32), scale=np.float32(1.0 / MPU),
             region=np.float32(region))  # fmt: skip
    return str(path)


def test_without_a_state_the_features_are_the_five_as_before():
    sc = _scene(1)
    s, g = _pairs(sc, 16, 0)
    base = sdf_nav.coef_feats(sc.field, s, g)
    assert base.shape == (16, 5)
    st = torch.rand(16, len(sdf_nav.STATE_FEATS))
    got = sdf_nav.coef_feats(sc.field, s, g, state=st)
    assert got.shape == (16, 9)
    assert torch.equal(got[:, :5], base) and torch.equal(got[:, 5:], st)


def test_a_state_net_reads_nine_inputs_and_refuses_another_count():
    m = sdf_nav.CoefMLP(in_dim=9, use_state=True)
    al, be, ga = m(torch.zeros(4, 9))
    assert al.shape == (4,)
    with pytest.raises(ValueError, match="9 features"):
        sdf_nav.CoefMLP(in_dim=5, use_state=True)


def test_the_drive_state_reads_progress_speed_rate_and_time():
    o = torch.zeros(2, 2)
    goal = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
    ds = sdf_nav.DriveState(o, goal, vmax=0.9, dt=0.06)
    f = ds.feats(torch.zeros(2, 2))
    assert f.tolist() == [[1.0, 0.0, 0.0, 0.0]] * 2
    step = 0.9 * 0.06
    live = torch.tensor([True, False])
    for _ in range(150):  # row 0 at full speed straight at the goal; row 1 frozen
        o = o + torch.tensor([[step, 0.0], [0.0, 0.0]])
        ds.advance(o, goal, live)
    f = ds.feats(torch.tensor([[0.9, 0.0], [0.0, 0.0]]))
    assert f[0, 0] == pytest.approx(1.0 - 150 * step / 10.0, rel=1e-4)
    assert f[0, 1] == pytest.approx(1.0)
    assert f[0, 2] == pytest.approx(1.0, abs=1e-3)  # the average has settled at full rate
    assert f[0, 3] == pytest.approx(150 / sdf_nav.STATE_TICKS)
    assert f[1].tolist() == [1.0, 0.0, 0.0, 0.0]  # a row not live does not advance
    ds.start(o, goal, torch.tensor([True, False]))
    assert ds.feats(torch.zeros(2, 2))[0].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_a_state_net_blind_to_its_state_drives_as_the_base_net():
    sc = _scene(2)
    s, g = _pairs(sc, 24, 1)
    torch.manual_seed(3)
    base = sdf_nav.CoefMLP(bias=(1.0, 0.375, 0.0001)).eval()
    st = sdf_nav.CoefMLP(in_dim=9, use_state=True, bias=(1.0, 0.375, 0.0001)).eval()
    with torch.no_grad():
        st.net[0].weight.zero_()
        st.net[0].weight[:, :5].copy_(base.net[0].weight)
        st.net[0].bias.copy_(base.net[0].bias)
        for i in (2, 4):
            st.net[i].weight.copy_(base.net[i].weight)
            st.net[i].bias.copy_(base.net[i].bias)
    a = sdf_eval.seek_drive(base, sc, s, g, **DRIVE)
    b = sdf_eval.seek_drive(st, sc, s, g, **DRIVE)
    np.testing.assert_allclose(a["gap_m"], b["gap_m"], atol=1e-3)
    assert (a["reached"] == b["reached"]).all()


def test_the_task_objective_and_its_gradient_reach_a_state_net():
    sc = _scene(3)
    s, g = _pairs(sc, 8, 2)
    m = sdf_nav.CoefMLP(in_dim=9, use_state=True)
    state = {}
    t, _ = sdf_eval.loss_terms(m, sc.field, s, g, rr=DRIVE["rr"], d_hat=0.35, dt=0.06, vmax=0.9,
                               horizon=8, window=4, col_grad=True, kind="task", state=state)  # fmt: skip
    t["loss"].backward()
    assert m.net[0].weight.grad[:, 5:].abs().sum() > 0  # the state columns carry gradient
    assert float(state["ds"].age[0]) == 8.0


def test_stacked_worlds_drive_as_each_world_alone():
    scenes = [_scene(4), _scene(5), _scene(6)]
    pairs = [_pairs(sc, n, k) for k, (sc, n) in enumerate(zip(scenes, (7, 12, 5), strict=True))]
    torch.manual_seed(0)
    for model in (constant_coef_mlp((1.0, 0.375, 0.0001)),
                  sdf_nav.CoefMLP(in_dim=9, use_state=True).eval()):  # fmt: skip
        alone = [
            sdf_eval.seek_drive(model, sc, s, g, **DRIVE)
            for sc, (s, g) in zip(scenes, pairs, strict=True)
        ]
        field = sdf_nav.StackedSDFField([sc.field for sc in scenes], [len(s) for s, _ in pairs])
        sc0 = scenes[0]
        stacked = sdf_eval.SdfScene(field, None, sc0.bounds, sc0.center, sc0.scale, sc0.region)
        S = torch.cat([s for s, _ in pairs])
        G = torch.cat([g for _, g in pairs])
        blocks = sdf_nav.RowBlocks([model] * 3, [len(s) for s, _ in pairs])
        got = sdf_eval.seek_drive(blocks, stacked, S, G, **DRIVE)
        for k in alone[0]:
            assert np.array_equal(np.concatenate([d[k] for d in alone]), got[k]), k


def test_several_nets_on_one_world_drive_as_each_alone():
    sc = _scene(7)
    s, g = _pairs(sc, 9, 3)
    torch.manual_seed(1)
    models = [constant_coef_mlp((1.0, 0.375, 0.0001)), sdf_nav.CoefMLP().eval(),
              sdf_nav.CoefMLP(in_dim=9, use_state=True).eval()]  # fmt: skip
    alone = [sdf_eval.seek_drive(m, sc, s, g, **DRIVE) for m in models]
    K = len(models)
    field = sdf_nav.StackedSDFField([sc.field] * K, [len(s)] * K)
    stacked = sdf_eval.SdfScene(field, None, sc.bounds, sc.center, sc.scale, sc.region)
    got = sdf_eval.seek_drive(sdf_nav.RowBlocks(models, [len(s)] * K), stacked, s.repeat(K, 1),
                              g.repeat(K, 1), **DRIVE)  # fmt: skip
    for k in alone[0]:
        assert np.array_equal(np.concatenate([d[k] for d in alone]), got[k]), k


def test_a_state_net_has_no_cvcnav(tmp_path):
    with pytest.raises(ValueError, match="state net"):
        write_coef_mlp(sdf_nav.CoefMLP(in_dim=9, use_state=True), str(tmp_path / "x.cvcnav"))


def test_the_trainer_starts_a_state_net_at_its_bias_and_records_its_layout(npz, tmp_path):
    out = str(tmp_path / "coef_sdf.pt")
    train_sdf(npz, out, state_inputs=True, init_bias=(1.0, 0.375, 0.0001),
              reg_centre=(1.0, 0.375, 0.0001), checkpoint_every=1, **RUN)  # fmt: skip
    meta = torch.load(out, weights_only=False)["meta"]
    assert meta["coef"]["in_dim"] == 9 and meta["coef"]["use_state"]
    assert meta["coef"]["state_feats"] == list(sdf_nav.STATE_FEATS)
    assert meta["coef"]["bias"] == pytest.approx([1.0, 0.375, 0.0001])
    m0 = load_model(str(tmp_path / "coef_sdf.step000000.pt"))
    assert m0.use_state and m0.in_dim == 9
    sc = _scene(0)
    s, g = _pairs(sc, 32, 5)
    st = torch.zeros(32, 4)
    st[:, 0] = 1.0
    al, be, ga = m0(sdf_nav.coef_feats(sc.field, s, g, state=st))
    assert float(al.mean()) == pytest.approx(1.0, abs=0.1)
    assert float(be.mean()) == pytest.approx(0.375, abs=0.1)
    assert float(ga.mean()) < 1e-3
    # A run without either option writes no "coef", so its checkpoints are as before.
    plain = str(tmp_path / "plain.pt")
    train_sdf(npz, plain, **RUN)
    assert "coef" not in torch.load(plain, weights_only=False)["meta"]
    assert not load_model(plain).use_state
