"""The leg objective and its evolution-strategies trainer (``grl_snam.tools.train_leg``,
docs/learning-validation.md §14).

The leg objective scores each pair's whole seek drive: 0 for a clean arrival, else at least
``LEG_FLOOR`` and more the further from the goal the drive ends. Its trainer drives a population
of perturbed nets in one batch: every world's rows sample its field in one ``grid_sample``
(``SameGridField``) and every member's rows go through its weights in one batched matmul
(``Population``). The fixture is synthetic geometry (no pycvc): random block layouts on one
288 m frame.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import grl_snam.sdf_nav as sdf_nav
from grl_snam.tools import sdf_eval, train_leg

MPU = 20.0
DRIVE = dict(rr=3.0 / MPU, d_hat=0.35, dt=0.06, vmax=0.9, nsub=3, ticks=150, reach_tol=15.0 / MPU,
             carrot=36.0 / MPU)  # fmt: skip
CENTRE = (1.0, 0.375, 0.0001)


def _scene(seed, n=96, half=144.0):
    rng = np.random.default_rng(seed)
    occ = np.zeros((n, n), bool)
    for _ in range(n * n // 110):
        w, h = rng.integers(4, 12, 2)
        x, y = rng.integers(0, n - 12, 2)
        occ[y : y + h, x : x + w] = True
    bounds = (-half, -half, half, half)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / MPU)
    field = sdf_nav.SDFField(phi, nx, ny, bounds, (0.0, 0.0), 1.0 / MPU)
    return sdf_eval.SdfScene(field, phi, list(bounds), [0.0, 0.0], 1.0 / MPU, 0.9 * half)


def _pairs(scene, n, seed):
    pool = sdf_eval.free_pool(scene, DRIVE["rr"])
    rng = np.random.default_rng(seed)
    s = pool[rng.integers(0, len(pool), n)]
    g = pool[rng.integers(0, len(pool), n)]
    return torch.from_numpy(np.ascontiguousarray(s)), torch.from_numpy(np.ascontiguousarray(g))


@pytest.fixture(scope="module")
def worlds():
    return [_scene(s) for s in (0, 1, 2)]


def _net(state, seed=0):
    torch.manual_seed(seed)
    return sdf_nav.CoefMLP(in_dim=9 if state else 5, use_state=state, bias=CENTRE).eval()


def test_a_clean_arrival_costs_nothing_and_a_miss_at_least_the_floor():
    clean = np.array([True, False, False, False, True])
    gap = np.array([3.0, 315.0, 165.0, 900.0, 3.0])  # metres left at the end
    r0 = np.array([300.0, 315.0, 315.0, 315.0, 300.0])
    got = train_leg.leg_cost(clean, gap, r0, 15.0)
    # arrived; ended where it started; half way; further than it started (capped at 1); a
    # penetrating arrival is not clean, but ends within reach: the floor
    assert got.tolist() == [0.0, 1.0, 0.75, 1.0, 0.0]
    assert train_leg.leg_cost([False], [10.0], [300.0], 15.0).tolist() == [train_leg.LEG_FLOOR]


def test_the_seek_drive_reports_the_reg_term_along_the_drive(worlds):
    net = _net(True)
    s, g = _pairs(worlds[0], 12, 3)
    plain = sdf_eval.seek_drive(net, worlds[0], s, g, **DRIVE)
    with_reg = sdf_eval.seek_drive(net, worlds[0], s, g, **DRIVE, reg_centre=CENTRE)
    assert "reg" not in plain
    for k, v in plain.items():  # the drive itself is unchanged
        np.testing.assert_array_equal(v, with_reg[k])
    # a constant's reg is its squared distance from the centre, every tick
    const = sdf_eval.seek_drive(_const((2.0, 0.375, 0.0001)), worlds[0], s, g, **DRIVE,
                                reg_centre=CENTRE)  # fmt: skip
    np.testing.assert_allclose(const["reg"], 1.0, rtol=1e-5)


def _const(abg):
    from grl_snam.learning.arms import constant_coef_mlp

    return constant_coef_mlp(abg)


def test_one_grid_sample_gives_each_world_what_its_own_field_does(worlds):
    s = [_pairs(w, 37, 5 + i)[0] for i, w in enumerate(worlds)]
    same = train_leg.SameGridField([w.field for w in worlds])
    phi, nrm = same.sample(torch.cat(s))
    for k, w in enumerate(worlds):
        p1, n1 = w.field.sample(s[k])
        assert torch.equal(phi[k * 37 : (k + 1) * 37], p1)
        # normalizing the normal rounds by the batch's length on some CPUs (vector widths)
        torch.testing.assert_close(nrm[k * 37 : (k + 1) * 37], n1, rtol=0, atol=1e-6)


def test_fields_on_different_grids_are_refused(worlds):
    other = _scene(4, n=64)
    with pytest.raises(ValueError, match="different grids"):
        train_leg.SameGridField([worlds[0].field, other.field])


@pytest.mark.parametrize("state", [False, True])
def test_each_member_is_the_net_at_its_own_weights(state):
    net = _net(state)
    theta = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    thetas = torch.stack([theta, theta + 0.1 * torch.randn_like(theta), theta * 0.5])
    K, P, m = 2, 3, 5
    feat = torch.randn(K, P, m, net.in_dim)
    pop = train_leg.Population(net, thetas, K)
    al, be, ga = pop(feat.reshape(-1, net.in_dim))
    got = torch.stack([al, be, ga], -1).reshape(K, P, m, 3)
    for p in range(P):
        ref = _net(state)
        torch.nn.utils.vector_to_parameters(thetas[p], ref.parameters())
        for k in range(K):
            want = torch.stack(ref(feat[k, p]), -1)
            torch.testing.assert_close(got[k, p], want, rtol=1e-5, atol=1e-6)


def test_a_population_of_one_drives_as_the_net(worlds):
    net = _net(True)
    m = 8
    pr = [_pairs(w, m, 11 + i) for i, w in enumerate(worlds)]
    s = torch.stack([p[0] for p in pr])
    g = torch.stack([p[1] for p in pr])
    theta = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    d = train_leg.population_drive(net, theta[None], worlds, s, g, DRIVE, reg_centre=CENTRE)
    for k, w in enumerate(worlds):
        ref = sdf_eval.seek_drive(net, w, s[k], g[k], **DRIVE, reg_centre=CENTRE)
        # the batched matmul rounds otherwise than the net's own forward; on a short drive the
        # outcomes agree and the numbers to float precision
        np.testing.assert_array_equal(d["reached"][0, k * m : (k + 1) * m], ref["reached"])
        np.testing.assert_allclose(d["gap_m"][0, k * m : (k + 1) * m], ref["gap_m"], atol=0.05)
        np.testing.assert_allclose(d["reg"][0, k * m : (k + 1) * m], ref["reg"], rtol=1e-3,
                                   atol=1e-7)  # fmt: skip


def test_the_members_drive_the_same_pairs_and_differ_by_their_weights(worlds):
    net = _net(False)
    theta = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    eps = torch.randn(2, theta.numel(), generator=torch.Generator().manual_seed(0))
    thetas = torch.cat([theta[None], theta[None], theta + 0.3 * eps])
    m = 6
    pr = [_pairs(w, m, 21 + i) for i, w in enumerate(worlds)]
    s = torch.stack([p[0] for p in pr])
    g = torch.stack([p[1] for p in pr])
    d = train_leg.population_drive(net, thetas, worlds, s, g, DRIVE, reg_centre=CENTRE)
    assert d["gap_m"].shape == (4, 3 * m)
    np.testing.assert_array_equal(d["gap_m"][0], d["gap_m"][1])  # one net twice: one drive
    assert not np.array_equal(d["beta"][0], d["beta"][2])


def test_centred_ranks_span_a_unit_around_zero():
    np.testing.assert_allclose(train_leg.centred_ranks([3.0, 1.0, 2.0]), [0.5, -0.5, 0.0])


def test_the_estimate_points_up_the_loss():
    """On a smooth loss the antithetic, rank-shaped estimate points along the gradient."""
    gen = torch.Generator().manual_seed(0)
    D, N, sigma = 50, 200, 0.05
    a = torch.randn(D, generator=gen)
    theta = torch.zeros(D)

    def loss(t):
        return float(((t - a) ** 2).sum())

    eps = torch.randn(N, D, generator=gen)
    lp = [loss(theta + sigma * e) for e in eps]
    lm = [loss(theta - sigma * e) for e in eps]
    g = train_leg.es_gradient(lp, lm, eps, sigma)
    true = 2 * (theta - a)
    assert float(g @ true / (g.norm() * true.norm())) > 0.7


def test_the_net_must_be_three_linear_layers_of_coefficients():
    with pytest.raises(ValueError, match="alpha, beta, gamma"):
        train_leg.Population(sdf_nav.CoefMLP(use_lam=True), torch.zeros(1, 10), 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("state", [False, True])
def test_a_drive_captured_as_a_cuda_graph_is_the_eager_drive(worlds, state):
    net = _net(state).cuda()
    fields = [sdf_nav.SDFField(w.phi, *_normals(w), w.bounds, w.center, w.scale, device="cuda")
              for w in worlds]  # fmt: skip
    scenes = [sdf_eval.SdfScene(f, w.phi, w.bounds, w.center, w.scale, w.region)
              for f, w in zip(fields, worlds, strict=True)]  # fmt: skip
    m = 9
    pr = [_pairs(w, m, 31 + i) for i, w in enumerate(worlds)]
    s = torch.stack([p[0] for p in pr]).cuda()
    g = torch.stack([p[1] for p in pr]).cuda()
    sc = sdf_eval.SdfScene(sdf_nav.StackedSDFField(fields, [m] * 3), None, worlds[0].bounds,
                           worlds[0].center, worlds[0].scale, worlds[0].region)  # fmt: skip
    blocks = sdf_nav.RowBlocks([net] * 3, [m] * 3)
    drive = dict(DRIVE, ticks=400)
    eager = sdf_eval.seek_drive(blocks, sc, s.reshape(-1, 2), g.reshape(-1, 2), **drive,
                                reg_centre=CENTRE)  # fmt: skip
    graph = sdf_eval.seek_drive(blocks, sc, s.reshape(-1, 2), g.reshape(-1, 2), **drive,
                                reg_centre=CENTRE, graph=True)  # fmt: skip
    for k, v in eager.items():
        np.testing.assert_array_equal(graph[k], v, err_msg=k)
    theta = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    thetas = torch.stack([theta, theta + 0.05 * torch.randn_like(theta)])
    d = train_leg.population_drive(net, thetas, scenes, s, g, drive, reg_centre=CENTRE)
    assert d["reached"].shape == (2, 3 * m)


def _normals(scene):
    f = scene.field.field[0].cpu().numpy()
    return f[1], f[2]
