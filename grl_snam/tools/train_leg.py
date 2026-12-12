"""The leg objective, and the evolution-strategies trainer that follows it (docs/learning-validation.md
§14, experiment B3).

``grl-snam train``'s task objective (§9) scores each 28-tick window's progress toward the goal, and
its gradient runs back at most 7 ticks. B2 (§13) trained on it from the best constant and every
net lost reach: 1.7 s of progress pays for a stiff spring and late damping that a 60 s drive does
not want. The leg objective scores what the held-out pick and the test worlds score, each pair's
whole seek drive (1000 ticks, 60 s):

- ``leg``: 0 for a clean arrival (within ``reach_m`` of the goal, no penetration tick). A miss costs
  :data:`LEG_FLOOR` plus the rest in proportion to the distance it has left at the end:
  ``LEG_FLOOR + (1 - LEG_FLOOR) * min(r_T / r_0, 1)``, with ``r`` the distance to the goal beyond
  ``reach_m``. A miss costs at least half an arrival, and more the further from the goal it ends.
- ``reg``: the task objective's pull toward ``reg_centre``, the mean over the ticks driven of
  ``(alpha-a)^2 + (beta-b)^2 + (gamma-c)^2``.
- ``loss = leg + 0.1 reg``, the mean over the pairs.

**Its gradient.** A leg's outcome depends on 1000 ticks of a chaotic map (§8.1): the gradient
through it grows about 1.65× a tick near walls, and truncated at the trainer's 7 ticks a per-leg
score has the same gradient as the per-window one (each window's progress, reweighted). So the
trainer estimates the gradient of the loss smoothed over the net's weights, by evolution
strategies (Salimans et al. 2017, "Evolution strategies as a scalable alternative to
reinforcement learning"):

- each step draws ``pairs`` directions ``eps`` (a normal draw per weight) and drives the net at
  ``theta``, at ``theta + sigma eps`` and at ``theta - sigma eps``, every member on the same pairs
  (``worlds`` training worlds, ``legs`` pairs on each, drawn as the held-out pairs are);
- the ``2 pairs`` perturbed losses are replaced by their centred ranks, and the gradient estimate
  is ``sum_i (u_i+ - u_i-) eps_i / (2 pairs sigma)``;
- Adam takes the step. No clip.

The members drive in one batch (:func:`population_drive`): every world's rows sample its field in
one ``grid_sample`` (:class:`SameGridField`, the family worlds share a grid), and every member's
rows go through its weights in one batched matmul a layer (:class:`Population`). On CUDA a tick is
one replayed graph (``sdf_eval.seek_drive``'s ``graph``). The batch rounds differently from the
net's own forward, so the centre member is not the net bit for bit; the held-out pick drives the
net itself (``train._world_monitor``), as B2's did.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import sdf_eval

#: What a missed leg costs at least (a clean arrival costs 0, a miss that ends where it started 1).
LEG_FLOOR = 0.5
#: The ``reg`` term's weight, as in the task objective (``loss = goal + 3 col + 0.1 reg``).
REG_WEIGHT = 0.1


@dataclass
class EsCfg:
    """The evolution-strategies settings (the module docstring)."""

    #: Antithetic pairs of directions a step: ``2 pairs + 1`` members with the centre.
    pairs: int = 48
    #: The perturbation's scale, in the net's weights.
    sigma: float = 0.1
    #: Training worlds a step, each drawn without replacement from the pool.
    worlds: int = 16
    #: Pairs on each world a step (``worlds_mod.world_pairs``, as the held-out pairs are drawn).
    legs: int = 16
    #: Where the members drive (``cuda`` when there is one; the held-out pick stays on the
    #: trainer's device).
    device: str = "cpu"


def leg_cost(clean, gap_m, r0_m, reach_m: float, floor: float = LEG_FLOOR) -> np.ndarray:
    """Per pair, the ``leg`` term: 0 for a clean arrival, else ``floor + (1 - floor) *
    min(r_T / r_0, 1)`` with ``r`` the distance to the goal beyond ``reach_m`` (metres): ``gap_m``
    at the end, ``r0_m`` at the start."""
    clean = np.asarray(clean, bool)
    r_t = np.maximum(np.asarray(gap_m, np.float64) - reach_m, 0.0)
    r_0 = np.maximum(np.asarray(r0_m, np.float64) - reach_m, 1e-6)
    return np.where(clean, 0.0, floor + (1.0 - floor) * np.minimum(r_t / r_0, 1.0))


def leg_terms(d: dict, starts, goals, *, scale: float, reach_m: float) -> dict:
    """Per pair ``[n]`` numpy, from a :func:`sdf_eval.seek_drive` result driven with
    ``reg_centre``: ``leg``, ``reg``, ``loss = leg + 0.1 reg`` and ``clean`` (``starts`` and
    ``goals`` in sim units, ``scale`` sim units per metre)."""
    clean = sdf_eval.clean_reach(d)
    r0_m = ((goals - starts).norm(dim=-1) / scale).cpu().numpy()
    leg = leg_cost(clean, d["gap_m"], r0_m, reach_m)
    reg = np.asarray(d["reg"], np.float64)
    return {"loss": leg + REG_WEIGHT * reg, "leg": leg, "reg": reg, "clean": clean}


class SameGridField:
    """Several worlds' fields on one grid (the same shape, bounds, centre and scale: every family
    world's is), sampled in one ``grid_sample``. Rows are world-major: the first ``n / K`` rows
    sample ``fields[0]``, and so on. Each row gets the φ :meth:`sdf_nav.SDFField.sample` gives it
    on its own world, and the normal to float precision (its normalization can round by the
    batch's length)."""

    def __init__(self, fields, device=None):
        if not fields:
            raise ValueError("no fields")
        f0 = fields[0]
        key = (tuple(f0.field.shape), f0.mnx, f0.mny, f0.mxx, f0.mxy, f0.cx, f0.cy, f0.S)
        for f in fields[1:]:
            got = (tuple(f.field.shape), f.mnx, f.mny, f.mxx, f.mxy, f.cx, f.cy, f.S)
            if got != key:
                raise ValueError("fields on different grids")
        self.dev = torch.device(device) if device is not None else f0.dev
        self.field = torch.cat([f.field for f in fields]).to(self.dev)
        self.mnx, self.mny, self.mxx, self.mxy = f0.mnx, f0.mny, f0.mxx, f0.mxy
        self.cx, self.cy, self.S = f0.cx, f0.cy, f0.S
        self.worlds = len(fields)

    def sample(self, on: torch.Tensor):
        if on.shape[0] % self.worlds:
            raise ValueError(f"{on.shape[0]} rows over {self.worlds} worlds")
        wx = on[:, 0] / self.S + self.cx
        wy = on[:, 1] / self.S + self.cy
        gx = 2 * (wx - self.mnx) / (self.mxx - self.mnx) - 1
        gy = 2 * (wy - self.mny) / (self.mxy - self.mny) - 1
        grid = torch.stack([gx, gy], -1).reshape(self.worlds, 1, -1, 2)
        out = F.grid_sample(self.field, grid, mode="bilinear", align_corners=True,
                            padding_mode="border")  # fmt: skip
        out = out[:, :, 0, :].permute(0, 2, 1).reshape(-1, 3)
        nrm = out[:, 1:3]
        return out[:, 0], nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-6)


def _layers(model) -> list:
    """The net's Linear layers, checked to be all of its parameters, in their order."""
    if model.use_lam or model.use_mu or model.use_risk:
        raise ValueError("the leg trainer takes the (alpha, beta, gamma) net only")
    lin = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    if len(lin) != 3 or [p for m in lin for p in (m.weight, m.bias)] != list(model.parameters()):
        raise ValueError("a CoefMLP of three Linear layers")
    return lin


class Population:
    """``P`` weight vectors (``thetas`` ``[P, D]``, in ``model.parameters()``'s order) of one
    :class:`sdf_nav.CoefMLP` layout. Rows are world-major ``[worlds, P, m]``: member ``p``'s rows
    on world ``k`` are ``m`` in a row. Each layer is one batched matmul over the members."""

    def __init__(self, model, thetas: torch.Tensor, worlds: int):
        lin = _layers(model)
        self.use_state = bool(model.use_state)
        self.in_dim = int(model.in_dim)
        self.P, self.worlds = int(thetas.shape[0]), int(worlds)
        self.layers, i = [], 0
        for m in lin:
            w, b = m.weight, m.bias
            W = thetas[:, i : i + w.numel()].reshape(self.P, *w.shape)
            i += w.numel()
            B = thetas[:, i : i + b.numel()].reshape(self.P, 1, b.numel())
            i += b.numel()
            self.layers.append((W.transpose(1, 2), B))
        if i != thetas.shape[1]:
            raise ValueError(f"{thetas.shape[1]} weights for a net of {i}")
        self.fold = torch.log(torch.expm1(model.bias)).to(thetas.device)

    def __call__(self, feat):
        K, P = self.worlds, self.P
        m = feat.shape[0] // (K * P)
        x = feat.reshape(K, P, m, -1).permute(1, 0, 2, 3).reshape(P, K * m, -1)
        for j, (W, B) in enumerate(self.layers):
            x = torch.baddbmm(B, x, W)
            if j < len(self.layers) - 1:
                x = F.silu(x)
        c = F.softplus(x + self.fold).reshape(P, K, m, 3).permute(1, 0, 2, 3).reshape(-1, 3)
        return c[:, 0], c[:, 1], c[:, 2]


def population_drive(model, thetas, scenes, starts, goals, drive: dict, *, reg_centre,
                     device=None) -> dict:  # fmt: skip
    """Every member of ``thetas`` on the same pairs, in one seek drive: ``scenes`` the ``K``
    worlds' :class:`sdf_eval.SdfScene` (one grid), ``starts``/``goals`` ``[K, m, 2]`` (sim units).
    Returns the drive's arrays per member and pair, ``[P, K * m]`` numpy (pair ``k * m + j`` is
    world ``k``'s ``j``-th), ``reg`` included."""
    K, m = int(starts.shape[0]), int(starts.shape[1])
    if len(scenes) != K:
        raise ValueError("one scene a world")
    dev = torch.device(device) if device is not None else scenes[0].field.dev
    P = int(thetas.shape[0])
    field = SameGridField([s.field for s in scenes], dev)
    sc0 = scenes[0]
    scene = sdf_eval.SdfScene(field, None, sc0.bounds, sc0.center, sc0.scale, sc0.region)

    def rows(x):
        return x.to(dev)[:, None].expand(K, P, m, 2).reshape(-1, 2).contiguous()

    pop = Population(model, thetas.to(dev), K)
    with torch.no_grad():
        d = sdf_eval.seek_drive(pop, scene, rows(starts), rows(goals), **drive,
                                reg_centre=reg_centre, graph=True)  # fmt: skip
    return {k: np.asarray(v).reshape(K, P, m).transpose(1, 0, 2).reshape(P, K * m)
            for k, v in d.items()}  # fmt: skip


def centred_ranks(x) -> np.ndarray:
    """``x``'s ranks scaled to ``[-0.5, 0.5]`` (ties broken by position)."""
    x = np.asarray(x)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(len(x) - 1, 1) - 0.5


def es_gradient(loss_plus, loss_minus, eps: torch.Tensor, sigma: float) -> torch.Tensor:
    """The gradient of the loss smoothed over the weights, estimated from antithetic members:
    ``loss_plus[i]`` at ``theta + sigma eps[i]``, ``loss_minus[i]`` at ``theta - sigma eps[i]``.
    The ``2N`` losses are replaced by their centred ranks; it points where the loss rises."""
    n = len(loss_plus)
    u = centred_ranks(np.concatenate([np.asarray(loss_plus), np.asarray(loss_minus)]))
    w = torch.from_numpy(u[:n] - u[n:]).to(eps.dtype)
    return (w @ eps) / (2 * n * sigma)


def _set_grad(params, g: torch.Tensor) -> None:
    i = 0
    for p in params:
        n = p.numel()
        p.grad = g[i : i + n].view_as(p).to(p.device, p.dtype).clone()
        i += n


def train_es(model, tasks, monitor, *, steps: int, seed: int, lr: float, es: EsCfg, drive: dict,
             reg_centre, reach_m: float, scale: float, log_every: int = 25, log=print) -> None:  # fmt: skip
    """Train ``model`` on the leg objective (the module docstring) for ``steps`` steps on
    ``tasks``' worlds (``train._WorldTasks.generation``), recording to ``monitor`` (may be None).
    ``drive`` is the seek drive's settings (``sdf_eval.seek_drive``'s keywords)."""
    params = list(model.parameters())
    _layers(model)
    opt = torch.optim.Adam(params, lr=lr)
    noise = torch.Generator().manual_seed(int(seed))
    t0 = time.time()
    N = int(es.pairs)
    for it in range(steps):
        scenes, starts, goals, names = tasks.generation(it, es.worlds, es.legs)
        theta = torch.nn.utils.parameters_to_vector(params).detach().cpu()
        eps = torch.randn(N, theta.numel(), generator=noise)
        thetas = torch.cat([theta[None], theta + es.sigma * eps, theta - es.sigma * eps])
        d = population_drive(model, thetas, [s.scene for s in scenes], starts, goals, drive,
                             reg_centre=reg_centre, device=es.device)  # fmt: skip
        r0_m = ((goals - starts).norm(dim=-1).reshape(-1) / scale).cpu().numpy()
        clean = d["reached"] & (d["pen_ticks"] == 0)
        leg = leg_cost(clean, d["gap_m"], r0_m[None], reach_m)
        loss = leg.mean(1) + REG_WEIGHT * d["reg"].mean(1)
        g = es_gradient(loss[1 : N + 1], loss[N + 1 :], eps, es.sigma)
        opt.zero_grad()
        _set_grad(params, g)
        opt.step()
        if monitor is not None:
            terms = {"loss": float(loss[0]), "leg": float(leg[0].mean()),
                     "reg": float(d["reg"][0].mean())}  # fmt: skip
            monitor.window(terms, float(g.norm()), opt.param_groups[0]["lr"], math.inf)
            monitor.end_step(it, model, {
                "worlds": names, "train_clean_reach": float(clean[0].mean()),
                "population": {"loss_mean": float(loss[1:].mean()),
                               "loss_std": float(loss[1:].std()),
                               "clean_reach_mean": float(clean[1:].mean())},
            })  # fmt: skip
        if it % log_every == 0:
            mem = ""
            if torch.device(es.device).type == "cuda":
                mem = " cuda peak %.0f MB" % (torch.cuda.max_memory_reserved() / 2**20)
            log("it=%d/%d loss=%.4f leg=%.4f reg=%.5f clean=%.3f pop %.4f±%.4f |g|=%.3f "
                "al=%.3f be=%.3f ga=%.5f (%.0fs)%s" % (
                    it, steps, loss[0], leg[0].mean(), d["reg"][0].mean(), clean[0].mean(),
                    loss[1:].mean(), loss[1:].std(), float(g.norm()), d["alpha"][0].mean(),
                    d["beta"][0].mean(), d["gamma"][0].mean(), time.time() - t0, mem))  # fmt: skip


def drive_for_leg(kw: dict, *, ticks: int, nsub: int, reach_m: float, scale: float,
                  carrot_m: float = 36.0) -> dict:  # fmt: skip
    """The seek drive's keywords for the leg objective: the held-out drive's (``kw``: ``rr``,
    ``d_hat``, ``dt``, ``vmax``; ``nsub`` substeps, ``ticks``), arrival within ``reach_m`` and the
    36 m carrot, in the sim frame (``scale`` sim units per metre)."""
    return dict(kw, nsub=nsub, ticks=ticks, reach_tol=reach_m * scale, carrot=carrot_m * scale)
