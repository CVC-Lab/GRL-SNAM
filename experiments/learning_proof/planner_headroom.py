"""Planner headroom on B2's test pairs: what a planner that is not learned adds to the seek drive
at the best constant (docs/planner-on-generated-worlds.md).

B2 (docs/learning-validation.md §13.10) left a third of its 32,000 test pairs to a planner: the
seek drive at the best constant misses them, most of them have a route at the robot's 3 m
clearance, and libcvc's escape reaches only a quarter of those. This drives the same pairs with
the same drive and the same constant, the carrot on a route instead of straight at the goal.

Arms, each the seek drive (``sdf_eval.seek_drive``) at (1, 0.375, 0.0001), 1000 ticks, B2's
arrival (15 m) and clean reach:

- ``seek``: B2's drive, the carrot 36 m straight at the goal. It must give B2's ``best`` pair for
  pair (``pairs.npz``), or the scoring stops.
- ``astar``: ``planner.BeliefRoutePlanner``'s route: 8-connected A* without corner cuts on the
  grid where the SDF clears the robot's 3 m, string-pulled. Planned once, at the start.
- ``clearance``: ``route.plan_clearance_route``'s: the same A* with its clearance surcharge, a
  12 m standoff (6 cells) at 1.5 a cell, not string-pulled. Planned once.
- ``field``: the cost to go to the goal over the same grid (Dijkstra from the goal, the same
  moves), walked down from the agent's cell every tick. It replans every tick.
- ``hybrid``: libcvc's ``plan_vehicle_route`` (Hybrid A* over the pose, the distance field
  sampled between cells, a comfort cost near walls) on the world's occupancy, for one 3 m disc
  at nav's bicycle's turning radius, forward only, its default options. Planned once; a route
  that does not reach the goal is not used.

The carrot on a route (:class:`RouteCarrot`, :class:`FieldCarrot`):

- Progress is the nearest route point ahead of the last one, within 36 m of route (``field``: the
  agent's own cell, snapped to the nearest cell of the grid).
- Nine candidates, 36 m along the route from there, 32 m, ..., 4 m. The carrot is the farthest
  one the agent can drive straight to: the SDF stays above half the robot's radius (the
  penetration line, ``coef_eval.pen_threshold``) at 16 points of the segment, or above the
  agent's own clearance where that is less. None visible: the nearest.
- Never more than 36 m away; within 36 m of route from the goal, the goal (the seek carrot).
- A pair with no route (start and goal in different regions of the grid) drives the seek carrot.

On libcvc's ``sim_world`` (``--scorer native``: B2's deployed navigator, the carrot state machine
with its wall-follow escape on nav's kinematic bicycle, 3000 ticks), the route arms are libcvc's
``route_follower`` on the same routes (resampled every 2 m, each pose headed along the route, its
default options: the carrot 3 arrival radii along the route, the farthest the agent can see).
``seek`` there is B2's native ``best`` and must give it pair for pair; ``field`` has no native
arm (``route_follower`` takes a route, not a field). Arrival is at the pair's own goal: the
follower moves the sim's goal along the route, and nav_stats counts arrival at whichever goal the
sim had.

Subcommands:

- ``score``: every arm on one chunk of B2's test worlds (world ``k`` of ``pairs.npz`` is in chunk
  ``k % chunks``), each world's pairs drawn again as B2 drew them and checked against
  ``pairs.npz``. Per pair outcomes, the route's length and whether there was one, to an npz in
  B2's chunk layout (``b2_family_training.Scored`` reads it).
- ``ceiling``: which pairs have a route at all, at each of several clearances (3 m, B2's; 1.5 m,
  the penetration line).
- ``report``: the levels, each arm minus ``seek`` with B2's bootstrap (worlds within each family,
  then pairs), and where B2's missed pairs went: by B2's classes (no route, ``sim_world``'s escape
  reaches it, neither), the routes too long for the drive's time, and the oracle over the arms.

    python experiments/learning_proof/planner_headroom.py score --split F/open.split.json ... \\
        --chunk 0 --chunks 20 --cache $CACHE --out planner/0.npz
    python experiments/learning_proof/planner_headroom.py report planner/ --json planner.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: The arms, in their row order in a drive, and those ``sim_world`` drives.
ARMS = ("seek", "astar", "clearance", "field", "hybrid")
NATIVE_ARMS = ("seek", "astar", "clearance", "hybrid")
#: The planners' grid: free where the SDF clears the robot (m), as ``b2_family_training routes``.
CLEAR_M = 3.0
#: ``clearance``'s standoff (m) and its price a cell (``route.plan_clearance_route``).
STANDOFF_M = 12.0
STANDOFF_GAMMA = 1.5
#: The follower: how far along the route the carrot goes (m), the candidates, the points of the
#: line-of-sight test, and how far ahead progress is searched (m).
LOOKAHEAD_M = 36.0
CANDIDATES = 9
LOS_POINTS = 16
WINDOW_M = 36.0
#: A route is resampled every this many metres (the grid's cell).
ROUTE_STEP_M = 2.0
#: The best constant (B0, B2).
BEST = "const:1,0.375,0.0001"
PAIRS_NPZ = "docs/learning-validation/b2/pairs.npz"


# --------------------------------------------------------------------------- the carrots


def visible_farthest(field, o, cands, rr):
    """Per row, the first of ``cands`` (``[n, M, 2]``, farthest first) that ``o`` can drive
    straight to: the SDF above ``min(rr / 2, φ(o))`` at :data:`LOS_POINTS` points of the
    segment. None visible: the last (nearest). Returns ``[n, 2]``."""
    import torch

    n, M, _ = cands.shape
    t = torch.linspace(0.0, 1.0, LOS_POINTS + 1, dtype=o.dtype, device=o.device)[1:]
    seg = o[:, None, None, :] + (cands - o[:, None, :])[:, :, None, :] * t[None, None, :, None]
    phi = phi_at(field, seg.reshape(-1, 2))
    phi0 = phi_at(field, o)
    floor = torch.minimum(torch.full_like(phi0, 0.5 * rr), phi0)
    ok = (phi.reshape(n, M, LOS_POINTS) > floor[:, None, None]).all(-1)  # [n, M]
    ok[:, -1] = True
    k = ok.float().argmax(1)  # the first True
    return cands[torch.arange(n, device=o.device), k]


def phi_at(field, on):
    """``field.sample(on)[0]`` (an ``sdf_nav.SDFField``) without the normals: the same bilinear
    sample of the SDF channel alone."""
    import torch
    import torch.nn.functional as F

    wx = on[:, 0] / field.S + field.cx
    wy = on[:, 1] / field.S + field.cy
    gx = 2 * (wx - field.mnx) / (field.mxx - field.mnx) - 1
    gy = 2 * (wy - field.mny) / (field.mxy - field.mny) - 1
    grid = torch.stack([gx, gy], -1)[None, None]
    return F.grid_sample(field.field[:, :1], grid, mode="bilinear", align_corners=True,
                         padding_mode="border")[0, 0, 0]  # fmt: skip


def cap(o, c, length):
    """``c`` moved toward ``o`` until it is at most ``length`` away (``sdf_eval.carrot_of``'s
    cap)."""
    d = c - o
    dist = d.norm(dim=-1, keepdim=True)
    return o + d / (dist + 1e-6) * dist.clamp(max=length)


class RouteCarrot:
    """The carrot along a route planned once per row (``routes[i]``, ``[K, 2]`` normalized, from
    the start to the goal), or the seek carrot for a row with none (``None``). See the module
    docstring."""

    def __init__(self, field, routes, goals, *, scale, rr):
        import torch

        self.field, self.rr = field, float(rr)
        self.L = LOOKAHEAD_M * scale
        step = ROUTE_STEP_M * scale
        n = len(routes)
        self.has = torch.tensor([r is not None for r in routes])
        dense = []
        for i, r in enumerate(routes):
            if r is None:
                g = goals[i].cpu().numpy().astype(np.float64)
                dense.append(np.stack([g, g]))
                continue
            dense.append(resample(np.asarray(r, np.float64), step))
        K = max(len(d) for d in dense)
        P = np.zeros((n, K, 2))
        S = np.zeros((n, K))
        for i, d in enumerate(dense):
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
            P[i, : len(d)], P[i, len(d) :] = d, d[-1]
            S[i, : len(d)], S[i, len(d) :] = s, s[-1]
        self.P = torch.from_numpy(P).to(goals.dtype)
        self.S = torch.from_numpy(S).to(goals.dtype)
        self.total = self.S[:, -1]
        self.prog = torch.zeros(n, dtype=torch.int64)
        self.W = int(np.ceil(WINDOW_M / ROUTE_STEP_M)) + 1
        self.K = K

    def __call__(self, o, goals):
        import torch

        from grl_snam.tools.sdf_eval import carrot_of

        n = o.shape[0]
        rows = torch.arange(n)
        idx = (self.prog[:, None] + torch.arange(self.W)[None, :]).clamp(max=self.K - 1)
        d = (self.P[rows[:, None], idx] - o[:, None, :]).norm(dim=-1)
        self.prog = torch.maximum(self.prog, idx[rows, d.argmin(1)])
        s0 = self.S[rows, self.prog]
        frac = torch.arange(CANDIDATES, 0, -1, dtype=o.dtype) / CANDIDATES  # 1, 8/9, ..., 1/9
        target = torch.minimum(s0[:, None] + self.L * frac[None, :], self.total[:, None])
        j = torch.searchsorted(self.S.contiguous(), target.contiguous()).clamp(1, self.K - 1)
        sa, sb = self.S[rows[:, None], j - 1], self.S[rows[:, None], j]
        w = ((target - sa) / (sb - sa).clamp_min(1e-9)).clamp(0.0, 1.0)[..., None]
        cands = self.P[rows[:, None], j - 1] * (1 - w) + self.P[rows[:, None], j] * w
        c = cap(o, visible_farthest(self.field, o, cands, self.rr), self.L)
        near_end = (self.total - s0) <= self.L
        seek = carrot_of(o, goals, self.L)
        use_seek = (~self.has) | near_end
        return torch.where(use_seek[:, None], seek, c)


def resample(pts: np.ndarray, step: float) -> np.ndarray:
    """A polyline's points every ``step`` along it, its ends kept."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    pts = pts[keep]
    if len(pts) < 2:
        return np.stack([pts[0], pts[0]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    m = max(1, int(np.ceil(s[-1] / step)))
    q = np.linspace(0.0, s[-1], m + 1)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


class Grid:
    """One world's planning grid: free where the SDF clears :data:`CLEAR_M`, in the scene's
    frame; cell ``(r, c)`` at ``bounds`` like ``planner.BeliefRoutePlanner``'s."""

    def __init__(self, scene, mpu=20.0):
        from scipy import ndimage

        self.scene = scene
        self.free = np.asarray(scene.phi) * mpu > CLEAR_M  # as b2_family_training routes
        self.occ = np.ascontiguousarray(~self.free, np.uint8)
        self.ny, self.nx = self.free.shape
        self.bounds = [float(b) for b in scene.bounds]
        x0, y0, x1, y1 = self.bounds
        self.cell_m = 0.5 * ((x1 - x0) / (self.nx - 1) + (y1 - y0) / (self.ny - 1))
        self.labels, _ = ndimage.label(self.free)
        # Each cell's nearest free cell (itself when free).
        _, (ir, ic) = ndimage.distance_transform_edt(self.occ, return_indices=True)
        self.snap = (ir * self.nx + ic).ravel()

    def to_world(self, n_xy):
        """Normalized ``[.., 2]`` -> world metres."""
        cx, cy = self.scene.center
        return n_xy / float(self.scene.scale) + np.array([cx, cy])

    def to_norm(self, w_xy):
        cx, cy = self.scene.center
        return (np.asarray(w_xy, np.float64) - np.array([cx, cy])) * float(self.scene.scale)

    def cell(self, w_xy):
        """World metres ``[n, 2]`` -> ``(r, c)`` int arrays, the nearest cell centre."""
        x0, y0, x1, y1 = self.bounds
        c = np.clip(np.rint((w_xy[:, 0] - x0) / (x1 - x0) * (self.nx - 1)), 0, self.nx - 1)
        r = np.clip(np.rint((w_xy[:, 1] - y0) / (y1 - y0) * (self.ny - 1)), 0, self.ny - 1)
        return r.astype(np.int64), c.astype(np.int64)

    def cell_xy(self, flat):
        """Flat cell indices -> world metres ``[.., 2]``."""
        x0, y0, x1, y1 = self.bounds
        r, c = np.divmod(np.asarray(flat), self.nx)
        return np.stack(
            [x0 + c / (self.nx - 1) * (x1 - x0), y0 + r / (self.ny - 1) * (y1 - y0)], -1
        )

    def routed(self, s_w, g_w):
        """Per pair: start and goal in one free region (``b2_family_training routes``' test)."""
        a = self.labels[self.cell(s_w)]
        b = self.labels[self.cell(g_w)]
        return (a > 0) & (a == b)

    def graph(self):
        """The grid's free cells as an undirected graph: 4 neighbours at 1 cell, 4 diagonals at
        √2 where both cells beside the diagonal are free (``planner.astar``'s moves)."""
        from scipy.sparse import coo_matrix

        H, W, f = self.ny, self.nx, self.free
        idx = np.arange(H * W).reshape(H, W)
        a, b, w = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r0 = slice(0, H - dr)
            r1 = slice(dr, H)
            c0 = slice(max(0, -dc), W - max(0, dc))
            c1 = slice(max(0, dc), W - max(0, -dc))
            ok = f[r0, c0] & f[r1, c1]
            if dr and dc:
                ok &= f[r1, c0] & f[r0, c1]
            a.append(idx[r0, c0][ok])
            b.append(idx[r1, c1][ok])
            w.append(np.full(int(ok.sum()), np.sqrt(2.0) if dr and dc else 1.0))
        a, b, w = np.concatenate(a), np.concatenate(b), np.concatenate(w)
        return coo_matrix((w, (a, b)), shape=(H * W, H * W)).tocsr()


class FieldCarrot:
    """The carrot down each row's cost to go (Dijkstra from its goal's cell over
    :class:`Grid`), walked from the agent's cell every tick. A row whose cell cannot reach its
    goal drives the seek carrot. See the module docstring."""

    def __init__(self, grid: Grid, field, goals, *, scale, rr):
        import torch
        from scipy.sparse.csgraph import dijkstra

        self.grid, self.field, self.rr = grid, field, float(rr)
        self.scale = float(scale)
        self.L = LOOKAHEAD_M * scale
        g_w = grid.to_world(goals.cpu().numpy().astype(np.float64))
        gr, gc = grid.cell(g_w)
        src = grid.snap[gr * grid.nx + gc]
        dist, pred = dijkstra(grid.graph(), directed=False, indices=src, return_predecessors=True)
        self.dist = torch.from_numpy(dist)  # [n, H*W], cells
        self.pred = torch.from_numpy(pred.astype(np.int64))  # the next cell toward the goal
        self.snap = torch.from_numpy(grid.snap.astype(np.int64))
        xy = grid.to_norm(grid.cell_xy(np.arange(grid.ny * grid.nx)))
        self.xy = torch.from_numpy(xy).to(goals.dtype)  # [H*W, 2] normalized
        self.L_cells = LOOKAHEAD_M / grid.cell_m
        # Enough hops to go L_cells of cost along 1-cell moves.
        self.hops = int(np.ceil(self.L_cells)) + 1

    def __call__(self, o, goals):
        import torch

        from grl_snam.tools.sdf_eval import carrot_of

        n = o.shape[0]
        rows = torch.arange(n)
        g = self.grid
        w = o.detach().cpu().numpy().astype(np.float64)
        r, c = g.cell(g.to_world(w))
        cur = self.snap[torch.from_numpy(r * g.nx + c)]
        d0 = self.dist[rows, cur]
        walk = [cur]
        for _ in range(self.hops):
            nxt = self.pred[rows, cur]
            ok = nxt >= 0
            nxt = torch.where(ok, nxt, cur)
            ok &= (d0 - self.dist[rows, nxt]) <= self.L_cells
            cur = torch.where(ok, nxt, cur)
            walk.append(cur)
        walk = torch.stack(walk, 1)  # [n, hops + 1]
        drop = d0[:, None] - self.dist[rows[:, None], walk]  # cells gone down the field
        frac = torch.arange(CANDIDATES, 0, -1, dtype=drop.dtype) / CANDIDATES
        k = ((drop[:, None, :] <= self.L_cells * frac[None, :, None]).sum(-1) - 1).clamp(min=1)
        k = k.clamp(max=walk.shape[1] - 1)
        cands = self.xy[walk[rows[:, None], k]]  # [n, M, 2]
        c = cap(o, visible_farthest(self.field, o, cands, self.rr), self.L)
        seek = carrot_of(o, goals, self.L)
        use_seek = torch.isinf(d0) | (d0 * g.cell_m <= LOOKAHEAD_M)
        return torch.where(use_seek[:, None], seek, c)


class Blocks:
    """Several carrot functions, each over its own block of rows (``None``: the seek carrot)."""

    def __init__(self, fns, n, carrot):
        self.fns, self.n, self.carrot = fns, n, carrot

    def __call__(self, o, goals):
        import torch

        from grl_snam.tools.sdf_eval import carrot_of

        out = []
        for k, fn in enumerate(self.fns):
            sl = slice(k * self.n, (k + 1) * self.n)
            out.append(carrot_of(o[sl], goals[sl], self.carrot) if fn is None
                       else fn(o[sl], goals[sl]))  # fmt: skip
        return torch.cat(out, 0)


# --------------------------------------------------------------------------- score


def plan_routes(grid: Grid, s_w, g_w, kind):
    """Per pair, the planner's route in world metres (``[K, 2]``, the start and goal themselves at
    its ends), or ``None`` (no route)."""
    from grl_snam import planner, route

    out = []
    if kind == "astar":
        bp = planner.BeliefRoutePlanner(grid.bounds, grid.free.shape, inflate_cells=0)
    if kind == "hybrid":
        import pycvc

        from grl_snam.nav import SdfNavigator

        v = SdfNavigator.VEHICLE_DEFAULTS
        wall = np.ascontiguousarray(np.asarray(grid.scene.phi) < 0.0, np.uint8)  # sim_world's occ
        car = {"min_radius": v["L"] / float(grid.scene.scale) / np.tan(v["delta_max"]),
               "disc_offsets": [], "disc_radius": CLEAR_M, "reverse": False}  # fmt: skip
    for s, g in zip(s_w, g_w, strict=True):
        if kind == "astar":
            r = bp.plan(grid.occ, tuple(s), tuple(g))
        elif kind == "hybrid":
            h = float(np.arctan2(g[1] - s[1], g[0] - s[0]))
            res = pycvc.nav_plan_vehicle_route(wall, *grid.bounds, float(s[0]), float(s[1]), h,
                                               float(g[0]), float(g[1]), car, {})  # fmt: skip
            r = [tuple(p[:2]) for p in np.asarray(res["poses"])] if res["reached"] else None
        else:
            r = route.plan_clearance_route(grid.occ, grid.bounds, [tuple(s), tuple(g)],
                                           close_loop=False, d_safe=STANDOFF_M / grid.cell_m,
                                           gamma=STANDOFF_GAMMA)  # fmt: skip
        if not r:
            out.append(None)
            continue
        out.append(np.concatenate([[s], np.asarray(r, np.float64), [g]]))
    return out


def carrots(arms, grid, ws, s, g, routes, scale, rr):
    """The arms' carrot functions for one world's pairs, in ``arms``' order."""
    fns = []
    for a in arms:
        if a == "seek":
            fns.append(None)
        elif a == "field":
            fns.append(FieldCarrot(grid, ws.scene.field, g, scale=scale, rr=rr))
        else:
            rn = [None if r is None else grid.to_norm(r) for r in routes[a]]
            fns.append(RouteCarrot(ws.scene.field, rn, g, scale=scale, rr=rr))
    return fns


def native_drive(cvcnav, ws, grid, s, g, route, drive, ticks: int) -> dict:
    """The pairs on libcvc's ``sim_world`` as B2 drives them (``b2_family_training.native_drive``),
    with ``route_follower`` on ``route[i]`` (world metres) for each pair that has one (``route``
    ``None``: none). Arrival is within ``reach_tol`` of the pair's own goal at any tick.
    Per pair: reached, penetration ticks (nav_stats', the whole run), the gap left, path,
    closest clearance, the tick it arrived."""
    import pycvc

    from grl_snam import nav_native
    from grl_snam.nav import SdfNavigator

    scene = ws.scene
    occ = np.ascontiguousarray(scene.phi < 0.0, np.uint8)
    rows, cols = occ.shape
    mnx, mny, mxx, mxy = scene.bounds
    v = SdfNavigator.VEHICLE_DEFAULTS
    o = np.ascontiguousarray(s.cpu().numpy(), np.float32)
    gn = np.ascontiguousarray(g.cpu().numpy(), np.float32)
    n = o.shape[0]
    h = pycvc.nav_sim_world_create(
        occ, occ, cvcnav, o, gn, np.ones((n, 3), np.float32), rows, cols, mnx, mny, mxx, mxy,
        scene.center[0], scene.center[1], scene.scale, 60.0, 240, 2 * np.pi,
        drive["rr"], drive["d_hat"], drive["dt"], drive["vmax"], v["L"], v["delta_max"],
        v["a_max"], v["a_lat_max"], v["k_steer"], int(drive["nsub"]),
        int(bool(v["allow_reverse"])), drive["reach_tol"], 4, 1, 2.2, -1.4, 8.0, 1, 0.5, 0.15,
        4.0,
    )  # fmt: skip
    world = nav_native.NativeSimWorld(h, n)
    world.set_plant(None)
    world.begin_nav_stats(scene_id=ws.world.short, seed=0, checkpoint="arm")
    follow = None
    if route is not None:
        follow = pycvc.nav_route_follower_create(h, {})
        for i, r in enumerate(route):
            if r is None:
                continue
            d = resample(r, ROUTE_STEP_M)
            head = np.arctan2(np.diff(d[:, 1]), np.diff(d[:, 0]))
            poses = np.column_stack([d, np.append(head, head[-1]), np.zeros(len(d))])
            pycvc.nav_route_follower_set(follow, i, poses)
    gw = grid.to_world(gn.astype(np.float64))
    reach_m = drive["reach_tol"] / float(scene.scale)
    arrived = np.zeros(n, bool)
    t_goal = np.full(n, ticks)
    for t in range(int(ticks)):
        if follow is not None:
            pycvc.nav_route_follower_apply(follow)
        world.step(1)  # one thread, as B2 (the same outcomes as a pool, without one a tick)
        pos = world.snapshot()[0]
        now = np.hypot(pos[:, 0] - gw[:, 0], pos[:, 1] - gw[:, 1]) <= reach_m
        t_goal = np.where(now & ~arrived, t + 1, t_goal)
        arrived |= now
        if arrived.all():
            break
    pos = world.snapshot()[0]
    veh = world.nav_stats()["per_vehicle"]
    out = {"reached": arrived, "ticks_to_goal": t_goal,
           "gap_m": np.hypot(pos[:, 0] - gw[:, 0], pos[:, 1] - gw[:, 1])}  # fmt: skip
    for key, src in (("pen_ticks", "penetration_steps"), ("path_m", "total_path_m"),
                     ("min_clear_m", "min_clearance_m")):  # fmt: skip
        out[key] = np.array([float(r.get(src, np.nan)) for r in veh])
    return out


def seek_arms(arms, model, grid, ws, s, g, routes, drive, scale, rec, meta, verified) -> list:
    """Every arm on one world's pairs in one seek drive, each arm's carrot on its own block of
    rows. One arm, drawn per world, is driven alone again and must give the same, bit for bit
    (its name goes on ``verified``). Per arm the drive's arrays."""
    import torch

    from grl_snam.tools import sdf_eval

    n, K, rr = len(s), len(arms), drive["rr"]
    fns = carrots(arms, grid, ws, s, g, routes, scale, rr)
    with torch.no_grad():
        d = sdf_eval.seek_drive(model, ws.scene, s.repeat(K, 1), g.repeat(K, 1),
                                carrot_fn=Blocks(fns, n, drive["carrot"]), **drive)  # fmt: skip
    got = [{k: np.asarray(v)[a * n : (a + 1) * n] for k, v in d.items()} for a in range(K)]
    rng = np.random.default_rng([int(meta["pair_seed"]), int(rec["id"][:8], 16)])
    k = int(rng.integers(0, K))
    fn = carrots([arms[k]], grid, ws, s, g, routes, scale, rr)[0]
    with torch.no_grad():
        e = sdf_eval.seek_drive(model, ws.scene, s, g, carrot_fn=fn, **drive)
    for key in ("reached", "gap_m", "pen_ticks", "path_m"):
        if not np.array_equal(np.asarray(e[key]), got[k][key]):
            raise RuntimeError(f"world {rec['id'][:12]}: arm {arms[k]} batched and alone differ")
    verified.append(arms[k])
    return got


def score_cmd(args) -> int:
    import b2_family_training as B
    import torch

    from grl_snam import worlds as W
    from grl_snam.tools import sdf_eval

    torch.set_num_threads(1)
    t0 = time.time()
    z = np.load(args.pairs_npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    native = args.scorer == "native"
    b2_best = z[f"{args.scorer}_clean"][list(z[f"{args.scorer}_arms"]).index("best")]
    split, test, names = B.role_worlds(args.split, args.role)
    by_id = {w.id: w for w in test.worlds}
    scale = 1.0 / 20.0
    ticks = int(args.ticks or (3000 if native else 1000))
    drive = B.drive_settings(scale, 1000 if native else ticks)
    rr = drive["rr"]
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=rr, cache=args.cache, keep=2,
                           log=lambda *a: None)  # fmt: skip
    model = B.load_arm(BEST)
    arms = list(NATIVE_ARMS if native else ARMS)
    if native:
        import tempfile

        from grl_snam.tools.coef_export import write_coef_mlp

        cvcnav = os.path.join(tempfile.mkdtemp(prefix="planner-native-"), "best.cvcnav")
        write_coef_mlp(model, cvcnav)
    b2_ticks = 3000 if native else 1000
    keys = ("reached", "clean", "pen_ticks", "gap_m", "min_clear_m", "path_m", "ticks_to_goal",
            "routed", "route_m")  # fmt: skip
    vals = {a: {k: [] for k in keys} for a in arms}
    recs, starts_m, goals_m, pair_world, pair_index, verified = [], [], [], [], [], []
    mine = [i for i in range(len(meta["worlds"])) if i % args.chunks == args.chunk]
    if args.max_worlds:
        mine = mine[: args.max_worlds]
    for j, i in enumerate(mine):
        rec = meta["worlds"][i]
        ws = scenes(by_id[rec["id"]])
        if ws.digest != rec["digest"]:
            raise ValueError(
                f"world {rec['id'][:12]}: digest {ws.digest[:12]}, B2's {rec['digest'][:12]}"
            )
        idx = np.flatnonzero(z["pair_world"] == i)
        s, g = W.world_pairs(ws, len(idx), int(meta["pair_seed"]), rr=rr, pair_m=W.PAIR_M)
        grid = Grid(ws.scene)
        s_w, g_w = grid.to_world(s.cpu().numpy().astype(np.float64)), grid.to_world(
            g.cpu().numpy().astype(np.float64))  # fmt: skip
        if not (np.allclose(s_w, z["starts_m"][idx], atol=1e-3)
                and np.allclose(g_w, z["goals_m"][idx], atol=1e-3)):  # fmt: skip
            raise ValueError(f"world {rec['id'][:12]}: the pairs drawn are not B2's")
        routes = {a: plan_routes(grid, s_w, g_w, a) for a in ("astar", "clearance", "hybrid")}
        routed = grid.routed(s_w, g_w)
        n = len(idx)
        if native:
            got = [native_drive(cvcnav, ws, grid, s, g, routes.get(a), drive, ticks) for a in arms]
        else:
            got = seek_arms(arms, model, grid, ws, s, g, routes, drive, scale, rec, meta, verified)
        for a, arm in enumerate(arms):
            dd = got[a]
            dd["clean"] = sdf_eval.clean_reach(dd)
            if arm == "seek" and ticks == b2_ticks and not np.array_equal(
                    dd["clean"].astype(np.uint8), b2_best[idx]):  # fmt: skip
                raise RuntimeError(f"world {rec['id'][:12]}: seek is not B2's {args.scorer} best")
            if arm in routes:
                dd["routed"] = np.array([r is not None for r in routes[arm]])
                dd["route_m"] = np.array([0.0 if r is None else float(
                    np.linalg.norm(np.diff(r, axis=0), axis=1).sum()) for r in routes[arm]])  # fmt: skip
            else:
                dd["routed"] = routed  # b2_family_training routes' test
                dd["route_m"] = np.zeros(n)
            for key in keys:
                vals[arm][key].append(np.asarray(dd[key], np.float64))
        recs.append(dict(rec, pairs=n))
        starts_m.append(s_w.astype(np.float32))
        goals_m.append(g_w.astype(np.float32))
        pair_world.append(np.full(n, j, np.int32))
        pair_index.append(idx.astype(np.int32))
        print(f"world {rec['id'][:12]} ({rec['family_name']}): {n} pairs, "
              + ", ".join(f"{a} {vals[a]['clean'][-1].mean():.2f}" for a in arms)
              + f" ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    out = {"meta": json.dumps({
        "scorer": f"{args.scorer}{ticks}", "ticks": ticks, "role": args.role, "chunk": args.chunk,
        "chunks": args.chunks, "pairs_npz": args.pairs_npz, "pair_seed": meta["pair_seed"],
        "splits": {B.family_name(p): {"path": p} for p in args.split},
        "worlds": recs, "arms": {a: BEST for a in arms}, "metres_per_unit": 20.0,
        "drive": {k: v for k, v in drive.items() if k != "ticks"}, "verified": verified,
        "planner": {"clear_m": CLEAR_M, "standoff_m": STANDOFF_M, "standoff_gamma": STANDOFF_GAMMA,
                    "lookahead_m": LOOKAHEAD_M, "candidates": CANDIDATES, "los_points": LOS_POINTS,
                    "window_m": WINDOW_M, "route_step_m": ROUTE_STEP_M},
    })}  # fmt: skip
    out["pair_world"] = np.concatenate(pair_world)
    out["pair_index"] = np.concatenate(pair_index)
    out["starts_m"] = np.concatenate(starts_m)
    out["goals_m"] = np.concatenate(goals_m)
    for a in arms:
        for key in keys:
            out[f"arm.{a}.{key}"] = np.concatenate(vals[a][key])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"chunk {args.chunk}/{args.chunks}: {len(mine)} worlds, {len(out['pair_world'])} pairs "
          f"({time.time() - t0:.0f}s)")  # fmt: skip
    return 0


# --------------------------------------------------------------------------- ceiling


def ceiling_cmd(args) -> int:
    """Per pair of ``pairs.npz``: start and goal in one free region of the grid where the SDF
    clears each of ``--clear`` metres (``b2_family_training routes``' test at 3 m; at 1.5 m, the
    penetration line, a route no clean drive can beat). Per family, the share routed at each."""
    import b2_family_training as B
    from scipy import ndimage

    from grl_snam import worlds as W

    z = np.load(args.pairs_npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    split, test, _ = B.role_worlds(args.split, "test")
    by_id = {w.id: w for w in test.worlds}
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=CLEAR_M / 20.0, cache=args.cache,
                           keep=1, log=lambda *a: None)  # fmt: skip
    n = len(z["pair_world"])
    routed = {c: np.zeros(n, bool) for c in args.clear}
    fam = np.empty(n, object)
    for i, rec in enumerate(meta["worlds"]):
        ws = scenes(by_id[rec["id"]])
        if ws.digest != rec["digest"]:
            raise ValueError(f"world {rec['id'][:12]}: digest mismatch")
        grid = Grid(ws.scene)
        idx = np.flatnonzero(z["pair_world"] == i)
        fam[idx] = rec["family_name"]
        s_c, g_c = grid.cell(z["starts_m"][idx]), grid.cell(z["goals_m"][idx])
        phi_m = np.asarray(ws.scene.phi) * 20.0
        for c in args.clear:
            lab, _ = ndimage.label(phi_m > c)
            a, b = lab[s_c], lab[g_c]
            routed[c][idx] = (a > 0) & (a == b)
    out = {}
    for f in ["all", *sorted(set(fam))]:
        keep = np.ones(n, bool) if f == "all" else fam == f
        out[f] = {f"{c:g}": float(routed[c][keep].mean()) for c in args.clear}
        print(f"{f}: " + ", ".join(f"routed at {c:g} m {100 * v:.1f}%" for c, v in
                                   zip(args.clear, out[f].values(), strict=True)))  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if args.npz:
        np.savez_compressed(args.npz, clear_m=np.array(args.clear),
                            routed=np.stack([routed[c] for c in args.clear]).astype(np.uint8))  # fmt: skip
    return 0


# --------------------------------------------------------------------------- report


def report_cmd(args) -> int:
    import b2_family_training as B

    sc = B.Scored(glob.glob(os.path.join(args.dir, "*.npz")))
    z = np.load(args.pairs_npz, allow_pickle=False)
    pidx = np.concatenate([np.load(p)["pair_index"] for p in sorted(glob.glob(
        os.path.join(args.dir, "*.npz")))])  # fmt: skip
    nat = z["native_clean"][list(z["native_arms"]).index("best")][pidx] > 0
    b2 = z["seek_clean"][list(z["seek_arms"]).index("best")][pidx] > 0
    arms = [a for a in ARMS if a in sc.arms]
    clean = {a: sc.get(a, "clean") > 0 for a in arms}
    ticks = int(sc.metas[0]["ticks"])
    native = sc.metas[0]["scorer"].startswith("native")
    if ticks == (3000 if native else 1000) and not np.array_equal(
        clean["seek"], nat if native else b2
    ):
        raise SystemExit("seek is not B2's best")
    routed = sc.get("field" if "field" in arms else "seek", "routed") > 0
    drive = sc.metas[0]["drive"]
    mpu = float(sc.metas[0]["metres_per_unit"])
    budget_m = drive["vmax"] * mpu * drive["dt"] * ticks  # metres at full speed in the time
    route_m = sc.get("astar", "route_m")
    fam_of = sc.world_family[sc.pair_world]
    out = {"pairs": sc.N, "worlds": len(sc.worlds), "ticks": ticks, "budget_m": budget_m,
           "planner": sc.metas[0]["planner"], "families": {}, "vs_seek": {}}  # fmt: skip
    lines = [f"{sc.metas[0]['scorer']}: {sc.N} pairs on {len(sc.worlds)} worlds, {ticks} ticks "
             f"(full speed covers {budget_m:.0f} m)"]  # fmt: skip
    for f, fam in enumerate([None, *sc.families]):
        keep = np.ones(sc.N, bool) if fam is None else fam_of == f - 1
        miss = keep & ~clean["seek"]
        row = {"pairs": int(keep.sum()), "levels": {a: float(clean[a][keep].mean()) for a in arms}}
        row["oracle"] = float(np.any([clean[a] for a in arms], 0)[keep].mean())
        row["oracle_planners"] = float(
            np.any([clean[a] for a in arms if a != "seek"], 0)[keep].mean()
        )
        row["missed"] = int(miss.sum())
        cls = {"no_route": miss & ~routed, "escape": miss & routed & nat,
               "neither": miss & routed & ~nat}  # fmt: skip
        row["missed_classes"] = {c: int(m.sum()) for c, m in cls.items()}
        row["missed_reached"] = {a: {c: int((m & clean[a]).sum()) for c, m in cls.items()}
                                 for a in arms if a != "seek"}  # fmt: skip
        row["lost"] = {
            a: int((keep & clean["seek"] & ~clean[a]).sum()) for a in arms if a != "seek"
        }
        nobody = miss & routed & ~np.any([clean[a] for a in arms], 0)
        # The ceiling: a route at 3 m, and A*'s (string-pulled, about the shortest) no longer
        # than the drive covers at full speed in its time. What each arm leaves under it.
        in_time = keep & routed & (route_m > 0) & (route_m <= budget_m)
        row["routed"] = float((keep & routed).sum() / keep.sum())
        row["routed_in_time"] = float(in_time.sum() / keep.sum())
        row["left_under_ceiling"] = {
            a: float((in_time & ~clean[a]).sum() / keep.sum()) for a in arms
        }
        row["routed_missed_by_all"] = int(nobody.sum())
        row["routed_missed_by_all_too_long"] = int((nobody & (route_m > budget_m)).sum())
        row["routed_missed_by_all_route_m"] = (
            [float(x) for x in np.percentile(route_m[nobody], [10, 50, 90])] if nobody.any() else []
        )
        row["routed_reached_route_m"] = (
            [float(x) for x in np.percentile(route_m[keep & routed & clean["astar"]], [10, 50, 90])]
            if (keep & routed & clean["astar"]).any() else []
        )  # fmt: skip
        out["families"]["all" if fam is None else fam] = row
        lines.append(f"{'all' if fam is None else fam}: " + ", ".join(
            f"{a} {100 * v:.1f}%" for a, v in row["levels"].items())
            + f", oracle {100 * row['oracle']:.1f}%; missed {row['missed']} "
            + str(row["missed_classes"]) + "; reached of them " + "; ".join(
                f"{a} {sum(v.values())} {v}" for a, v in row["missed_reached"].items())
            + f"; lost {row['lost']}; ceiling {100 * row['routed_in_time']:.1f}% (routed "
            + f"{100 * row['routed']:.1f}%), left under it " + ", ".join(
                f"{a} {100 * v:.1f}" for a, v in row["left_under_ceiling"].items())
            + f"; routed and missed by all {row['routed_missed_by_all']} "
            f"(longer than {budget_m:.0f} m: {row['routed_missed_by_all_too_long']})")  # fmt: skip
    for a in arms:
        if a == "seek":
            continue
        ra, rb = sc.get(a, "clean")[None, :], sc.get("seek", "clean")[None, :]
        r = B.compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed)
        r["by_family"] = {fam: B.compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed,
                                         families={f}) for f, fam in enumerate(sc.families)}  # fmt: skip
        out["vs_seek"][a] = r
        lines.append(f"{a} - seek: {100 * r['mean']:+.2f} pts [{100 * r['ci'][0]:+.2f}, "
                     f"{100 * r['ci'][1]:+.2f}]; " + ", ".join(
                         f"{fam} {100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.1f}, "
                         f"{100 * x['ci'][1]:+.1f}]" for fam, x in r["by_family"].items()))  # fmt: skip
    for a, b in args.pair or []:
        ra, rb = sc.get(a, "clean")[None, :], sc.get(b, "clean")[None, :]
        r = B.compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed)
        out.setdefault("pairs_compared", {})[f"{a}-{b}"] = r
        lines.append(f"{a} - {b}: {100 * r['mean']:+.2f} pts [{100 * r['ci'][0]:+.2f}, "
                     f"{100 * r['ci'][1]:+.2f}]")  # fmt: skip
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if args.pairs_out:
        # Per pair, in pairs.npz's order: each arm's clean reach and reach (uint8, [arms, N]),
        # whether the pair has a route at 3 m, and each planned arm's route length (m, 0 = none).
        order = np.argsort(pidx)
        if not np.array_equal(pidx[order], np.arange(len(pidx))):
            raise SystemExit("the chunks do not cover pairs.npz's pairs once each")
        exp = {"arms": np.array(arms), "routed": routed[order].astype(np.uint8),
               "clean": np.stack([clean[a][order] for a in arms]).astype(np.uint8),
               "reached": np.stack([sc.get(a, "reached")[order] > 0 for a in arms]).astype(np.uint8),
               "meta": json.dumps({"scorer": sc.metas[0]["scorer"], "ticks": ticks,
                                   "pairs_npz": args.pairs_npz, "planner": sc.metas[0]["planner"]})}  # fmt: skip
        for a in arms:
            if a in ("astar", "clearance", "hybrid"):
                exp[f"route_m_{a}"] = sc.get(a, "route_m")[order].astype(np.float32)
        np.savez_compressed(args.pairs_out, **exp)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="every arm on a chunk of B2's test worlds")
    s.add_argument("--split", action="append", required=True)
    s.add_argument("--role", default="test")
    s.add_argument("--pairs-npz", default=PAIRS_NPZ)
    s.add_argument("--scorer", choices=("seek", "native"), default="seek")
    s.add_argument("--ticks", type=int, help="seek 1000, native 3000 (default, B2's)")
    s.add_argument("--chunk", type=int, required=True)
    s.add_argument("--chunks", type=int, required=True)
    s.add_argument("--max-worlds", type=int, default=0, help="only the first N of the chunk")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    r = sub.add_parser("report", help="levels, each arm - seek, where B2's misses went")
    r.add_argument("dir")
    r.add_argument("--pairs-npz", default=PAIRS_NPZ)
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--boot-seed", type=int, default=0)
    r.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"),
                   help="also compare arm A with arm B")  # fmt: skip
    r.add_argument("--json")
    r.add_argument("--pairs-out", help="per pair outcomes, in pairs.npz's order, to this npz")
    c = sub.add_parser("ceiling", help="which pairs have a route at each clearance")
    c.add_argument("--split", action="append", required=True)
    c.add_argument("--pairs-npz", default=PAIRS_NPZ)
    c.add_argument("--clear", type=float, nargs="+", default=[3.0, 2.0, 1.5], help="metres")
    c.add_argument("--cache", required=True)
    c.add_argument("--json")
    c.add_argument("--npz")
    args = ap.parse_args(argv)
    return {"score": score_cmd, "report": report_cmd, "ceiling": ceiling_cmd}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
