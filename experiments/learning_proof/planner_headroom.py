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

Under fog (doc §6, ``--arms seek,clearance,fog,fog_every10,fog_30m``), ``fog`` is
``clearance``'s planner on what each agent has seen of the walls, replanned when the route ahead
is blocked (:class:`FogCarrot`); ``fog_every10`` also replans every 10 ticks, ``fog_30m`` sees
30 m instead of 60. ``clearance`` there must give P0's per pair outcomes (``pairs_seek.npz``).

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
    python experiments/learning_proof/planner_headroom.py score ... --arms seek,clearance,fog,\
        fog_every10,fog_30m --chunk 0 --chunks 20 --cache $CACHE --out fog/0.npz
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

#: The arms, in their row order in a drive, and those ``sim_world`` drives (P0). ``fog`` is the
#: ``clearance`` planner under fog (:class:`FogCarrot`), driven with ``--arms``.
ARMS = ("seek", "astar", "clearance", "field", "hybrid")
NATIVE_ARMS = ("seek", "astar", "clearance", "hybrid")
ALL_ARMS = (*ARMS, "fog", "fog_every10", "fog_30m")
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
#: Under fog (doc §6, :class:`FogCarrot`): each agent's sensor is ``sim_world``'s own
#: (``native_drive``'s): its range (m) and rays, all round. A row whose belief has no route plans
#: again this many ticks later.
FOG_RANGE_M = 60.0
FOG_RAYS = 240
FOG_RETRY_TICKS = 10
#: The fog arms: (sensor range m, also plan every this many ticks; 0: only when the route ahead is
#: blocked). ``fog`` is the measurement; the others are descriptive: replanning more often, and a
#: shorter sensor.
FOG_VARIANTS = {"fog": (FOG_RANGE_M, 0), "fog_every10": (FOG_RANGE_M, 10), "fog_30m": (30.0, 0)}
#: The fog run's arms: no route, the route on the true map, the same planner on belief.
FOG_ARMS = ("seek", "clearance", *FOG_VARIANTS)
#: Per pair keys only the fog arm has (:meth:`FogCarrot.stats`).
FOG_KEYS = ("replans", "retries", "unrouted_ticks", "first_route_m", "seen")
#: The best constant (B0, B2).
BEST = "const:1,0.375,0.0001"
PAIRS_NPZ = "docs/learning-validation/b2/pairs.npz"
#: P0's per pair outcomes on the seek drive (its ``clearance`` must reproduce them).
P0_PAIRS_NPZ = "docs/learning-validation/planner/pairs_seek.npz"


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
        self.step = ROUTE_STEP_M * scale
        self.goals = goals
        n = len(routes)
        self.has = torch.tensor([r is not None for r in routes])
        self.dense = [self._dense(i, r) for i, r in enumerate(routes)]
        self._pad()
        self.prog = torch.zeros(n, dtype=torch.int64)
        self.W = int(np.ceil(WINDOW_M / ROUTE_STEP_M)) + 1

    def _dense(self, i, r):
        """Row ``i``'s route resampled every :data:`ROUTE_STEP_M`, or its goal twice (none)."""
        if r is None:
            g = self.goals[i].cpu().numpy().astype(np.float64)
            return np.stack([g, g])
        return resample(np.asarray(r, np.float64), self.step)

    def _pad(self):
        import torch

        n, K = len(self.dense), max(len(d) for d in self.dense)
        P = np.zeros((n, K, 2))
        S = np.zeros((n, K))
        for i, d in enumerate(self.dense):
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
            P[i, : len(d)], P[i, len(d) :] = d, d[-1]
            S[i, : len(d)], S[i, len(d) :] = s, s[-1]
        self.P = torch.from_numpy(P).to(self.goals.dtype)
        self.S = torch.from_numpy(S).to(self.goals.dtype)
        self.total = self.S[:, -1]
        self.K = K

    def set_routes(self, new: dict):
        """A replan: each row in ``new`` (``{row: route or None}``, as the constructor's) follows
        its new route from its start."""
        for i, r in new.items():
            self.dense[i] = self._dense(i, r)
            self.has[i] = r is not None
            self.prog[i] = 0
        if new:
            self._pad()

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

    def blocked_of(self, walls):
        """The planning grid's blocked cells for these walls (``[ny, nx]`` bool): the cells the
        walls do not clear by :data:`CLEAR_M`. At 2 m cells, a wall within 3 m of a cell's centre is
        in its 3 x 3 neighbourhood; :class:`FogCarrot` checks per world that the true walls give
        :attr:`occ`."""
        from scipy import ndimage

        return ndimage.binary_dilation(walls, structure=np.ones((3, 3), bool))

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


class FogCarrot:
    """``clearance``'s route planned on what each row has seen of the walls, not on the truth, and
    planned again when what it sees blocks the route ahead (doc §6).

    - Each row has its own belief, ``grl_snam.belief``'s log-odds occupancy, unknown everywhere at
      the start. Every tick, each row that has not arrived senses the true walls (the cells where
      the SDF is below 0, ``sim_world``'s occupancy) from where it is, with ``sim_world``'s own
      sensor (``nav_native.sense_batch``: :data:`FOG_RANGE_M`, :data:`FOG_RAYS` rays all round,
      each ray stopped by the first wall).
    - The believed walls are the belief's occupancy under its optimistic policy, unknown free
      (``BeliefGrid.to_occupancy``). The planning grid is :class:`Grid`'s test on them, free where
      they clear :data:`CLEAR_M` (:meth:`Grid.blocked_of`).
    - The route is ``route.plan_clearance_route``'s on that grid, from the agent to its goal (the
      12 m standoff at 1.5 a cell), followed by :class:`RouteCarrot`. It is planned after the
      first sense, and again from where the agent is whenever a cell of the route ahead of the
      follower's progress is blocked on the planning grid of the belief it has now
      (``BeliefRoutePlanner.route_valid``'s test; the route's cells are neighbours, so their line
      of sight is the cells themselves).
    - No route on the belief: the seek carrot, and a new plan every :data:`FOG_RETRY_TICKS` ticks.
    - ``every`` > 0 also plans every ``every`` ticks, whatever the belief (``fog_every10``), and
      ``range_m`` is the sensor's (``fog_30m``).
    - The drive's SDF stays the truth, and so does the follower's line of sight (36 m at most,
      inside the sensor's range).

    :meth:`stats` gives per row the replans, the plans without a route, the ticks driven without
    one, the first route's length (m) and the share of the world seen."""

    def __init__(self, grid: Grid, field, starts, goals, *, scale, rr, reach_tol,
                 range_m=FOG_RANGE_M, every=0):  # fmt: skip
        from grl_snam import belief, nav_native

        if not nav_native.HAS_SENSE_BATCH:
            raise RuntimeError("the fog arm needs pycvc's nav_sense_batch")
        self.grid = grid
        self.range_m, self.every = float(range_m), int(every)
        n = int(starts.shape[0])
        self.walls = np.ascontiguousarray(np.asarray(grid.scene.phi) < 0.0, np.uint8)
        if not np.array_equal(grid.blocked_of(self.walls.astype(bool)), grid.occ.astype(bool)):
            raise RuntimeError("the walls cleared by 3 m are not the planning grid")
        H, W = grid.ny, grid.nx
        self.lo = np.zeros((n, H, W), np.float32)
        self.vis = np.zeros((n, H, W), bool)
        self.seen = np.zeros((n, H, W), bool)
        self.ver = np.zeros(n, np.int32)
        self.bel = belief.BeliefGrid((1, 1), grid.bounds)  # its to_occupancy, on any logodds
        self.g_w = grid.to_world(goals.cpu().numpy().astype(np.float64))
        self.reach_tol = float(reach_tol)
        self.rc = RouteCarrot(field, [None] * n, goals, scale=scale, rr=rr)
        # Each row's route: its cells ([K, 2] (r, c)), their and the dense points' arc lengths.
        self.route_cells = [np.zeros((0, 2), np.int64)] * n
        self.arcs = [np.zeros(0)] * n
        self.q = [np.zeros(2)] * n
        self._pad()
        self.has = np.zeros(n, bool)
        self.next_try = np.zeros(n, np.int64)
        self.replans = np.zeros(n, np.int64)
        self.retries = np.zeros(n, np.int64)
        self.unrouted = np.zeros(n, np.int64)
        self.route_m = np.zeros(n)
        self.t = 0

    def believed_walls(self, lo):
        """``BeliefGrid.to_occupancy()`` (optimistic) on log-odds of any shape."""
        self.bel.logodds = lo
        return self.bel.to_occupancy()

    def _pad(self):
        n = len(self.route_cells)
        K = max(1, max(len(c) for c in self.route_cells))
        self.cells = np.zeros((n, K, 2), np.int64)
        self.arc = np.full((n, K), np.inf)
        for i, (c, a) in enumerate(zip(self.route_cells, self.arcs, strict=True)):
            self.cells[i, : len(c)], self.arc[i, : len(a)] = c, a

    def _plan(self, rows, o_w):
        """Plan each of ``rows`` from ``o_w`` (world m) on its belief now."""
        from grl_snam import route

        g = self.grid
        new = {}
        for i in rows:
            occ = np.ascontiguousarray(g.blocked_of(self.believed_walls(self.lo[i])), np.uint8)
            r = route.plan_clearance_route(occ, g.bounds, [tuple(o_w[i]), tuple(self.g_w[i])],
                                           close_loop=False, d_safe=STANDOFF_M / g.cell_m,
                                           gamma=STANDOFF_GAMMA)  # fmt: skip
            if self.t > 0:
                if self.has[i]:
                    self.replans[i] += 1
                else:
                    self.retries[i] += 1
            if not r:
                new[i], self.has[i] = None, False
                self.next_try[i] = self.t + FOG_RETRY_TICKS
                self.route_cells[i], self.arcs[i], self.q[i] = np.zeros((0, 2), np.int64), \
                    np.zeros(0), np.zeros(2)  # fmt: skip
                continue
            cw = np.asarray(r, np.float64)
            pts = g.to_norm(np.concatenate([[o_w[i]], cw, [self.g_w[i]]]))
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            m = len(resample(pts, self.rc.step))  # RouteCarrot's dense points, evenly along s
            self.q[i] = np.linspace(0.0, s[-1], m)
            self.route_cells[i] = np.stack(g.cell(cw), 1)
            self.arcs[i] = s[1:-1]
            if self.t == 0:
                self.route_m[i] = s[-1] / float(g.scene.scale)
            new[i], self.has[i] = pts, True
        self.rc.set_routes(new)
        if new:
            self._pad()

    def _blocked_ahead(self, rows):
        """Per row of ``rows``: a cell of its route from the follower's progress on is blocked on
        the planning grid of its belief now (a believed wall in the cell's 3 x 3)."""
        prog = self.rc.prog.numpy()
        q = np.array([self.q[i][min(int(prog[i]), len(self.q[i]) - 1)] for i in rows])
        arc = self.arc[rows]
        j0 = np.maximum((arc <= q[:, None]).sum(1) - 1, 0)
        ahead = (np.arange(arc.shape[1])[None, :] >= j0[:, None]) & np.isfinite(arc)
        H, W = self.grid.ny, self.grid.nx
        d = np.array([-1, 0, 1])
        r = np.clip(self.cells[rows, :, 0][..., None, None] + d[:, None], 0, H - 1)
        c = np.clip(self.cells[rows, :, 1][..., None, None] + d[None, :], 0, W - 1)
        lo = self.lo[np.asarray(rows)[:, None, None, None], r, c]  # [k, K, 3, 3]
        blocked = self.believed_walls(lo).any((-1, -2))
        return (blocked & ahead).any(1)

    def __call__(self, o, goals):
        from grl_snam import nav_native

        g = self.grid
        o_w = g.to_world(o.detach().cpu().numpy().astype(np.float64))
        live = ((goals - o).norm(dim=-1) >= self.reach_tol).cpu().numpy()  # an arrived row stays
        rows = np.flatnonzero(live)
        if len(rows):
            nav_native.sense_batch(self.walls, o_w[rows], np.zeros(len(rows)), self.lo, self.vis,
                                   self.seen, self.ver, rows.astype(np.int32), range_m=self.range_m,
                                   n_rays=FOG_RAYS, bounds=g.bounds, num_threads=1)  # fmt: skip
        if self.t == 0:
            self._plan(range(len(o_w)), o_w)
        else:
            stale = np.zeros(len(o_w), bool)
            routed = rows[self.has[rows]]
            if len(routed):
                stale[routed] = self._blocked_ahead(routed)
            retry = live & ~self.has & (self.t >= self.next_try)
            if self.every and self.t % self.every == 0:
                retry |= live
            self._plan(np.flatnonzero(stale | retry), o_w)
        self.unrouted += live & ~self.has
        self.t += 1
        return self.rc(o, goals)

    def stats(self) -> dict:
        return {"replans": self.replans.astype(np.float64),
                "retries": self.retries.astype(np.float64),
                "unrouted_ticks": self.unrouted.astype(np.float64),
                "first_route_m": self.route_m.copy(),
                "seen": self.seen.reshape(len(self.seen), -1).mean(1)}  # fmt: skip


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


def carrots(arms, grid, ws, s, g, routes, scale, rr, reach_tol=None):
    """The arms' carrot functions for one world's pairs, in ``arms``' order (``fog`` needs the
    drive's ``reach_tol``)."""
    fns = []
    for a in arms:
        if a == "seek":
            fns.append(None)
        elif a == "field":
            fns.append(FieldCarrot(grid, ws.scene.field, g, scale=scale, rr=rr))
        elif a in FOG_VARIANTS:
            rm, every = FOG_VARIANTS[a]
            fns.append(FogCarrot(grid, ws.scene.field, s, g, scale=scale, rr=rr,
                                 reach_tol=reach_tol, range_m=rm, every=every))  # fmt: skip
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
    fns = carrots(arms, grid, ws, s, g, routes, scale, rr, drive["reach_tol"])
    with torch.no_grad():
        d = sdf_eval.seek_drive(model, ws.scene, s.repeat(K, 1), g.repeat(K, 1),
                                carrot_fn=Blocks(fns, n, drive["carrot"]), **drive)  # fmt: skip
    got = [{k: np.asarray(v)[a * n : (a + 1) * n] for k, v in d.items()} for a in range(K)]
    for a, fn in enumerate(fns):
        if isinstance(fn, FogCarrot):
            got[a].update(fn.stats())
    rng = np.random.default_rng([int(meta["pair_seed"]), int(rec["id"][:8], 16)])
    k = int(rng.integers(0, K))
    fn = carrots([arms[k]], grid, ws, s, g, routes, scale, rr, drive["reach_tol"])[0]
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
    arms = list(args.arms.split(",") if args.arms else (NATIVE_ARMS if native else ARMS))
    if not set(arms) <= set(NATIVE_ARMS if native else ALL_ARMS) or arms[0] != "seek":
        raise SystemExit(f"arms {arms}: seek first, then of {NATIVE_ARMS if native else ALL_ARMS}")
    # P0's clearance, pair for pair, when this run drives it as P0 did.
    p0 = None
    if not native and ticks == 1000 and "clearance" in arms and args.p0_pairs:
        zp = np.load(args.p0_pairs, allow_pickle=False)
        p0 = zp["clean"][list(zp["arms"]).index("clearance")]
    if native:
        import tempfile

        from grl_snam.tools.coef_export import write_coef_mlp

        cvcnav = os.path.join(tempfile.mkdtemp(prefix="planner-native-"), "best.cvcnav")
        write_coef_mlp(model, cvcnav)
    b2_ticks = 3000 if native else 1000
    keys = ("reached", "clean", "pen_ticks", "gap_m", "min_clear_m", "path_m", "ticks_to_goal",
            "routed", "route_m")  # fmt: skip
    vals = {a: {k: [] for k in keys + (FOG_KEYS if a in FOG_VARIANTS else ())} for a in arms}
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
        routes = {a: plan_routes(grid, s_w, g_w, a) for a in ("astar", "clearance", "hybrid")
                  if a in arms}  # fmt: skip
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
            if arm == "clearance" and p0 is not None and not np.array_equal(
                    dd["clean"].astype(np.uint8), p0[idx]):  # fmt: skip
                raise RuntimeError(f"world {rec['id'][:12]}: clearance is not P0's")
            if arm in routes:
                dd["routed"] = np.array([r is not None for r in routes[arm]])
                dd["route_m"] = np.array([0.0 if r is None else float(
                    np.linalg.norm(np.diff(r, axis=0), axis=1).sum()) for r in routes[arm]])  # fmt: skip
            else:
                dd["routed"] = routed  # b2_family_training routes' test
                dd["route_m"] = np.zeros(n)
            for key in vals[arm]:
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
                    "window_m": WINDOW_M, "route_step_m": ROUTE_STEP_M,
                    **({"fog": {"rays": FOG_RAYS, "fov_rad": 2 * np.pi,
                                "retry_ticks": FOG_RETRY_TICKS, "unknown": "optimistic",
                                "arms": {a: {"range_m": FOG_VARIANTS[a][0],
                                             "every": FOG_VARIANTS[a][1]}
                                         for a in arms if a in FOG_VARIANTS}}}
                       if set(arms) & set(FOG_VARIANTS) else {})},
        "p0_checked": p0 is not None,
    })}  # fmt: skip
    out["pair_world"] = np.concatenate(pair_world)
    out["pair_index"] = np.concatenate(pair_index)
    out["starts_m"] = np.concatenate(starts_m)
    out["goals_m"] = np.concatenate(goals_m)
    for a in arms:
        for key in vals[a]:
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


def fog_row(sc, clean, keep, budget_m, arm="fog") -> dict:
    """A fog arm against ``clearance`` on the pairs ``keep``: how often it planned, what it saw,
    and on the pairs one of them reaches and the other not, how the fog drive ended."""
    fz = {k: sc.get(arm, k) for k in (*FOG_KEYS, "path_m", "gap_m", "ticks_to_goal")}
    cz = {k: sc.get("clearance", k) for k in ("path_m", "ticks_to_goal")}
    lost = keep & clean["clearance"] & ~clean[arm]
    gained = keep & ~clean["clearance"] & clean[arm]
    both = keep & clean["clearance"] & clean[arm]

    def pct(x, m, q=(10, 50, 90)):
        return [round(float(v), 3) for v in np.percentile(x[m], q)] if m.any() else []

    return {
        "replans": pct(fz["replans"], keep), "replans_mean": float(fz["replans"][keep].mean()),
        "replans_lost": pct(fz["replans"], lost), "replans_reached": pct(fz["replans"], keep & clean[arm]),
        "no_route_pairs": float((keep & (fz["retries"] > 0)).sum() / keep.sum()),
        "unrouted_ticks_mean": float(fz["unrouted_ticks"][keep].mean()),
        "seen": pct(fz["seen"], keep), "first_route_m": pct(fz["first_route_m"], keep),
        "lost": int(lost.sum()), "gained": int(gained.sum()),
        "lost_gap_m": pct(fz["gap_m"], lost), "lost_path_m": pct(fz["path_m"], lost),
        "lost_path_over_budget": pct(fz["path_m"] / budget_m, lost),
        "both_path_ratio": pct(fz["path_m"] / np.maximum(cz["path_m"], 1e-9), both),
        "both_time_ratio": pct(fz["ticks_to_goal"] / np.maximum(cz["ticks_to_goal"], 1), both),
    }  # fmt: skip


def report_cmd(args) -> int:
    import b2_family_training as B

    sc = B.Scored(glob.glob(os.path.join(args.dir, "*.npz")))
    z = np.load(args.pairs_npz, allow_pickle=False)
    pidx = np.concatenate([np.load(p)["pair_index"] for p in sorted(glob.glob(
        os.path.join(args.dir, "*.npz")))])  # fmt: skip
    nat = z["native_clean"][list(z["native_arms"]).index("best")][pidx] > 0
    b2 = z["seek_clean"][list(z["seek_arms"]).index("best")][pidx] > 0
    arms = [a for a in ALL_ARMS if a in sc.arms]
    clean = {a: sc.get(a, "clean") > 0 for a in arms}
    ticks = int(sc.metas[0]["ticks"])
    native = sc.metas[0]["scorer"].startswith("native")
    if ticks == (3000 if native else 1000) and not np.array_equal(
        clean["seek"], nat if native else b2
    ):
        raise SystemExit("seek is not B2's best")
    # A run without P0's planners (the fog run) takes A*'s route lengths from P0's pairs, and its
    # clearance must be P0's.
    p0 = np.load(args.p0_pairs, allow_pickle=False) if args.p0_pairs else None
    if p0 is not None and not native and ticks == 1000 and "clearance" in arms and not np.array_equal(
            clean["clearance"], p0["clean"][list(p0["arms"]).index("clearance")][pidx] > 0):  # fmt: skip
        raise SystemExit("clearance is not P0's")
    routed = sc.get("field" if "field" in arms else "seek", "routed") > 0
    drive = sc.metas[0]["drive"]
    mpu = float(sc.metas[0]["metres_per_unit"])
    budget_m = drive["vmax"] * mpu * drive["dt"] * ticks  # metres at full speed in the time
    if "astar" in arms:
        route_m = sc.get("astar", "route_m")
    elif p0 is not None:
        route_m = p0["route_m_astar"][pidx].astype(np.float64)
    else:
        raise SystemExit("no A* route lengths: drive astar or give --p0-pairs")
    ref = "astar" if "astar" in arms else "clearance"
    # The ceiling at the penetration line (P0's ceiling.npz): a route at 1.5 m.
    r15 = None
    if args.ceiling:
        cz = np.load(args.ceiling, allow_pickle=False)
        r15 = cz["routed"][list(np.round(cz["clear_m"], 3)).index(1.5)][pidx] > 0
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
            [float(x) for x in np.percentile(route_m[keep & routed & clean[ref]], [10, 50, 90])]
            if (keep & routed & clean[ref]).any() else []
        )  # fmt: skip
        if r15 is not None:
            row["routed_15"] = float((keep & r15).sum() / keep.sum())
            row["left_under_15"] = {a: float((keep & r15 & ~clean[a]).sum() / keep.sum())
                                    for a in arms}  # fmt: skip
        if "clearance" in arms:
            for a in arms:
                if a in FOG_VARIANTS:
                    row.setdefault("fog", {})[a] = fog_row(sc, clean, keep, budget_m, a)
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
            f"(longer than {budget_m:.0f} m: {row['routed_missed_by_all_too_long']})"
            + ("" if r15 is None else f"; a route at 1.5 m {100 * row['routed_15']:.1f}%, left "
               "under it " + ", ".join(f"{a} {100 * v:.1f}" for a, v in row["left_under_15"].items()))
            + ("" if "fog" not in row else "; fog " + json.dumps(row["fog"])))  # fmt: skip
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
        r["by_family"] = {fam: B.compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed,
                                         families={f}) for f, fam in enumerate(sc.families)}  # fmt: skip
        out.setdefault("pairs_compared", {})[f"{a}-{b}"] = r
        lines.append(f"{a} - {b}: {100 * r['mean']:+.2f} pts [{100 * r['ci'][0]:+.2f}, "
                     f"{100 * r['ci'][1]:+.2f}]; " + ", ".join(
                         f"{fam} {100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.1f}, "
                         f"{100 * x['ci'][1]:+.1f}]" for fam, x in r["by_family"].items()))  # fmt: skip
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
        # The fog arms' per pair numbers: counts and ticks as uint16, metres and shares as float16.
        for a in arms:
            if a in FOG_VARIANTS:
                for k in (*FOG_KEYS, "gap_m", "path_m", "ticks_to_goal"):
                    count = k in ("replans", "retries", "unrouted_ticks", "ticks_to_goal")
                    exp[f"{a}.{k}"] = sc.get(a, k)[order].astype(np.uint16 if count else np.float16)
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
    s.add_argument(
        "--arms",
        help="comma-separated, seek first (default P0's; the fog run: " + ",".join(FOG_ARMS) + ")",
    )
    s.add_argument(
        "--p0-pairs",
        default=P0_PAIRS_NPZ,
        help="P0's per pair outcomes, which clearance must give at 1000 ticks ('' skips)",
    )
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
    r.add_argument(
        "--p0-pairs",
        default=P0_PAIRS_NPZ,
        help="P0's per pair outcomes: A*'s route lengths and the check of clearance",
    )
    r.add_argument("--ceiling", help="P0's ceiling.npz: also what each arm leaves under 1.5 m")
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
