"""SDF-based navigation for GRL-SNAM — a drop-in obstacle model for real cities.

The base surrogate (``surrogate_robust.integrate_surrogate_v2``) repels from
**circular** obstacles. That works for sparse round obstacles but not a dense
rectilinear city: thousands of overlapping circle barriers conflict and a
point-agent is pushed through building corners regardless of coefficients
(measured on Austin: hand-tuned coefficients reach 0–1/4 goals with heavy
penetration).

This module replaces the circle field with a **signed distance field (SDF)** of
the building footprints. The barrier then repels along the true wall normal, so
the agent navigates streets and corners cleanly. Everything is differentiable
(``torch.nn.functional.grid_sample``), so a small coefficient net trains
self-supervised through the rollout exactly like the base ``CoefEnergyNet``.

Pieces:
  - ``build_sdf(occ, bounds)`` — footprint occupancy -> (phi, normal_x, normal_y)
    grids, via an exact Euclidean distance transform (no scipy).
  - ``SDFField`` — holds the field on a device; ``sample(pos)`` returns
    ``(phi, unit_normal)`` at normalized agent positions (differentiable).
  - ``sdf_rollout(...)`` — the differentiable SDF surrogate (semi-implicit Euler +
    IPC wall barrier + goal spring + damping), substepped + speed-clamped.
  - ``CoefMLP`` / ``coef_feats`` — predict ``(alpha, beta, gamma)`` from local SDF
    features; biased toward the known-good navigating regime for stability.

Scale: like the base surrogate, work in a ~10-unit normalized regime
(``pos_normalized = (world - center) * scale``); the SDF is stored normalized too.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from grl_snam import nav_native as _native
except Exception:  # pragma: no cover - accelerator is optional
    _native = None


# ── exact Euclidean distance transform (Felzenszwalb & Huttenlocher), no scipy ──
_EDT_INF = 1e20


def _edt1d(f: np.ndarray) -> np.ndarray:
    n = len(f)
    d = np.empty(n)
    v = np.zeros(n, dtype=np.intp)
    z = np.empty(n + 1)
    INF = 1e20
    k = 0
    v[0] = 0
    z[0] = -INF
    z[1] = INF
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = INF
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]
    return d


def _edt1d_rows(F: np.ndarray) -> np.ndarray:
    """Felzenszwalb's 1-D distance transform, run over EVERY ROW at once.

    Identical algorithm to :func:`_edt1d` -- lower envelope of the parabolas
    ``(q - v)^2 + f[v]`` -- but the outer sweep is the only Python-level loop
    and each step operates on all rows simultaneously. ``np.apply_along_axis``
    calls the scalar kernel once per line, which at 512^2 is ~1024 calls each
    looping 512 times; that measured 3.4 s and was 83% of a scenario step,
    against a docstring elsewhere claiming milliseconds.
    """
    m, n = F.shape
    if n == 1:
        return F.copy()
    rows = np.arange(m)
    k = np.zeros(m, np.intp)
    v = np.zeros((m, n), np.intp)
    z = np.empty((m, n + 1), np.float64)
    z[:, 0] = -_EDT_INF
    z[:, 1] = _EDT_INF

    for q in range(1, n):
        fq = F[:, q] + q * q
        # Pop parabolas from the envelope until this one intersects above the
        # previous boundary. k never goes below 0: z[:,0] is -inf, so the
        # comparison is false there for any finite s.
        for _ in range(n):
            vk = v[rows, k]
            s = (fq - (F[rows, vk] + vk * vk)) / (2.0 * (q - vk))
            pop = (s <= z[rows, k]) & (k > 0)
            if not pop.any():
                break
            k[pop] -= 1
        k += 1
        v[rows, k] = q
        z[rows, k] = s
        z[rows, k + 1] = _EDT_INF

    k[:] = 0
    out = np.empty((m, n), np.float64)
    for q in range(n):
        for _ in range(n):
            adv = z[rows, k + 1] < q
            if not adv.any():
                break
            k[adv] += 1
        vk = v[rows, k]
        d = q - vk
        out[:, q] = d * d + F[rows, vk]
    return out


def _edt2(mask: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance (grid units) from each cell to the nearest True."""
    if _native is not None and _native.enabled():
        return _native.edt2(mask)
    f = np.where(mask, 0.0, _EDT_INF)
    # columns, then rows -- the 2-D transform is separable.
    return _edt1d_rows(_edt1d_rows(f.T).T)


def build_sdf(occ: np.ndarray, bounds, scale: float):
    """Footprint occupancy -> normalized signed distance field + unit normals.

    ``occ[r][c]`` True = inside a building; ``bounds`` = ``(min_x,min_y,max_x,max_y)``
    (world); ``scale`` maps world -> the normalized regime. Returns ``(phi, nx, ny)``
    float32 grids (``phi`` positive OUTSIDE buildings, 0 at walls; ``(nx,ny)`` the
    unit OUTWARD normal, i.e. the direction of increasing clearance)."""
    if _native is not None and _native.enabled():
        return _native.build_sdf(occ, bounds, scale)
    ny, nx = occ.shape
    mnx, mny, mxx, mxy = bounds
    cell_w = (mxx - mnx) / (nx - 1)
    phi_w = (np.sqrt(_edt2(occ)) - np.sqrt(_edt2(~occ))) * cell_w  # signed world metres
    phi = (phi_w * scale).astype(np.float32)
    gy, gx = np.gradient(phi)  # dphi/dy(row), dphi/dx(col)
    gmag = np.sqrt(gx * gx + gy * gy) + 1e-9
    return phi, (gx / gmag).astype(np.float32), (gy / gmag).astype(np.float32)


def clearance_cost(occ: np.ndarray, d_safe: float = 6.0, gamma: float = 1.5) -> np.ndarray:
    """Per-cell A* surcharge that biases a route toward standoff from obstacles.

    ``occ`` is a rows×cols grid, nonzero = blocked (the belief/planning occupancy
    A* searches). Clearance = cells to the nearest blocked cell (0 at/inside a
    wall, ``sqrt(_edt2(occ))``). The surcharge is a hinge on the shortfall below
    ``d_safe``::

        cost = gamma * max(0, d_safe - clearance)      # grid-step units

    so a cell with >= ``d_safe`` cells of clearance pays nothing and the price
    ramps linearly to ``gamma * d_safe`` at a wall. Feed it to
    :func:`planner.astar` / :meth:`BeliefRoutePlanner.plan` (or a scenario's
    ``route_cost_fn``): the search then trades a little extra length for a
    higher-standoff, smoother spine, which the local drive follows far more
    reliably. Because it is additive and never forbids a cell, a corridor
    narrower than ``d_safe`` everywhere just degrades to the shortest path rather
    than stranding the agent. Measured (procedural city squad, route-guided reach,
    n=20 x 5 seeds): the default (d_safe=6, gamma=1.5) lifts reach ~0.80 -> ~0.90.
    NOTE it is **budget-sensitive** — the higher-standoff route is longer, so it
    only pays off when the tick budget is generous enough to finish it; under a
    tight budget the longer routes get cut off and reach can *regress* below the
    shortest path. Give route-clearance runs headroom.

    ``d_safe`` is in cells; ``gamma`` in grid-step surcharge per cell of shortfall.
    """
    occ_b = np.asarray(occ) != 0
    clearance = np.sqrt(_edt2(occ_b))
    return (float(gamma) * np.maximum(0.0, float(d_safe) - clearance)).astype(np.float64)


def build_sdf_cvc(
    verts,
    tris,
    bounds,
    scale,
    *,
    dim=(256, 256, 48),
    z_frac=0.12,
    algo=None,
    flip=False,
    return_volume=False,
):
    """MESH-EXACT signed distance field via **cvc::sdf** (the CVC compute layer),
    as an alternative to the footprint EDT (``build_sdf``). Builds a ``cvc::geometry``
    from the flat ``verts`` (``[x,y,z,...]``) + ``tris`` (``[i,j,k,...]``), runs
    ``pycvc.sdf(app, geom, nx,ny,nz, bbox, SDF_V2)`` to get a **3-D** SDF volume, and
    slices it at ``z_frac`` of the vertical extent for the 2-D ground-navigation field.

    Returns the same ``(phi, nx, ny)`` normalized 2-D grids as ``build_sdf`` (so the
    field/surrogate/net are source-agnostic). The full 3-D volume — the natural
    substrate for extending GRL-SNAM to 3-D navigation — is returned too when
    ``return_volume=True``. ``algo`` defaults to ``pycvc.SDF_V2`` (the faster method).
    Needs the ``pycvc`` bindings (and a mesh, e.g. extracted from a glTF)."""
    import pycvc

    app = pycvc.make_app()
    g = pycvc.geometry(app)
    g.add_vertices(list(verts))
    g.add_triangles(list(tris))
    mnx, mny, mxx, mxy = bounds
    # vertical slab around the footprints; SDF over the working box
    zs = [verts[i] for i in range(2, len(verts), 3)]
    zmin, zmax = (min(zs), max(zs)) if zs else (0.0, 1.0)
    algo = pycvc.SDF_V2 if algo is None else algo
    nx3, ny3, nz3 = dim
    vol = pycvc.sdf(
        app,
        g,
        nx3,
        ny3,
        nz3,
        float(mnx),
        float(mny),
        float(zmin),
        float(mxx),
        float(mxy),
        float(zmax),
        algo,
        bool(flip),
    )
    arr = np.asarray(vol.grid()).astype(np.float32)  # cvc grid() axis order is [Z, Y, X]
    kz = int(z_frac * (nz3 - 1))
    phi_w = arr[kz, :, :]  # [Y(row), X(col)] — matches the occupancy grid
    # NOTE: verify x/y orientation against your occupancy on first use (compare
    # sign(phi_w) to the footprint mask); transpose here if your scene is mirrored.
    phi = (phi_w * scale).astype(np.float32)
    gy, gx = np.gradient(phi)
    gmag = np.sqrt(gx * gx + gy * gy) + 1e-9
    out = (phi, (gx / gmag).astype(np.float32), (gy / gmag).astype(np.float32))
    return (out + (arr,)) if return_volume else out


def load_sdf_planes(sdf_npz: str, scale: float | None = None):
    """``(phi, normal_x, normal_y)`` of a ``nav_sdf.npz``, in the frame of ``scale`` sim units
    per metre (a checkpoint's ``meta["scale"]``): ``phi`` times ``scale`` over the npz's own.
    The geometry in metres is the same; ``None`` or the npz's own scale returns its planes as
    they are."""
    d = np.load(sdf_npz)
    phi = d["phi"]
    s0 = float(d["scale"])
    if scale is not None and abs(float(scale) - s0) > 1e-6 * s0:
        phi = (phi.astype(np.float64) * (float(scale) / s0)).astype(np.float32)
    return phi, d["normal_x"], d["normal_y"]


class SDFField:
    """A normalized SDF on a device; differentiable sampling at agent positions."""

    def __init__(self, phi, nx_g, ny_g, bounds, center, scale, device="cpu"):
        self.dev = torch.device(device)
        self.field = torch.from_numpy(np.stack([phi, nx_g, ny_g], 0)[None]).float().to(self.dev)
        self.mnx, self.mny, self.mxx, self.mxy = (float(b) for b in bounds)
        self.cx, self.cy = float(center[0]), float(center[1])
        self.S = float(scale)

    def sample(self, on: torch.Tensor):
        """on: ``[B,2]`` normalized (centered) -> ``(phi[B], unit_normal[B,2])``."""
        wx = on[:, 0] / self.S + self.cx
        wy = on[:, 1] / self.S + self.cy
        gx = 2 * (wx - self.mnx) / (self.mxx - self.mnx) - 1
        gy = 2 * (wy - self.mny) / (self.mxy - self.mny) - 1
        grid = torch.stack([gx, gy], -1)[None, None]  # [1,1,B,2]
        out = F.grid_sample(
            self.field, grid, mode="bilinear", align_corners=True, padding_mode="border"
        )[
            0, :, 0, :
        ].t()  # [B,3]
        nrm = out[:, 1:3]
        return out[:, 0], nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-6)


class StackedSDFField:
    """Several worlds' fields (:class:`SDFField`), each over its own contiguous block of rows: rows
    ``[offsets[k], offsets[k + 1])`` sample ``fields[k]``, by that field's own
    :meth:`SDFField.sample` on just those rows. So a drive of every world's pairs at once gives
    each row what that world's drive alone gives it, and the per-tick work outside the sampling
    runs once for every world. The fields share a scale (``S``)."""

    def __init__(self, fields, sizes):
        if len(fields) != len(sizes) or not fields:
            raise ValueError("one block size per field")
        self.fields = list(fields)
        self.S = float(fields[0].S)
        if any(float(f.S) != self.S for f in fields):
            raise ValueError("stacked fields share a scale")
        self.dev = fields[0].dev
        self.offsets = np.concatenate([[0], np.cumsum([int(n) for n in sizes])]).tolist()

    def sample(self, on: torch.Tensor):
        if on.shape[0] != self.offsets[-1]:
            raise ValueError(f"{on.shape[0]} rows for blocks of {self.offsets[-1]}")
        got = [f.sample(on[a:b]) for f, a, b in zip(self.fields, self.offsets, self.offsets[1:])]
        return torch.cat([g[0] for g in got]), torch.cat([g[1] for g in got])


class RowBlocks:
    """Coefficient nets over contiguous blocks of rows: rows ``[offsets[k], offsets[k + 1])`` go
    through ``models[k]`` alone, in a call of just those rows, as a drive of that block alone
    would make it (a net's matmul rounds by its batch, so one call over every row would not give
    each row the same bits). With a :class:`StackedSDFField` of the same blocks, one drive gives
    every block what its own drive gives it: several worlds for one net, or several nets on one
    world. A net that reads fewer features than the rows carry (a 5-input net beside a state net)
    reads its first ``in_dim``."""

    def __init__(self, models, sizes):
        if len(models) != len(sizes) or not models:
            raise ValueError("one block size per model")
        self.models = list(models)
        self.offsets = np.concatenate([[0], np.cumsum([int(n) for n in sizes])]).tolist()
        self.use_state = any(wants_state(m) for m in self.models)

    def __call__(self, feat):
        outs = []
        for m, a, b in zip(self.models, self.offsets, self.offsets[1:]):
            f = feat[a:b]
            k = int(getattr(m, "in_dim", f.shape[1]))
            outs.append(torch.stack(m(f[:, :k] if k < f.shape[1] else f)))
        c = torch.cat(outs, 1)
        return c[0], c[1], c[2]


class BatchedSDFField:
    """N per-agent ``SDFField``s over one shared world, sampled in a single
    ``grid_sample`` — batch element ``i`` samples field ``i``.

    A squad's agents each have their own belief and therefore their own field,
    but share the world (one ``Story`` => one bounds/center/scale). Stacking the
    fields lets the coefficient net and the bicycle rollout run ONCE on ``[N]``
    tensors instead of N calls on 1-element tensors — torch costs ~2,900x the
    arithmetic on 1-element tensors, so this is the stage-2 win in
    PERFORMANCE.md. ``sample`` is bit-identical to calling each field's own
    :meth:`SDFField.sample`, so the drop-in stays a bit-identical twin."""

    def __init__(self, field, mnx, mny, mxx, mxy, cx, cy, S, groups=None):
        self.field = field  # [M, 3, H, W]  (M planes; M==N for private belief)
        self.mnx, self.mny, self.mxx, self.mxy = mnx, mny, mxx, mxy
        self.cx, self.cy = cx, cy
        self.S = S
        # Grouped (clustered) belief: ``groups[g]`` is the index tensor of the
        # agents that sample plane ``g``. ``None`` means agent i samples plane i
        # (private, one grid_sample) or, when there is a single plane, everyone
        # samples it (shared). See :meth:`sample`.
        self.groups = groups

    @classmethod
    def stack(cls, fields):
        """Stack a list of :class:`SDFField` (all sharing bounds/center/scale)."""
        f0 = fields[0]
        return cls(
            torch.cat([f.field for f in fields], 0),
            f0.mnx,
            f0.mny,
            f0.mxx,
            f0.mxy,
            f0.cx,
            f0.cy,
            f0.S,
        )

    @staticmethod
    def _norm(out):
        nrm = out[:, 1:3]
        return out[:, 0], nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-6)

    def sample(self, on: torch.Tensor):
        """on: ``[N,2]`` -> ``(phi[N], unit_normal[N,2])``.

        Three belief geometries share this one call, selected by the field
        stack's plane count ``M`` and ``groups`` (the ``map_id`` seam):

        * **shared** (``M == 1``): every agent samples the single plane — one
          ``grid_sample`` over a broadcast view, memory O(1) in N.
        * **private** (``M == N``, ``groups is None``): row ``i`` samples plane
          ``i`` — one ``grid_sample``, bit-identical to N per-agent fields.
        * **clustered** (``1 < M < N``, ``groups`` set): each group's agents
          sample their plane — K ``grid_sample``s (K == M ≪ N), each over a
          broadcast view of one plane (no N-plane gather).
        """
        wx = on[:, 0] / self.S + self.cx
        wy = on[:, 1] / self.S + self.cy
        gx = 2 * (wx - self.mnx) / (self.mxx - self.mnx) - 1
        gy = 2 * (wy - self.mny) / (self.mxy - self.mny) - 1
        grid = torch.stack([gx, gy], -1)[:, None, None]  # [N,1,1,2]
        n = on.shape[0]
        if self.field.shape[0] == 1:  # shared
            inp = self.field.expand(n, -1, -1, -1)
        elif self.groups is None:  # private: plane i <-> row i
            inp = self.field
        else:  # clustered: one plane per group
            phi = torch.empty(n, device=on.device, dtype=self.field.dtype)
            nrm = torch.empty(n, 2, device=on.device, dtype=self.field.dtype)
            for g, idx in enumerate(self.groups):
                if idx.numel() == 0:
                    continue
                og = F.grid_sample(
                    self.field[g : g + 1].expand(idx.numel(), -1, -1, -1),
                    grid[idx],
                    mode="bilinear",
                    align_corners=True,
                    padding_mode="border",
                )[:, :, 0, 0]
                p_g, n_g = self._norm(og)
                phi[idx] = p_g
                nrm[idx] = n_g
            return phi, nrm
        out = F.grid_sample(inp, grid, mode="bilinear", align_corners=True, padding_mode="border")[
            :, :, 0, 0
        ]
        return self._norm(out)


def _ipc_dbdd(d: torch.Tensor, d_hat: float) -> torch.Tensor:
    """IPC barrier derivative (matches surrogate_robust's piecewise form)."""
    d = d.clamp_min(1e-6)
    val = -(
        2 * (d - d_hat) * torch.log(d / d_hat) + (d - d_hat) ** 2 / d
    )  # M10: analytic derivative of b (was +（d-dh)+1, an attraction band); verified vs autograd
    return torch.where(d < d_hat, val, torch.zeros_like(d))


def _material_force(material, o, lam_soft, lam_hard, k_sharp, d_hat_m):
    """The material-aware force at ``o`` (``[B,2]``), per the ported method:

        F_soft = -lam_soft * grad r~            (gradient descent on risk)
        db     = -sigmoid(k_sharp * (d_hat_m - phi_m))
        F_hard = -lam_hard * db * grad phi      (push toward open space, fading
                                                 sigmoidally past d_hat_m)

    ``material`` is any sampler with ``sample(o) -> (risk, phi_m, grad_r,
    grad_phi)`` (see grl_snam.material.MaterialField); ``phi_m`` is in world
    METRES — the barrier constants are the source method's, unconverted.
    ``lam_soft`` already carries the witness gate (lam_soft * gate_active)."""
    _, phi_m, grad_r, grad_phi = material.sample(o)
    db = -torch.sigmoid(k_sharp * (d_hat_m - phi_m))
    f_soft = -lam_soft.unsqueeze(-1) * grad_r
    f_hard = -lam_hard.unsqueeze(-1) * db.unsqueeze(-1) * grad_phi
    return f_soft + f_hard


def sdf_rollout(
    field: SDFField,
    o,
    v,
    goal,
    al,
    be,
    ga,
    steps,
    *,
    rr,
    d_hat,
    dt,
    nsub=1,
    vmax=0.9,
    material=None,
    lam_soft=None,
    lam_hard=None,
    mat_k_sharp=5.0,
    mat_d_hat_m=3.0,
    ext_force_fn=None,
    clr_grad=False,
):
    """Differentiable SDF surrogate rollout. ``al,be,ga`` are ``[B]`` coefficients.
    Returns ``(oT, vT, min_clearance[B])``. Substep (``nsub``>1) + ``vmax`` clamp at
    inference so a fast step can't tunnel a thin wall; ``nsub=1`` is fine for the
    training gradient.

    ``min_clearance`` is detached unless ``clr_grad``: a loss on it then carries gradient
    (through the step that came closest). The forward values are the same either way.

    ``material`` (with ``[B]`` ``lam_soft``/``lam_hard``) adds the material-aware
    force term — see :func:`_material_force`. ``None`` (the default) is bit-for-bit
    the pre-parameter behaviour; the golden traces stay valid.

    ``ext_force_fn`` is a GENERIC external-force hook: a callable ``o -> [B,2]``
    returning an extra force (accel units) at the current positions each substep,
    summed into the acceleration alongside ``F_bar``/``F_goal``/``F_mat`` — the
    physics-agnostic Python twin of ``cvc::nav``'s ``ext_force`` port. It carries
    NO domain vocabulary; the caller (e.g. an application-specific force) supplies it.
    ``None`` (the default) is additively inert and bit-for-bit unchanged."""
    hdt = dt / nsub
    minclr = torch.full((o.shape[0],), 9.9, device=o.device)
    for _ in range(steps):
        for _s in range(nsub):
            phi, nrm = field.sample(o)
            d = phi - rr
            minclr = torch.minimum(minclr, d if clr_grad else d.detach())
            F_bar = -(al * _ipc_dbdd(d, d_hat)).unsqueeze(-1) * nrm  # push out along wall normal
            F_goal = -be.unsqueeze(-1) * (o - goal)
            if material is not None:
                F_mat = _material_force(material, o, lam_soft, lam_hard, mat_k_sharp, mat_d_hat_m)
                a = F_bar + F_goal + F_mat - ga.unsqueeze(-1) * v
            else:
                a = F_bar + F_goal - ga.unsqueeze(-1) * v
            if ext_force_fn is not None:  # generic external force (caller-supplied)
                a = a + ext_force_fn(o)
            v = v + hdt * a
            sp = v.norm(dim=-1, keepdim=True)
            v = torch.where(sp > vmax, v * vmax / sp, v)
            o = o + hdt * v
    return o, v, minclr


def _min_limit(a, b):
    """The lower of a float limit and a limit that may be a tensor (a grip-scaled ``a_max``)."""
    return torch.clamp(b, max=a) if torch.is_tensor(b) else min(a, b)


def _max_limit(a, b):
    """The higher of a float limit and a limit that may be a tensor."""
    return torch.clamp(b, min=a) if torch.is_tensor(b) else max(a, b)


@dataclasses.dataclass(frozen=True)
class PlantArm:
    """libcvc's plant arm (``cvc::nav::plant_drive``, drive.h): what the deployed drive respects
    when a vehicle plant, not the kinematic bicycle, takes its command (doc 31 D14). Nav's units:
    ``a_brake`` is normalized / s^2, the rest are seconds and radians. A zero leaves that limit
    off, as in libcvc. libcvc's gym gives a vehicle's in ``plants()``' ``plan``
    (:class:`grl_snam.gym_twin.GymTwin` reads them).

    * ``latency`` (s): the stopping governor takes off the distance the vehicle covers before it
      responds;
    * ``a_brake``: the braking it achieves. The stopping governor plans with the gentler of it
      and ``a_max``, and the command may brake down to ``-a_brake`` to keep under the speed limit;
    * ``steer_rate`` (rad/s): the steering command stays within ``steer_rate x dt`` of the
      actuator's angle now (``bike_control``'s ``steer_now``);
    * ``max_steer`` (rad): the plant's steering lock, when tighter than ``delta_max``.

    The per-vehicle envelope (``a_max``, ``vmax``, the cornering limit) and footprint are
    ``bike_control``'s own arguments."""

    latency: float = 0.0
    a_brake: float = 0.0
    steer_rate: float = 0.0
    max_steer: float = 0.0


def bike_control(
    field: SDFField,
    o,
    th,
    sp,
    goal,
    al,
    be,
    ga,
    *,
    rr,
    d_hat,
    dt,
    vmax=0.9,
    L=0.035,
    delta_max=0.6,
    a_max=1.5,
    a_lat_max=1.0,
    k_steer=0.8,
    allow_reverse=False,
    material=None,
    lam_soft=None,
    lam_hard=None,
    mat_k_sharp=5.0,
    mat_d_hat_m=3.0,
    body_offsets=None,
    body_rr=None,
    body_gain=1.0,
    track_width=None,
    friction=None,
    ext_force_fn=None,
    ext_steer=True,
    plant: PlantArm | None = None,
    steer_now=None,
    stop_at=None,
):
    """The controller half of :func:`bicycle_rollout`: one step of ``dt`` (one substep there).

    libcvc's ``diff::bike_control``: the commands the drive gives its plant, with every governor
    applied, from the pose ``o``/``th`` and the speed ``sp``. Returns ``(delta_cmd, a_cmd,
    sp_next, d)``: the steering after the lateral-acceleration cap, which reads the speed the
    kinematic update would reach; the longitudinal acceleration; that speed, ``sp + dt a_cmd``
    clamped (the kinematic plant's next speed); and the binding clearance. A dynamic plant
    (:func:`grl_snam.dyn_bike.dyn_plant`, :func:`grl_snam.dyn4.dyn4_plant`) takes ``(delta_cmd,
    a_cmd)``. The arguments are :func:`bicycle_rollout`'s, ``dt`` being the step.

    ``plant`` (a :class:`PlantArm`) is libcvc's plant arm (``veh_params::plant``): the command
    a vehicle plant takes, held through the step, with the governors that know the plant. The
    stopping speed takes off the latency's distance and plans with ``a_brake``, braking may go
    down to ``-a_brake``, and the creep floor never exceeds the stopping speed. The steering
    stays within the lock and within ``steer_rate x dt`` of ``steer_now`` ``[B]`` (the
    actuator's angle; ``None`` leaves the rate off). The acceleration returned is the one that
    reaches ``sp_next``, the speed kept within ``[sp_min, vmax]``. ``None`` (the default) is the
    kinematic arm, unchanged.

    ``stop_at`` (``[B, 2]``, normalized) is libcvc's ``veh_params::stop_at``: the point each row
    comes to rest at (its goal). The speed toward it is held to the speed from which the vehicle
    stops there, braking at ``a_max`` (on the plant arm after the latency, at the gentler of
    ``a_brake`` and ``a_max``), over the component of the motion that closes on it; the creep
    floor never exceeds it. ``None`` (the default) is none.
    """
    hdt = dt
    sp0 = sp
    # Inner-wheel lock: see ``track_width`` in bicycle_rollout. ``None`` leaves both constants
    # exactly as passed.
    if track_width is not None:
        delta_max = math.atan(L / (L / math.tan(delta_max) + 0.5 * float(track_width)))
    if plant is not None and 0.0 < plant.max_steer < delta_max:
        delta_max = plant.max_steer  # the plant's steering lock
    tan_dmax = math.tan(delta_max)
    # The plant arm's steering command stays within the actuator's reach this step.
    if plant is not None and plant.steer_rate > 0.0 and steer_now is not None:
        _reach = plant.steer_rate * dt

        def within_reach(dl):
            return torch.minimum(torch.maximum(dl, steer_now - _reach), steer_now + _reach)

    else:
        within_reach = None
    head = torch.stack([torch.cos(th), torch.sin(th)], -1)  # [B,2]
    left = torch.stack([-torch.sin(th), torch.cos(th)], -1)  # [B,2]

    if body_offsets is None:
        phi, nrm = field.sample(o)
        d = phi - rr
        F_bar = -(al * _ipc_dbdd(d, d_hat)).unsqueeze(-1) * nrm
    else:
        # Multi-disc footprint. Clearance is the MIN over discs (the
        # binding one); the barrier force is their SUM, so the nose is
        # pushed off a wall the rear axle cannot see. ``d``/``nrm``
        # handed downstream are the ARGMIN disc's, because "am I
        # driving into the nearest wall" is a question about that disc.
        _brr = rr if body_rr is None else body_rr
        _ds, _ns = [], []
        F_bar = F_rep = None
        for _off in body_offsets:
            _p = o if _off == 0.0 else o + float(_off) * head
            _phi_k, _nrm_k = field.sample(_p)
            _d_k = _phi_k - _brr
            _b_k = _ipc_dbdd(_d_k, d_hat)
            _alg = al if body_gain == 1.0 else al * body_gain
            _fb = -(_alg * _b_k).unsqueeze(-1) * _nrm_k
            _fr = -(_alg * _b_k.clamp(max=0.0)).unsqueeze(-1) * _nrm_k
            F_bar = _fb if F_bar is None else F_bar + _fb
            F_rep = _fr if F_rep is None else F_rep + _fr
            _ds.append(_d_k)
            _ns.append(_nrm_k)
        d, _kmin = torch.stack(_ds, -1).min(dim=-1)  # [B,K] -> [B]
        nrm = (
            torch.stack(_ns, 1)  # [B,K,2]
            .gather(1, _kmin[:, None, None].expand(-1, 1, 2))
            .squeeze(1)
        )
    # The governor, the creep cutoff and the nose-blocked test all use
    # ``rr`` as a stand-in for "one vehicle radius". With a footprint
    # that is no longer the rr-disc, they must use the radius actually
    # in play, or the margins stay sized for a body 12x too fat and the
    # tighter footprint buys nothing. ``None`` -> exactly ``rr``.
    _gov_rr = rr if body_offsets is None else _brr

    # Friction-limited actuator envelope. BOTH limits are grip-limited
    # in reality, so both scale with mu together -- that coupling is
    # what makes ice read as ice: the corner cap and the stopping
    # governor collapse at the same time. mu is None -> the constants
    # pass through untouched (not `* 1.0`), so the legacy trace is
    # bit-identical by construction rather than by float luck.
    if friction is None:
        a_max_e, a_lat_e = a_max, a_lat_max
    else:
        _mu = friction.sample(o)
        a_max_e, a_lat_e = a_max * _mu, a_lat_max * _mu

    F_goal = -be.unsqueeze(-1) * (o - goal)
    # Generic external force (caller-supplied). Evaluated once and, like
    # F_mat, joins BOTH couplings — the longitudinal projection AND the
    # steering bias below. None (default) is additively inert.
    F_ext = ext_force_fn(o) if ext_force_fn is not None else None
    if material is not None:
        F_mat = _material_force(material, o, lam_soft, lam_hard, mat_k_sharp, mat_d_hat_m)
        F = F_bar + F_goal + F_mat
    else:
        F = F_bar + F_goal
    if F_ext is not None:
        F = F + F_ext

    # longitudinal: project the virtual force onto the heading; damping
    # becomes drag on speed. Clamped to the actuator limit.
    a_long = torch.clamp(((F * head).sum(-1) - ga * sp), -a_max_e, a_max_e)

    # steering: pure pursuit toward the carrot + bounded barrier bias.
    to_goal = goal - o
    L_d = to_goal.norm(dim=-1).clamp_min(1e-6)
    ang = torch.atan2(to_goal[:, 1], to_goal[:, 0]) - th
    sin_a = torch.sin(ang)  # sin()/cos() absorb the angle wrap
    cos_a = torch.cos(ang)
    behind = cos_a < 0.0
    # Pure pursuit degenerates when the carrot is behind: sin(pi)=0
    # gives zero steer while the goal spring brakes, and the vehicle
    # parks facing away. Forward-only turn-around instead: full steer
    # toward sign(sin_a) (ties broken toward +) at a creep speed.
    turn_sign = torch.where(sin_a >= 0.0, torch.ones_like(sin_a), -torch.ones_like(sin_a))
    # Adaptive lookahead: with a carrot ~30 wheelbases away, textbook
    # pure pursuit commands ~3 degrees even at a 90-degree heading
    # error -- no low-speed steering authority at all. Shrink the
    # effective lookahead with speed (floor 4L) so a slow vehicle can
    # steer hard; at speed L_d_eff ~ L_d and tracking is unchanged.
    L_d_eff = torch.minimum(L_d, (1.2 * sp + 4.0 * L).clamp_min(4.0 * L))
    delta = torch.where(behind, turn_sign * delta_max, torch.atan2(2.0 * L * sin_a, L_d_eff))
    # Steering bias uses only the REPULSIVE part of the barrier. The
    # inherited piecewise b' (surrogate_robust's +1-shifted form) is
    # positive over d in (0.39 d_hat, d_hat) -- an attraction band --
    # and tanh saturation made that bias out-vote pure pursuit ~15x,
    # dragging the vehicle onto the b'=0 shell instead of its lane.
    # The force term F_bar keeps the original form (point-mode parity);
    # only what feeds the steering wheel is clamped repulsive-only,
    # which also removes the 0.6 rad steering slew at the d_hat shell.
    if body_offsets is None:  # multi-disc already summed F_rep per disc
        F_rep = -(al * _ipc_dbdd(d, d_hat).clamp(max=0.0)).unsqueeze(-1) * nrm
    if material is not None:
        _steer = F_rep + F_mat
    else:
        _steer = F_rep
    if F_ext is not None and ext_steer:  # the external force steers too, like F_mat
        _steer = _steer + F_ext
    delta = delta + k_steer * torch.tanh((_steer * left).sum(-1))
    delta = delta.clamp(-delta_max, delta_max)
    if within_reach is not None:
        delta = within_reach(delta)

    # corner speed limit from the lateral-acceleration cap.
    kappa = torch.tan(delta).abs() / L
    v_corner = torch.sqrt(a_lat_e / kappa.clamp_min(tan_dmax / (L * 400.0)))

    # stopping-distance governor: never drive faster than you can stop
    # inside the clearance ahead (v^2 <= 2 a_max (d - margin)). Forces
    # alone cannot guarantee this -- with weak/untrained coefficients
    # the goal spring's forward pull beats the barrier head-on, and
    # clamping the NET force to a_max means the barrier can never
    # out-brake the engine. Brakes are a constraint, not a force.
    #
    # DIRECTIONAL, or it deadlocks: only the velocity component INTO
    # the wall consumes stopping distance -- driving parallel to a
    # wall at small clearance is fine. An isotropic cap pins speed to
    # ~0 head-on, and a bicycle cannot turn at zero speed (th' ~ v),
    # so the vehicle would park nose-in forever.
    _slack = (d - 0.5 * _gov_rr).clamp_min(0.0)
    if body_offsets is None and friction is None:
        v_stop = torch.sqrt(2.0 * a_max_e * _slack)  # legacy, bit-exact
    else:
        # sqrt'(0) is infinite and clamp_min's subgradient below its
        # floor is 0, so the moment the vehicle actually reaches the
        # stop margin the backward pass evaluates 0 * inf = NaN and
        # poisons every coefficient gradient. A tighter footprint makes
        # that reachable in ordinary driving, so the guarded form is
        # required here. The epsilon is far below float32 resolution
        # for any live value, and the legacy branch above keeps its
        # exact op sequence so stored traces are unaffected.
        v_stop = torch.sqrt(2.0 * a_max_e * _slack + 1e-24)
    if plant is not None:
        # The plant arm: the speed from which the vehicle, covering |v| latency before it
        # responds and then braking at a_brake, stops within the slack: v tau + v^2 / 2a = ds.
        _tau = plant.latency
        _ab = a_max_e if plant.a_brake <= 0.0 else _min_limit(plant.a_brake, a_max_e)
        v_stop = torch.sqrt(_ab * _ab * _tau * _tau + 2.0 * _ab * _slack + 1e-24) - _ab * _tau
    # Into-wall component of the MOTION direction (reversing flips
    # it): a vehicle backing away from a wall is not approaching it.
    motion_sign = torch.where(sp >= 0.0, torch.ones_like(sp), -torch.ones_like(sp))
    approach = (-(nrm * head).sum(-1) * motion_sign).clamp(0.0, 1.0)  # 1 = head-on
    # The constraint is on the INTO-wall component only:
    # sp * approach <= v_stop. When the heading has no into-wall
    # component the bound must vanish entirely -- v_stop/max(approach,
    # floor) gets this wrong at the margin, where v_stop == 0 makes
    # the limit 0 in EVERY direction and the vehicle deadlocks: too
    # close to move, unable to move away because it cannot move.
    v_stop_dir = torch.where(
        approach > 0.05,
        v_stop / approach.clamp_min(0.05),
        torch.full_like(v_stop, vmax),
    )
    v_lim = torch.minimum(torch.full_like(v_corner, vmax), torch.minimum(v_corner, v_stop_dir))
    if stop_at is not None:
        # The stop point: the speed toward it from which the vehicle stops there, braking as
        # v_stop plans to, over the component of the motion that closes on it.
        _to = stop_at - o
        _dsg = torch.sqrt((_to * _to).sum(-1) + 1e-24)  # its gradient stays finite at the point
        if plant is not None:
            v_arrive = torch.sqrt(_ab * _ab * _tau * _tau + 2.0 * _ab * _dsg + 1e-24) - _ab * _tau
        else:
            v_arrive = torch.sqrt(2.0 * a_max_e * _dsg + 1e-24)
        closing = torch.where(
            _dsg > 1e-6,
            (_to * head).sum(-1) / _dsg.clamp_min(1e-6) * motion_sign,
            torch.ones_like(_dsg),
        ).clamp(0.0, 1.0)
        v_arrive_dir = torch.where(
            closing > 0.05, v_arrive / closing.clamp_min(0.05), torch.full_like(v_arrive, vmax)
        )
        v_lim = torch.minimum(v_lim, v_arrive_dir)

    # Maneuvering creep: turning requires motion. When a hard steer is
    # commanded, keep a small speed floor so the vehicle can rotate
    # out of a nose-in stop; its own stopping distance (v^2 / 2a_max)
    # is far inside the governor margin, so this cannot cause
    # penetration -- only escape.
    hard_steer = delta.abs() >= 0.7 * delta_max
    # Creep is allowed slightly INSIDE the governor's stop margin
    # (0.5 rr): the governor parks the vehicle exactly at that margin,
    # and if the creep cutoff sat at the same distance the two would
    # deadlock nose-in at v=0, unable to rotate.
    can_move = d > 0.25 * _gov_rr
    v_floor = torch.where(
        hard_steer & can_move, torch.full_like(v_lim, 0.08), torch.zeros_like(v_lim)
    )
    if plant is not None:  # the plant arm creeps only as fast as it can stop
        v_floor = torch.minimum(v_floor, v_stop_dir)
    if stop_at is not None:  # nor past its stop point
        v_floor = torch.minimum(v_floor, v_arrive_dir)
    v_lim = torch.maximum(v_lim, v_floor)

    # While turning around, hold a creep speed so th' = sp/L tan(delta)
    # stays nonzero -- braking to rest would freeze the arc. The same
    # applies at a nose-in stop against a wall: if the vehicle is
    # (near) stationary and a hard steer is commanded, drive the speed
    # toward the maneuvering floor.
    # Creep target capped at its DESIGN value (half the full-steer
    # corner speed): v_corner is computed from the biased/clamped
    # delta, so at partial steer it can be several times larger and
    # the turn-around would lunge. The barrier's decelerating
    # projection stays active in the behind branch (the full F.head
    # would re-introduce the parks-facing-away freeze: the goal
    # spring is negative when the goal is behind).
    v_creep = torch.minimum(
        0.5 * v_corner,
        (
            torch.full_like(v_corner, 0.5 * math.sqrt(a_lat_max * L / tan_dmax))
            if friction is None
            else 0.5 * torch.sqrt(a_lat_e * (L / tan_dmax))
        ),
    )
    a_long = torch.where(
        behind,
        (v_creep - sp) / hdt + torch.clamp((F_bar * head).sum(-1), max=0.0),
        a_long,
    )
    stuck_turning = hard_steer & can_move & (sp.abs() < 0.06)
    a_long = torch.where(stuck_turning, torch.maximum(a_long, (0.08 - sp) / hdt), a_long)
    if allow_reverse:
        # A nose-in car with no reverse gear cannot escape: the forward
        # creep arc (radius R_min) dips toward the wall and burns its
        # clearance before the heading comes around. When the carrot is
        # behind AND the nose is against the wall, back out with
        # opposite steer -- reversing with delta rotates the heading
        # the other way, exactly as a real car backs out of a spot.
        head_on = (-(nrm * head).sum(-1)).clamp(0.0, 1.0) > 0.6
        nose_blocked = behind & head_on & (d < 0.5 * _gov_rr + 0.02)
        a_long = torch.where(nose_blocked, (-0.10 - sp) / hdt, a_long)
        delta = torch.where(nose_blocked, -delta, delta)
    a_long = torch.clamp(a_long, -a_max_e, a_max_e)

    # semi-implicit: speed, then heading with the new speed, then
    # position. Speed approaches v_lim through the ACTUATOR, not a
    # clamp -- clamping straight to v_lim shed up to ~15x a_max of
    # speed in a single substep when the carrot flipped behind. The
    # brakes are still only a_max strong, so sp may exceed v_lim
    # transiently while shedding speed; the steering clamp below
    # keeps the lateral invariant exact during exactly that window
    # (the vehicle carves a wider arc while braking, as a car does).
    # The plant arm may brake as hard as the vehicle can to keep under v_lim (its stopping speed
    # plans with the gentler of a_brake and a_max, so this is the margin).
    a_stop = a_max_e
    if plant is not None and plant.a_brake > 0.0:
        a_stop = _max_limit(plant.a_brake, a_max_e)
    a_long = torch.clamp(torch.minimum(a_long, (v_lim - sp) / hdt), -a_stop, a_max_e)
    sp_min = -0.25 * vmax if allow_reverse else 0.0
    sp = (sp + hdt * a_long).clamp(torch.full_like(sp, sp_min), torch.full_like(sp, vmax))
    d_cap = torch.atan(a_lat_e * L / sp.square().clamp_min(1e-9))
    delta = torch.clamp(delta, -d_cap, d_cap)
    if plant is not None:
        if within_reach is not None:
            delta = within_reach(delta)
        # The acceleration that reaches sp_next: the speed stays within [sp_min, vmax].
        return delta, (sp - sp0) / hdt, sp, d
    return delta, a_long, sp, d


def bicycle_rollout(
    field: SDFField,
    o,
    th,
    sp,
    goal,
    al,
    be,
    ga,
    steps,
    *,
    rr,
    d_hat,
    dt,
    nsub=1,
    vmax=0.9,
    L=0.035,
    delta_max=0.6,
    a_max=1.5,
    a_lat_max=1.0,
    k_steer=0.8,
    allow_reverse=False,
    material=None,
    lam_soft=None,
    lam_hard=None,
    mat_k_sharp=5.0,
    mat_d_hat_m=3.0,
    body_offsets=None,
    body_rr=None,
    body_gain=1.0,
    track_width=None,
    friction=None,
    ext_force_fn=None,
    ext_steer=True,
):
    """Differentiable *kinematic bicycle* rollout over the same SDF barrier.

    Where :func:`sdf_rollout` integrates a holonomic point (it can translate
    sideways, so a turning radius is meaningless), this promotes heading to
    simulated state and moves like a vehicle::

        th' = (sp / L) * tan(delta)     x' = sp*cos(th)    y' = sp*sin(th)

    The learned coefficients keep their meaning — ``al`` scales the IPC wall
    barrier, ``be`` the goal spring, ``ga`` damping — but they act through the
    vehicle's actuators instead of directly on velocity:

    * longitudinal: ``a = clamp(F . heading - ga*sp, +-a_max)`` — the barrier
      decelerates an approach head-on, the goal spring accelerates, damping is
      drag on speed;
    * steering: pure pursuit toward ``goal`` (the carrot the navigator already
      feeds), ``delta = atan2(2 L sin(alpha), L_d)``, plus a bounded barrier
      bias ``k_steer * tanh(F_bar . left)`` so walls *steer* the vehicle away
      rather than shoving it sideways (a car cannot strafe);
    * the lateral-acceleration cap ``sp^2 * |tan(delta)| / L <= a_lat_max``
      makes it slow down for corners on its own — the single cheapest thing
      that reads as "vehicle" instead of "dot".

    ``delta_max`` fixes the minimum turning radius ``R_min = L / tan(delta_max)``.
    Speed is forward-only in ``[0, vmax]``: a carrot behind the vehicle produces
    an arcing turn-around at full steer, not a reverse. Everything is built from
    smooth/clamped torch ops, so gradients flow for self-supervised training
    exactly as they do through :func:`sdf_rollout`.

    Args are as :func:`sdf_rollout` except the state: ``th`` and ``sp`` are
    ``[B]`` heading (radians) and speed. Returns ``(o, th, sp, min_clearance)``.

    ``material`` (+ ``[B]`` ``lam_soft``/``lam_hard``) adds the material-aware
    force (:func:`_material_force`) to BOTH couplings a bicycle has: the
    longitudinal projection (F . heading — a hazard dead ahead brakes) AND the
    steering bias (F_mat joins F_rep in the tanh term — a lateral risk gradient
    turns the wheel). The steering coupling is a deliberate adaptation of the
    ported method to vehicle dynamics: the source integrates a point mass, so
    its material force bends the trajectory directly; a bicycle discards the
    lateral force component, and without the steer term the whole feature would
    degenerate to speed modulation. No repulsive-only clamp is needed (unlike
    the IPC bias): both material terms already point away from risk/hazard.
    ``None`` (the default) is bit-for-bit the pre-parameter behaviour.

    Three optional vehicle refinements, each **bit-for-bit the legacy path when
    left at ``None``** (they are multiplications by 1.0 or a single un-taken
    branch), so every golden trace and every ``.cvcnav`` weight stays valid:

    * ``body_offsets`` + ``body_rr`` — **footprint**. By default the vehicle is
      one disc of radius ``rr`` at the rear axle, which at the canonical
      ``rr=0.15, L=0.035`` is 4.3 wheelbases of collision radius against ~0.8
      for a disc that merely circumscribes a car. ``body_offsets`` is a
      sequence of longitudinal offsets (normalized units, along the heading,
      from the rear axle) at which to place discs of radius ``body_rr``; a car
      is ``(0.0, L/2, L)`` at ``body_rr ~ half-width``. Clearance becomes the
      MIN over discs and the barrier force their SUM, so the nose is pushed off
      a wall the rear axle cannot see. Costs one ``field.sample`` per disc.

      **Set ``body_gain`` when you use this.** The summed barrier is a K-times
      gain on ``al``, which is a learned coefficient fit for ONE sample point,
      so K overlapping discs multiply the repulsion by up to K. Left
      uncorrected the vehicle does not break, it becomes TIMID: more standoff,
      fewer collisions, and a longer time to goal, so it misses any fixed
      budget. ``body_gain = 1/len(body_offsets)`` cancels it. Measured on the
      city story, 5 seeds x 4 agents, at two fixed budgets::

          arm                    reach@700  reach@1600  pen/agent  clearance
          disc 0.150 (legacy)       45%         75%        2.9      2.92 m
          fp3 0.150, gain 1          0%         30%        2.8      3.65 m
          fp3 0.150, gain 1/3       35%         60%        2.8      3.65 m
          fp3 0.075, gain 1/3       50%         60%        7.2      2.59 m

      **Use full radius with gain 1/n.** Gain-corrected it keeps the lower
      collision rate AND ~0.7 m more standoff while recovering most of the
      reach. The last row is the trap: shrinking the discs looks best at a
      tight budget, but by 1600 ticks it has the SAME reach as full radius and
      2.5x the collisions — a body that small threads gaps it should not fit
      through, and the extra reach was only ever borrowed from safety.
    * ``track_width`` — **steering lock**. The bicycle's ``delta`` is the
      virtual centre-wheel angle; on a real Ackermann axle the INNER wheel
      reaches the mechanical lock first, so the achievable virtual angle is
      ``atan(L / (L/tan(delta_max) + track_width/2))``, not ``delta_max``. At
      ``track_width = 0.6 L`` that is a 14% smaller steer and a 20% larger
      ``R_min`` — a real constraint, not a rounding correction.
    * ``friction`` — **material grip**. Any sampler with ``sample(o) -> mu[B]``
      where ``mu = 1`` is the reference dry surface (see
      ``grl_snam.material.FrictionField``). Both actuator limits are friction-
      limited in reality, so ``a_max`` and ``a_lat_max`` are scaled by ``mu``:
      on ice the corner-speed cap ``sqrt(mu a_lat_max / kappa)`` and the
      stopping-distance governor ``sqrt(2 mu a_max (d - rr/2))`` both collapse
      together. Note this is understeer-as-a-curvature-limit, NOT a sideslip
      skid: a kinematic bicycle has no lateral velocity state, so the vehicle
      runs wide rather than fishtailing. mu is sampled at the CURRENT position,
      so a vehicle that enters ice at speed genuinely cannot brake in time --
      that is the intended failure mode, not a bug. To let the vehicle
      ANTICIPATE instead, give the coefficient net mu as a sixth feature
      (:func:`coef_feats` ``friction=``) starting from a
      :func:`widen_coef_mlp` copy of a trained net; see "Grip" in
      docs/MATERIAL_NAV.md.

    ``ext_force_fn`` (``o -> [B,2]``) adds a caller's force to the longitudinal
    projection and, while ``ext_steer`` is true (the default), to the steering
    bias: libcvc's ``ext_force`` and its ``steer`` flag.
    """
    hdt = dt / nsub
    minclr = torch.full((o.shape[0],), 9.9, device=o.device)
    ctl = dict(
        rr=rr,
        d_hat=d_hat,
        dt=hdt,
        vmax=vmax,
        L=L,
        delta_max=delta_max,
        a_max=a_max,
        a_lat_max=a_lat_max,
        k_steer=k_steer,
        allow_reverse=allow_reverse,
        material=material,
        lam_soft=lam_soft,
        lam_hard=lam_hard,
        mat_k_sharp=mat_k_sharp,
        mat_d_hat_m=mat_d_hat_m,
        body_offsets=body_offsets,
        body_rr=body_rr,
        body_gain=body_gain,
        track_width=track_width,
        friction=friction,
        ext_force_fn=ext_force_fn,
        ext_steer=ext_steer,
    )
    for _ in range(steps):
        for _s in range(nsub):
            # The controller (bike_control), then the kinematic update: heading with the new
            # speed, then position.
            delta, _a_long, sp, d = bike_control(field, o, th, sp, goal, al, be, ga, **ctl)
            minclr = torch.minimum(minclr, d.detach())
            th = th + hdt * (sp / L) * torch.tan(delta)
            head = torch.stack([torch.cos(th), torch.sin(th)], -1)
            o = o + hdt * sp.unsqueeze(-1) * head
    return o, th, sp, minclr


def ackermann_wheel_angles(delta, L: float, track_width: float):
    """Split the bicycle's virtual centre-wheel angle into per-wheel angles.

    Returns ``(delta_left, delta_right)``.  This is the *rendering* half of
    Ackermann geometry and changes nothing about where the vehicle goes: the
    kinematic bicycle already IS the exact kinematic reduction of an Ackermann
    axle, and ``delta`` is precisely the virtual angle these two bracket.  Use
    it to pose front-wheel pivots in a viewer; do not feed it back into the
    rollout.

    From the shared instantaneous centre on the rear-axle line at radius
    ``R = L/tan(delta)``, the inner wheel (the one on the inside of the turn)
    subtends ``atan(L / (R - t/2))`` and the outer ``atan(L / (R + t/2))``.
    Written through ``tan(delta)`` rather than ``R`` so ``delta = 0`` is a
    plain 0/0-free zero instead of a division by an infinite radius.

    ``delta > 0`` is a left turn, so the left wheel is the inner one and
    ``|delta_left| > |delta| > |delta_right|``.
    """
    t = torch.tan(delta) if torch.is_tensor(delta) else math.tan(delta)
    k = 0.5 * float(track_width) / float(L)
    if torch.is_tensor(delta):
        return torch.atan(t / (1.0 - k * t)), torch.atan(t / (1.0 + k * t))
    return math.atan(t / (1.0 - k * t)), math.atan(t / (1.0 + k * t))


def ackermann_delta_max(L: float, delta_max: float, track_width: float) -> float:
    """The virtual steer limit once the INNER wheel's mechanical lock binds.

    The inner wheel always out-steers the virtual one, so it reaches
    ``delta_max`` first and the achievable virtual angle is strictly smaller:
    ``atan(L / (L/tan(delta_max) + t/2))``.  This is the same quantity
    ``bicycle_rollout(track_width=...)`` applies internally, exposed so a
    caller can report the honest ``R_min = L/tan(.)`` without re-deriving it.
    """
    return math.atan(L / (L / math.tan(delta_max) + 0.5 * float(track_width)))


def _logit(x: float) -> float:
    """Inverse of sigmoid: the last-layer bias that makes a sigmoid lam head start at ``x*max``.
    Caller guarantees 0 < x < 1 (see CoefMLP._check_sigmoid_init)."""
    return math.log(x / (1.0 - x))


class CoefMLP(nn.Module):
    """Predict ``(alpha, beta, gamma)`` from local SDF features, biased toward the
    known-good navigating regime (``bias``) so the self-supervised optimizer starts
    in — and stays near — the stable basin."""

    def __init__(
        self,
        hidden=64,
        bias=(1.0, 3.0, 4.0),
        in_dim=5,
        use_mu=False,
        use_risk=False,
        use_lam=False,
        lam_init=0.4,
        use_lam_hard=False,
        lam_hard_init=1.0,
        lam_sigmoid=False,
        lam_soft_max=5.0,
        lam_hard_max=10.0,
        use_state=False,
    ):
        super().__init__()
        #: ``use_state``: the drive's state appends :data:`STATE_FEATS` (progress, speed,
        #: progress rate, time on the leg) after the probe features, from a :class:`DriveState`.
        #: Only the torch drives compute them (``sdf_eval.seek_drive`` and the trainer's task
        #: objective); libcvc's C++ drive does not, so such a net does not export to ``.cvcnav``.
        self.use_state = bool(use_state)
        if self.use_state and int(in_dim) != 5 + len(STATE_FEATS):
            raise ValueError(
                f"a state net reads {5 + len(STATE_FEATS)} features (5 + {', '.join(STATE_FEATS)})"
                f", not in_dim={in_dim}"
            )
        #: 5 = the original [phi, goal_dist, gdir_x, gdir_y, align]; then the OPTIONAL
        #: probe features append in a fixed order: mu (grip) if use_mu, then risk
        #: (terrain-risk lookahead) if use_risk (see :func:`coef_feats`). Stored so the
        #: exporter and the C++ twin can read the stride off the model instead of
        #: assuming. use_mu/use_risk disambiguate which optional column an in_dim==6 net
        #: carries (a bare 6-in net is grip, the historical widen_coef_mlp output).
        self.in_dim = int(in_dim)
        self.use_mu = bool(use_mu)
        self.use_risk = bool(use_risk)
        #: ``use_lam`` adds a 4th OUTPUT, the learned material-reroute strength lam_soft
        #: (see :meth:`coeffs_and_lam`). ``use_lam_hard`` adds a 5th, lam_hard — the paper's
        #: two-head reroute (App A.4). A two-head net is always ``lam_sigmoid`` (the paper form
        #: lam = lam_max*sigmoid(head), material_nav.py:175-176), which the exporter writes as
        #: .cvcnav format v2. A lone lam_soft (``use_lam`` only, no sigmoid) keeps the historical
        #: single uniform ``softplus(net + log(expm1(out_bias)))`` (v1) so old blobs are unchanged.
        self.use_lam = bool(use_lam)
        self.use_lam_hard = bool(use_lam_hard)
        if self.use_lam_hard and not self.use_lam:
            raise ValueError("use_lam_hard requires use_lam (lam_hard is the 5th output, col 4)")
        #: A two-head net is the paper's sigmoid form; a single lam_soft can opt in explicitly.
        self.lam_sigmoid = bool(lam_sigmoid) or self.use_lam_hard
        self.lam_soft_max = float(lam_soft_max)
        self.lam_hard_max = float(lam_hard_max)
        self.out_dim = 3 + (1 if self.use_lam else 0) + (1 if self.use_lam_hard else 0)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.out_dim),
        )
        self.register_buffer("bias", torch.tensor(bias))  # abg raw bias (unchanged)
        if self.use_lam and not self.lam_sigmoid:
            # v1 single-softplus lam_soft: softplus(0 + log(expm1(lam_init))) == lam_init at the
            # zero column. Requires lam_init > 0: log(expm1(0)) is -inf (a DEAD lam head — 0 with
            # zero gradient), and log(expm1(<0)) is NaN (poisons the drive/loss/.cvcnav).
            if not (float(lam_init) > 0.0):
                raise ValueError(
                    f"use_lam requires lam_init > 0 (softplus init is -inf at 0, NaN below); "
                    f"got {lam_init!r}"
                )
            self.register_buffer("lam_raw_bias", torch.tensor(float(lam_init)))
        if self.lam_sigmoid:
            # Sigmoid lam heads: lam = lam_max*sigmoid(head), so the init bias lives in the LAST
            # Linear layer's bias (logit(init/max)), NOT the softplus-fold buffer. Requires
            # 0 < init < max (logit is +/-inf otherwise). A freshly-built net thus starts at the
            # requested init (add_lam_heads re-asserts these when lifting a trained net).
            self._check_sigmoid_init(float(lam_init), self.lam_soft_max, "lam_init/--lam-soft")
            with torch.no_grad():
                self.net[-1].bias[3] = _logit(float(lam_init) / self.lam_soft_max)
                if self.use_lam_hard:
                    self._check_sigmoid_init(
                        float(lam_hard_init), self.lam_hard_max, "lam_hard_init/--lam-hard-init"
                    )
                    self.net[-1].bias[4] = _logit(float(lam_hard_init) / self.lam_hard_max)

    @staticmethod
    def _check_sigmoid_init(init, mx, name):
        if not (0.0 < init < mx):
            raise ValueError(
                f"a sigmoid lam head needs 0 < {name} < its max ({mx}); got {init!r} "
                f"(logit(init/max) is +/-inf outside that range)"
            )

    def full_out_bias(self) -> torch.Tensor:
        """The RAW pre-softplus bias the exporter writes as ``out_bias``. For a sigmoid net
        (v2) it is the 3 abg biases only — the lam heads' init is carried in the last Linear
        layer's bias, not here. For a v1 single-softplus lam net it is abg + lam_init, so the
        whole output stack is one uniform softplus the C++ folds log(expm1) at load."""
        if self.lam_sigmoid:
            return self.bias
        if self.use_lam:
            return torch.cat([self.bias, self.lam_raw_bias.reshape(1)])
        return self.bias

    def _outputs(self, feat):
        net_out = self.net(feat)  # [N, out_dim]
        if not self.lam_sigmoid:
            raw = net_out + torch.log(torch.expm1(self.full_out_bias())).unsqueeze(0)
            return F.softplus(raw)
        # Two-head sigmoid (v2): abg keep the softplus(log(expm1)) fold; the lam columns are
        # lam_max*sigmoid(head) (the head bias is already in net[-1].bias). Byte-parity with the
        # C++ coef_mlp forward (kFlagLamSigmoid) and material_nav.py:175-176.
        abg = F.softplus(net_out[:, :3] + torch.log(torch.expm1(self.bias)).unsqueeze(0))
        cols = [abg, self.lam_soft_max * torch.sigmoid(net_out[:, 3:4])]
        if self.use_lam_hard:
            cols.append(self.lam_hard_max * torch.sigmoid(net_out[:, 4:5]))
        return torch.cat(cols, dim=1)

    def forward(self, feat):
        c = self._outputs(feat)
        return c[:, 0], c[:, 1], c[:, 2]

    def coeffs_and_lam(self, feat):
        """``(alpha, beta, gamma, lam_soft)`` — or ``(..., lam_soft, lam_hard)`` for a two-head
        net (``use_lam_hard``). lam_soft/lam_hard are the LEARNED per-agent reroute strengths
        (F_soft = -lam_soft*grad risk, F_hard = -lam_hard*db*grad phi), the deployable
        replacement for the fixed ``--lam-soft`` / ``--lam-hard`` dials. Requires ``use_lam``."""
        if not self.use_lam:
            raise RuntimeError("this CoefMLP has no lam head (use_lam=False)")
        c = self._outputs(feat)
        if self.use_lam_hard:
            return c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4]
        return c[:, 0], c[:, 1], c[:, 2], c[:, 3]


#: A state net's extra inputs (``CoefMLP(use_state=True)``), in column order, each from the drive's
#: :class:`DriveState`: the distance left to the goal over the leg's first (1 at the start, 0 at
#: the goal); the speed over ``vmax``; the progress rate, an exponential average (time constant
#: :data:`STATE_RATE_TICKS` ticks) of each tick's progress toward the goal over ``vmax * dt`` (1
#: at full speed straight at it, 0 stalled, negative moving away); and the ticks on the leg over
#: :data:`STATE_TICKS`.
STATE_FEATS = ("progress", "speed", "rate", "elapsed")
#: The time on a leg that :data:`STATE_FEATS`' ``elapsed`` reads as 1: the seek drive's 1000 ticks.
STATE_TICKS = 1000
#: The progress rate's time constant, ticks (~1 s at dt 0.06).
STATE_RATE_TICKS = 17.0


class DriveState:
    """What a state net (:data:`STATE_FEATS`) reads of a drive, per agent: the leg's first
    distance to the goal ``r0``, the last distance ``r``, the progress rate and the ticks on the
    leg. Kept without gradient: the net reads them as observations. :meth:`start` begins a leg
    (all agents, or those in a mask), :meth:`feats` gives the columns at ``v``, :meth:`advance`
    records a tick's move (only for the agents in ``live``)."""

    def __init__(self, o, goal, *, vmax: float, dt: float):
        self.vmax, self.dt = float(vmax), float(dt)
        self.decay = math.exp(-1.0 / STATE_RATE_TICKS)
        with torch.no_grad():
            r = (goal - o).norm(dim=-1).detach()
            self.r0 = r.clamp_min(1e-6)
            self.r = r.clone()
            self.rate = torch.zeros_like(r)
            self.age = torch.zeros_like(r)

    def start(self, o, goal, mask=None) -> None:
        with torch.no_grad():
            r = (goal - o).norm(dim=-1).detach()
            if mask is None:
                mask = torch.ones_like(r, dtype=torch.bool)
            self.r0 = torch.where(mask, r.clamp_min(1e-6), self.r0)
            self.r = torch.where(mask, r, self.r)
            self.rate = torch.where(mask, torch.zeros_like(r), self.rate)
            self.age = torch.where(mask, torch.zeros_like(r), self.age)

    def feats(self, v) -> torch.Tensor:
        with torch.no_grad():
            sp = v.detach().norm(dim=-1) / self.vmax
            cols = [(self.r / self.r0).clamp(0.0, 2.0), sp, self.rate, self.age / STATE_TICKS]
            return torch.stack(cols, -1)

    def advance(self, o, goal, live=None) -> None:
        with torch.no_grad():
            r = (goal - o).norm(dim=-1).detach()
            step = ((self.r - r) / (self.vmax * self.dt)).clamp(-1.0, 1.0)
            rate = self.decay * self.rate + (1.0 - self.decay) * step
            if live is None:
                self.r, self.rate, self.age = r, rate, self.age + 1.0
            else:
                self.r = torch.where(live, r, self.r)
                self.rate = torch.where(live, rate, self.rate)
                self.age = torch.where(live, self.age + 1.0, self.age)

    def detach_rows(self) -> dict:
        """The state as a dict of tensors (a leg's, to carry across trainer steps)."""
        return {"r0": self.r0, "r": self.r, "rate": self.rate, "age": self.age}

    @classmethod
    def of(cls, rows: dict, *, vmax: float, dt: float) -> DriveState:
        st = cls.__new__(cls)
        st.vmax, st.dt = float(vmax), float(dt)
        st.decay = math.exp(-1.0 / STATE_RATE_TICKS)
        st.r0, st.r, st.rate, st.age = (rows[k].clone() for k in ("r0", "r", "rate", "age"))
        return st


def wants_state(model) -> bool:
    """Whether ``model`` is a state net (:data:`STATE_FEATS`)."""
    return bool(getattr(model, "use_state", False))


def coef_feats(
    field: SDFField,
    o,
    goal,
    friction=None,
    mu_lookahead=0.3,
    mu_probes=3,
    material=None,
    risk_lookahead=0.3,
    risk_probes=3,
    state=None,
):
    """Local features for ``CoefMLP``: ``[phi, goal_dist, goal_dir_x, goal_dir_y,
    goal·wall_normal]`` — the last says whether a wall stands between agent and goal.

    ``friction`` (a :class:`grl_snam.material.FrictionField`) appends the sampled
    grip ``mu`` as the next feature. Without it the drive discovers ice only by
    standing on it — the stopping governor has already budgeted for grip it no
    longer has — so anticipation has to come through the coefficients, and they
    cannot anticipate what they cannot see.

    ``material`` (a :class:`grl_snam.material.MaterialField`) appends the WORST
    terrain risk ``r~`` between here and the carrot as the next feature (after mu
    when both are given) — the terrain-risk analogue of the grip probe. Like grip,
    the drive otherwise only reacts to risk it is already standing in (the material
    force pushes down-gradient at the current cell); the lookahead is what lets the
    coefficients see risky ground *ahead* and act before entering it. MAX along the
    ray (not min), because a risk patch you are about to cross should read as risky.

    ``state`` (``[n, 4]``, :meth:`DriveState.feats`) appends a state net's
    :data:`STATE_FEATS` last.

    ``None`` for all three (the default) returns the 5-feature vector bit-for-bit, so every
    trained ``.cvcnav`` weight file stays loadable and the C++/native ``coef_feats``
    twin agrees. A widened net is NOT a retrain from scratch: :func:`widen_coef_mlp`
    (grip) / :func:`add_risk_feature` (risk) lift a trained net into one whose new
    column is zero — output-identical at init — so fine-tuning starts inside the
    known-good basin rather than the collapsed one a fresh init lands in.
    """
    phi, nrm = field.sample(o)
    dg = goal - o
    gd = dg.norm(dim=-1, keepdim=True)
    gdir = dg / (gd + 1e-6)
    align = (gdir * nrm).sum(-1, keepdim=True)
    cols = [phi.unsqueeze(-1), gd, gdir, align]
    if friction is not None:
        # The WORST grip between here and the carrot, not the grip underfoot.
        # Sampling mu at ``o`` (the first version of this) cannot support
        # anticipation even in principle: it says what the vehicle is standing
        # ON, never what it is about to hit, so there is no signal to slow down
        # for. The dynamics already react to current mu -- a_max and a_lat_max
        # scale by it -- so what the coefficients need is the part the dynamics
        # cannot see yet.
        #
        # Probe out to ``mu_lookahead`` along the carrot direction, never past
        # the carrot itself, and take the MIN. Min rather than mean because a
        # short ice patch you are about to cross should read as ice, not as
        # mostly-dry. Includes o, so a uniform surface gives exactly the old
        # value and the feature degrades gracefully.
        reach = gd.clamp(max=float(mu_lookahead))
        probes = [friction.sample(o)]
        for k in range(1, int(mu_probes) + 1):
            probes.append(friction.sample(o + (k / float(mu_probes)) * reach * gdir))
        cols.append(torch.stack(probes, -1).min(dim=-1).values.unsqueeze(-1))
    if material is not None:
        # The WORST terrain risk between here and the carrot -- the mirror of the mu
        # probe, but MAX not MIN, because a risk patch ahead should read as risky, not
        # averaged away. material.sample(o) -> (risk, phi_m, grad_r, grad_phi); we take
        # risk[..,0]. Probe out to ``risk_lookahead`` along the carrot (never past it),
        # include o so uniform ground gives the underfoot value and the feature degrades
        # gracefully. grid_sample is autograd-friendly, so this is differentiable through
        # the trajectory -- the seam a risk-exposure loss needs.
        reach = gd.clamp(max=float(risk_lookahead))
        rprobes = [material.sample(o)[0].unsqueeze(-1)]
        for k in range(1, int(risk_probes) + 1):
            rprobes.append(
                material.sample(o + (k / float(risk_probes)) * reach * gdir)[0].unsqueeze(-1)
            )
        cols.append(torch.cat(rprobes, -1).max(dim=-1).values.unsqueeze(-1))
    if state is not None:
        cols.append(state.to(phi.dtype))
    return torch.cat(cols, -1)


def widen_coef_mlp(model: CoefMLP) -> CoefMLP:
    """Lift a trained 5-feature ``CoefMLP`` to a 6-feature one that sees grip.

    The new mu column of the first layer is ZERO, so the widened net computes
    exactly the same function of the original five features — identical outputs,
    bit-for-bit, on any input whose first five columns match. That matters
    because training this net from a fresh init is known to collapse reach
    against the shipped seed; starting from a provably-equivalent copy means the
    only thing fine-tuning can do is discover a use for mu, from inside the
    basin that already works.

    Returns a new model; the input is untouched.
    """
    if model.in_dim != 5:
        raise ValueError(f"expected a 5-feature CoefMLP, got in_dim={model.in_dim}")
    first = model.net[0]
    hidden = first.out_features
    out = CoefMLP(hidden=hidden, bias=tuple(model.bias.tolist()), in_dim=6, use_mu=True)
    with torch.no_grad():
        out.net[0].weight.zero_()
        out.net[0].weight[:, :5].copy_(first.weight)
        out.net[0].bias.copy_(first.bias)
        for i in (2, 4):
            out.net[i].weight.copy_(model.net[i].weight)
            out.net[i].bias.copy_(model.net[i].bias)
        out.bias.copy_(model.bias)
    return out


def add_risk_feature(model: CoefMLP) -> CoefMLP:
    """Lift a trained ``CoefMLP`` into one that sees a terrain-risk lookahead — the
    risk twin of :func:`widen_coef_mlp`. Appends ONE input column (the last), zero in
    the first layer, so the new net computes exactly the same function of the original
    features — bit-for-bit identical outputs on any input whose leading columns match —
    and only fine-tuning can discover a use for the risk feature, from inside the basin
    that already works. Works on a 5-feature net (-> 6, base+risk) or a grip-widened
    6-feature net (-> 7, base+mu+risk); ``use_mu`` is preserved. Returns a new model.
    """
    if getattr(model, "use_risk", False):
        raise ValueError("add_risk_feature: model already has the risk feature")
    n = model.in_dim
    first = model.net[0]
    hidden = first.out_features
    out = CoefMLP(
        hidden=hidden,
        bias=tuple(model.bias.tolist()),
        in_dim=n + 1,
        use_mu=getattr(model, "use_mu", False),
        use_risk=True,
    )
    with torch.no_grad():
        out.net[0].weight.zero_()
        out.net[0].weight[:, :n].copy_(first.weight)  # risk column stays 0
        out.net[0].bias.copy_(first.bias)
        for i in (2, 4):
            out.net[i].weight.copy_(model.net[i].weight)
            out.net[i].bias.copy_(model.net[i].bias)
        out.bias.copy_(model.bias)
    return out


def add_lam_head(model: CoefMLP, lam_init: float = 0.4) -> CoefMLP:
    """Lift a trained ``CoefMLP`` into one that also OUTPUTS the material-reroute strength
    lam_soft — the learned, deployable replacement for the fixed ``lam_soft`` dial. Appends
    ONE output column (the last), zero in the final layer, so lam_soft starts at the constant
    ``lam_init`` and the (alpha,beta,gamma) outputs are bit-for-bit unchanged — only fine-
    tuning can discover a use for a position-dependent lam. Preserves the input feature flags
    (typically a risk net, so the net can see risk to decide lam). Returns a new model."""
    if getattr(model, "use_lam", False):
        raise ValueError("add_lam_head: model already has a lam head")
    first = model.net[0]
    hidden = first.out_features
    out = CoefMLP(
        hidden=hidden,
        bias=tuple(model.bias.tolist()),
        in_dim=model.in_dim,
        use_mu=getattr(model, "use_mu", False),
        use_risk=getattr(model, "use_risk", False),
        use_lam=True,
        lam_init=lam_init,
    )
    with torch.no_grad():
        out.net[0].weight.copy_(first.weight)
        out.net[0].bias.copy_(first.bias)
        out.net[2].weight.copy_(model.net[2].weight)
        out.net[2].bias.copy_(model.net[2].bias)
        # final layer: rows 0..2 = the abg head (copied), row 3 = lam (ZERO -> lam == lam_init)
        out.net[4].weight.zero_()
        out.net[4].bias.zero_()
        out.net[4].weight[:3].copy_(model.net[4].weight)
        out.net[4].bias[:3].copy_(model.net[4].bias)
        out.bias.copy_(model.bias)
    return out


def add_lam_heads(
    model: CoefMLP,
    soft_init: float = 0.4,
    hard_init: float = 1.0,
    lam_soft_max: float = 5.0,
    lam_hard_max: float = 10.0,
) -> CoefMLP:
    """Lift a trained ``CoefMLP`` into the paper's TWO-head sigmoid-bounded reroute net (the
    deployable .cvcnav format v2): appends BOTH lam_soft (col 3) and lam_hard (col 4) as
    ``lam_max*sigmoid(head)`` outputs (material_nav.py:175-176). Mirrors :func:`add_lam_head`
    but basin-preserving for TWO heads: the appended final-layer weight rows are zeroed and
    their biases set to ``logit(init/max)``, so each lam starts at its constant init; the
    (alpha,beta,gamma) rows are copied verbatim so abg is bit-for-bit unchanged at init. Unlike
    the v1 single-softplus :func:`add_lam_head`, the lam columns are sigmoid-bounded, so this net
    exports as format v2 (kFlagLamSigmoid) and hard-fails to load on a pre-v2 libcvc host.
    Returns a new model."""
    if getattr(model, "use_lam", False):
        raise ValueError("add_lam_heads: model already has a lam head")
    first = model.net[0]
    hidden = first.out_features
    out = CoefMLP(
        hidden=hidden,
        bias=tuple(model.bias.tolist()),
        in_dim=model.in_dim,
        use_mu=getattr(model, "use_mu", False),
        use_risk=getattr(model, "use_risk", False),
        use_lam=True,
        lam_init=soft_init,
        use_lam_hard=True,
        lam_hard_init=hard_init,
        lam_soft_max=lam_soft_max,
        lam_hard_max=lam_hard_max,
    )
    with torch.no_grad():
        out.net[0].weight.copy_(first.weight)
        out.net[0].bias.copy_(first.bias)
        out.net[2].weight.copy_(model.net[2].weight)
        out.net[2].bias.copy_(model.net[2].bias)
        # final layer: rows 0..2 = the abg head (copied verbatim), rows 3/4 = the lam heads with
        # ZERO weights so they are position-independent at init, biases = logit(init/max) so they
        # start at soft_init / hard_init (a sigmoid net's init lives in the last-layer bias).
        out.net[4].weight.zero_()
        out.net[4].weight[:3].copy_(model.net[4].weight)
        out.net[4].bias[:3].copy_(model.net[4].bias)
        out.net[4].bias[3] = _logit(float(soft_init) / lam_soft_max)
        out.net[4].bias[4] = _logit(float(hard_init) / lam_hard_max)
        out.bias.copy_(model.bias)
    return out
