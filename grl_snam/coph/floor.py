"""Demo 2c's floor, without torch: the coverage cells, how a move covers them, and the spills.

:mod:`grl_snam.coph.coverage_demo` runs the episodes with these, and
:mod:`grl_snam.coph.timeline` draws them with the same functions. The viewer's web page has no torch,
so this module imports only numpy.
"""

from __future__ import annotations

import math

import numpy as np

COLS, ROWS = 8, 6
#: The lattice's nodes, row by row from the south-west corner, 1 m apart.
NODES = tuple((float(c), float(r)) for r in range(ROWS) for c in range(COLS))
EDGES = tuple(
    [(r * COLS + c, r * COLS + c + 1) for r in range(ROWS) for c in range(COLS - 1)]
    + [(r * COLS + c, (r + 1) * COLS + c) for r in range(ROWS - 1) for c in range(COLS)]
)
CELL = 0.5  # coverage cell side (m)
BRUSH = 0.6  # a cell is covered when a robot's centre passes within this of its centre (m): a
# pass along a lane covers its blocks with 0.1 m to spare, so passes overlap, as cleaning robots'
# do
BACKGROUND = 0.02  # the dry floor's risk (the hazard demo's background)


def grid(spec):
    """The coverage cells' centres, (n, 2), row by row from the south-west corner."""
    c = spec["coverage"]
    xs = c["x0"] + (np.arange(c["cols"]) + 0.5) * c["cell"]
    ys = c["y0"] + (np.arange(c["rows"]) + 0.5) * c["cell"]
    return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)


def block_cells(spec):
    """Per node, the indices of the coverage cells in its 1 m block, (nodes, k)."""
    centres = grid(spec)
    nodes = np.asarray(spec["network_nodes"], float)
    half = 0.5 + 1e-9
    return np.array([np.flatnonzero(np.all(np.abs(centres - n) <= half, axis=1)) for n in nodes])


def swept(centres, a, b, brush=BRUSH):
    """Which cells a robot's centre passes within ``brush`` of, moving straight from ``a`` to
    ``b``: a mask over ``centres``."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = b - a
    t = np.clip((centres - a) @ d / (d @ d + 1e-20), 0.0, 1.0)
    return np.linalg.norm(centres - (a + t[:, None] * d), axis=1) <= brush + 1e-12


def first_cover(spec, poses):
    """When each cell was first covered along ``poses`` (``(t, [qx, qy, ...])`` in time order),
    exactly as the runner counts it: inf where never."""
    centres = grid(spec)
    brush = spec["coverage"]["brush"]
    out = np.full(len(centres), np.inf)
    prev = None
    for t, x in poses:
        q = np.asarray(x[:2], float)
        mask = swept(centres, q if prev is None else prev, q, brush) & np.isinf(out)
        out[mask] = t
        prev = q
    return out


def spill_risk(spills, q, t, cleaned=None, background=BACKGROUND):
    """The true risk at points ``q`` (..., 2) at time ``t``: the background plus every spill that
    has appeared by ``t`` and is not cleaned by then (``cleaned``: {id: time})."""
    q = np.asarray(q, float)
    value = np.full(q.shape[:-1], background)
    for s in spills:
        if s["time"] > t + 1e-9 or (cleaned and cleaned.get(s["id"], math.inf) <= t + 1e-9):
            continue
        z = ((q[..., 0] - s["x"]) ** 2 + (q[..., 1] - s["y"]) ** 2) / s["sigma"] ** 2
        value = value + s["amplitude"] * np.exp(-0.5 * z)
    return value
