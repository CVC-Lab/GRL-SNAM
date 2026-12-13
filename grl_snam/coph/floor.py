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


def floor_mask(spec):
    """Which coverage cells are floor: those in a node's block. Every cell on the open floor; a
    blocked block's cells are not floor, so no robot needs to cover them."""
    mask = np.zeros(len(grid(spec)), bool)
    mask[block_cells(spec).ravel()] = True
    return mask


# ── the floors: the topology ladder ────────────────────────────────────────────────────────────

WALL = 0.05  # a wall's drawn half thickness (m); its ends are round
HIT = 0.12  # the world's collision margin: a centre this close to an obstacle's surface hits it
ROBOT = 0.30  # a robot's drawn radius (m; ariadne's coph.ROBOT)
#: A wall's radius as an obstacle: its drawn half thickness, so a robot's centre hits it 0.17 m from
#: its line. The router keeps a robot's way on 0.17 m clear of every obstacle's surface
#: (``obstacle_clear``), and a robot already closer has no way on and brakes for good. Grown by the
#: drawn robot's 0.3 m, a wall would leave 0.1 m beside a lane, and the pilot's robots that cut a
#: corner or gave way by a doorway stopped there (seed 81000, 2026-12-11). So the drawn robot can
#: overlap a drawn wall before it hits; ``coverage_demo`` reports each episode's closest approach.
WALL_REACH = WALL

#: Demo 2c's floors, the topology ladder (Yi Wang, 2026-12-09: "obstacles with different
#: topology"). Each is the 8 x 6 lattice, with
#:
#: - ``blocked``: blocks (column, row) that are solid: no node, no lane, no floor to cover, walled
#:   where they meet the floor;
#: - ``walls``: wall runs (x0, y0, x1, y1) on the lines between blocks; no lane crosses one.
#:
#: Both robots start where they do on the open floor, the cleaner at (0, 0), the avoider at (7, 5).
FLOORS = {
    "open": dict(blocked=(), walls=(), shape="one open room"),
    "island": dict(
        blocked=((3, 2), (4, 2), (3, 3), (4, 3)),
        walls=(),
        shape="one 2 x 2 island in the middle: one hole, a loop around it",
    ),
    "islands": dict(
        blocked=((2, 1), (2, 2), (5, 3), (5, 4)),
        walls=(),
        shape="two 1 x 2 islands: two holes",
    ),
    "rooms": dict(
        blocked=(),
        walls=(
            (3.5, -0.5, 3.5, 3.5),
            (3.5, 4.5, 3.5, 5.5),
            (3.5, 2.5, 5.5, 2.5),
            (6.5, 2.5, 7.5, 2.5),
        ),
        shape="three rooms joined by two 1 m doorways in a row: no loop",
    ),
    "aisles": dict(
        blocked=(),
        walls=tuple((1.5, r + 0.5, 7.5, r + 0.5) for r in range(ROWS - 1)),
        shape="six dead-end aisles, 1 m wide and 6 m deep, off a 2 m hall",
    ),
}
LADDER = tuple(FLOORS)  # the order the floors are run and reported in


def _runs(units):
    """Unit wall segments ((x0, y0), (x1, y1)), merged into straight runs (x0, y0, x1, y1)."""
    lines = {}
    for (x0, y0), (x1, y1) in units:
        if x0 == x1:
            lines.setdefault(("x", x0), []).append((min(y0, y1), max(y0, y1)))
        else:
            lines.setdefault(("y", y0), []).append((min(x0, x1), max(x0, x1)))
    out = []
    for (axis, at), spans in sorted(lines.items()):
        spans.sort()
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1] + 1e-9:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            out.append((at, a, at, b) if axis == "x" else (a, at, b, at))
    return out


def layout(name):
    """Floor ``name``'s lattice: ``nodes`` (row by row from the south-west, the blocked ones left
    out), ``edges`` between neighbouring nodes no wall separates, ``walls`` (every run, the blocked
    blocks' included) and ``obstacles``: one slab per wall run, as the world and the robots' sensors
    take them (:mod:`grl_snam.coph.shapes`)."""
    f = FLOORS[name]
    blocked = {tuple(b) for b in f["blocked"]}
    units = []
    for c, r in sorted(blocked):
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c + dc, r + dr)
            if n in blocked or not (0 <= n[0] < COLS and 0 <= n[1] < ROWS):
                continue  # the floor's own edge needs no wall: the lanes end 0.5 m inside it
            mx, my = c + dc / 2, r + dr / 2
            if dc:
                units.append(((mx, my - 0.5), (mx, my + 0.5)))
            else:
                units.append(((mx - 0.5, my), (mx + 0.5, my)))
    walls = _runs(units) + [tuple(map(float, w)) for w in f["walls"]]

    def cut(a, b):
        """Whether a wall run crosses the lane between nodes ``a`` and ``b``."""
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        for x0, y0, x1, y1 in walls:
            if x0 == x1 and a[1] == b[1] and abs(mx - x0) < 1e-9 and min(y0, y1) < my < max(y0, y1):
                return True
            if y0 == y1 and a[0] == b[0] and abs(my - y0) < 1e-9 and min(x0, x1) < mx < max(x0, x1):
                return True
        return False

    nodes = [
        (float(c), float(r)) for r in range(ROWS) for c in range(COLS) if (c, r) not in blocked
    ]
    index = {n: k for k, n in enumerate(nodes)}
    edges = []
    for dc, dr in ((1, 0), (0, 1)):  # the lattice's order: every east lane, then every north one
        for r in range(ROWS):
            for c in range(COLS):
                a, b = (float(c), float(r)), (float(c + dc), float(r + dr))
                if a in index and b in index and not cut(a, b):
                    edges.append((index[a], index[b]))
    obstacles = [
        [(x0 + x1) / 2, (y0 + y1) / 2, WALL_REACH, (x1 - x0) / 2, (y1 - y0) / 2]
        for x0, y0, x1, y1 in walls
    ]
    return dict(
        name=name,
        shape=f["shape"],
        nodes=nodes,
        edges=edges,
        walls=[list(w) for w in walls],
        obstacles=obstacles,
        blocked=sorted(blocked),
    )


def topology(name):
    """Floor ``name``'s shape in numbers: its floor blocks, holes (islands, each a loop around
    it), doorways (lanes whose cut splits the floor), and dead ends (aisles: runs of blocks with one
    way in, at least 2 blocks deep)."""
    lay = layout(name)
    n = len(lay["nodes"])
    neighbours = [set() for _ in range(n)]
    for i, j in lay["edges"]:
        neighbours[i].add(j)
        neighbours[j].add(i)

    def parts(skip):
        seen, count = set(), 0
        for s in range(n):
            if s in seen:
                continue
            count += 1
            todo = [s]
            seen.add(s)
            while todo:
                v = todo.pop()
                for w in neighbours[v]:
                    if (min(v, w), max(v, w)) != skip and w not in seen:
                        seen.add(w)
                        todo.append(w)
        return count

    bridges = [e for e in lay["edges"] if parts((min(e), max(e))) > 1]
    # A bridge in a 1-wide run of lanes is not a doorway: count a doorway once per gap in a wall
    # (both its ends are nodes with more than two neighbours, or it leads into a dead end).
    holes = 0
    blocked = set(map(tuple, lay["blocked"]))
    left = set(blocked)
    while left:
        group, todo = set(), [left.pop()]
        while todo:
            b = todo.pop()
            group.add(b)
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                m = (b[0] + dc, b[1] + dr)
                if m in left:
                    left.discard(m)
                    todo.append(m)
        if all(0 < c < COLS - 1 and 0 < r < ROWS - 1 for c, r in group):
            holes += 1
    dead = 0
    for k in range(n):
        if len(neighbours[k]) == 1:
            prev, cur, depth = None, k, 1
            while True:
                nxt = [w for w in neighbours[cur] if w != prev]
                if len(neighbours[cur]) > 2 or len(nxt) != 1:
                    break
                prev, cur, depth = cur, nxt[0], depth + 1
            if depth >= 3:
                dead += 1
    doors = sum(1 for i, j in bridges if len(neighbours[i]) > 2 and len(neighbours[j]) > 2)
    return dict(
        floor_blocks=n, holes=holes, doorways=doors, dead_ends=dead, walls=len(lay["walls"])
    )
