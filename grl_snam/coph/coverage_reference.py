"""Demo 2c's reference planners: two robots that know the whole floor cover it, for comparison.

Yi Wang, asked what "optimal" should mean (2026-12-09): "Greedy approach or traveling salesman
problem? ... a graph theory problem". Both run here, on the floor's own lanes:

- ``greedy``: whenever a robot has no target it takes the nearest block that neither robot has
  covered or is heading for (the other's target if nothing else is left), and drives to it along the
  shortest lanes, covering every block it passes. Both robots know everything both have covered.
- ``tsp``: two open routes, one from each robot's start, that between them visit every block, the
  longer of the two as short as the search finds (a min-max two-path travelling-salesman problem).
  :func:`lower_bound` bounds it from below; a route that meets the bound is optimal.

A robot covers a block by passing through its node: the block's four cells are 0.35 m from it,
inside the 0.6 m brush, and a lane covers only the blocks of the nodes along it. Lanes are 1 m, so
distances are metres along lanes; :data:`SPEED` turns them into seconds. The references only cover:
they see no spills and do not clean, and their robots turn on the spot and never meet. The episodes'
robots also clean spills and avoid each other, so a reference's time is a floor under theirs.

Numpy only, like :mod:`grl_snam.coph.floor`.
"""

from __future__ import annotations

import math

import numpy as np

#: The references' speed (m/s): the hazard demo's reference speed (``hazard_oracle.simulate``),
#: and demo 2c's robots cruise at 0.31 m/s.
SPEED = 0.3
METHODS = ("greedy", "tsp")


def _graph(spec):
    """The floor's lanes: neighbours per node, all-pairs lane distances (m), and the starts."""
    nodes = np.asarray(spec["network_nodes"], float)
    n = len(nodes)
    neighbours = [[] for _ in range(n)]
    for i, j in spec["network_edges"]:
        neighbours[i].append(j)
        neighbours[j].append(i)
    for nb in neighbours:
        nb.sort()
    dist = np.full((n, n), math.inf)
    for s in range(n):  # unit lanes: breadth first
        dist[s, s] = 0.0
        frontier = [s]
        while frontier:
            nxt = []
            for v in frontier:
                for w in neighbours[v]:
                    if math.isinf(dist[s, w]):
                        dist[s, w] = dist[s, v] + 1.0
                        nxt.append(w)
            frontier = nxt
    starts = [
        int(np.argmin(np.linalg.norm(nodes - np.asarray(x[:2], float), axis=1)))
        for x in spec["initials"]
    ]
    return neighbours, dist, starts


def _step(neighbours, dist, here, target):
    """The next node from ``here`` on a shortest lane path to ``target`` (the lowest index on a
    tie)."""
    return min(w for w in neighbours[here] if dist[w, target] == dist[here, target] - 1.0)


def _walk(neighbours, dist, starts, routes):
    """Both robots driving their routes (node sequences) at once along shortest lanes: the
    covered count after each metre, and each robot's length up to its last new block."""
    covered = {starts[0], starts[1]}
    curve = [len(covered)]
    paths = [[starts[k]] for k in range(2)]
    for k in range(2):
        for v in routes[k]:
            here = paths[k][-1]
            while here != v:
                here = _step(neighbours, dist, here, v)
                paths[k].append(here)
    n = len(dist)
    seen = set(covered)
    for m in range(1, max(len(p) for p in paths)):
        for k in range(2):
            if m < len(paths[k]):
                seen.add(paths[k][m])
        curve.append(len(seen))
        if len(seen) == n:
            break
    return curve, [len(p) - 1 for p in paths]


def _branches(neighbours):
    """The floor's dead ends: per lane end (a node with one neighbour), the chain of nodes from
    it inward while each has two neighbours, the tip first."""
    out = []
    for tip, nb in enumerate(neighbours):
        if len(nb) != 1:
            continue
        chain, prev, cur = [tip], tip, nb[0]
        while len(neighbours[cur]) == 2:
            chain.append(cur)
            prev, cur = cur, next(w for w in neighbours[cur] if w != prev)
        out.append(chain)
    return out


def lower_bound(spec):
    """The longer route is at least this long (m). Every block but the two starts takes a lane to
    reach; the block farthest from both starts must be reached; and a dead end k blocks deep costs
    2k (in and back out) unless a route starts or ends in it (k). The two routes' ends are put in
    the deepest dead ends no robot starts in, the cheapest case; half the total, rounded up, is a
    bound on the longer route."""
    neighbours, dist, starts = _graph(spec)
    n = len(dist)
    farthest = float(np.max(np.minimum(dist[starts[0]], dist[starts[1]])))
    branches = _branches(neighbours)
    inside = set().union(*map(set, branches)) if branches else set()
    started = [b for b in branches if set(b) & set(starts)]
    free = sorted((len(b) for b in branches if b not in started), reverse=True)
    total = (n - len(inside)) - sum(s not in inside for s in starts) - len(started)
    total += sum(len(b) for b in started) + sum(free[:2]) + sum(2 * k for k in free[2:])
    return float(max(math.ceil(total / 2), farthest))


def greedy(spec):
    neighbours, dist, starts = _graph(spec)
    n = len(dist)
    pos = list(starts)
    covered = set(starts)
    target = [None, None]
    routes = [[], []]
    curve = [len(covered)]
    lengths = [0, 0]
    while len(covered) < n:
        for k in range(2):
            if target[k] is not None and target[k] in covered:
                target[k] = None
            if target[k] is None:
                left = [v for v in range(n) if v not in covered]
                free = [v for v in left if v != target[1 - k]] or left
                target[k] = min(free, key=lambda v: (dist[pos[k], v], v))
                routes[k].append(target[k])
        for k in range(2):
            if target[k] is None or len(covered) == n:
                continue
            pos[k] = _step(neighbours, dist, pos[k], target[k])
            lengths[k] += 1
            covered.add(pos[k])
        curve.append(len(covered))
    return _result("greedy", spec, routes, curve, lengths)


def _length(d, start, route):
    if not route:
        return 0.0
    return float(d[start][route[0]] + sum(d[a][b] for a, b in zip(route, route[1:])))


def _inner(d, seg):
    return sum(d[a][b] for a, b in zip(seg, seg[1:]))


def _improve(d, starts, routes, bound):
    """Local search to a local optimum of (longer route, both routes' sum), first improvement:
    move one block or a run of up to three, within a route or to the other, reversed or not; and
    reverse any stretch of a route (2-opt). Each move is priced by its change in length alone."""
    routes = [list(routes[0]), list(routes[1])]
    length = [_length(d, starts[k], routes[k]) for k in range(2)]
    best = (max(length), sum(length))
    while best[0] > bound + 1e-9:
        found = None
        for a in range(2):
            r, sa = routes[a], starts[a]
            for i in range(len(r)):
                before = r[i - 1] if i else sa
                for size in (1, 2, 3):
                    if i + size > len(r):
                        break
                    seg = r[i : i + size]
                    inner = _inner(d, seg)
                    after = r[i + size] if i + size < len(r) else None
                    cut = -d[before][seg[0]] - inner
                    if after is not None:
                        cut += d[before][after] - d[seg[-1]][after]
                    for b in range(2):
                        if b == a:
                            base = r[:i] + r[i + size :]
                            lb = length[a] + cut
                        else:
                            base = routes[b]
                            lb = length[b]
                        sb = starts[b]
                        for j in range(len(base) + 1):
                            if b == a and j == i:
                                continue  # where it came from
                            p = base[j - 1] if j else sb
                            q = base[j] if j < len(base) else None
                            for piece in (seg, seg[::-1]) if size > 1 else (seg,):
                                add = d[p][piece[0]] + inner
                                if q is not None:
                                    add += d[piece[-1]][q] - d[p][q]
                                if b == a:
                                    new = [length[a] + cut + add, length[1 - a]]
                                else:
                                    new = [length[a] + cut, lb + add]
                                s = (max(new), new[0] + new[1])
                                if s < best:
                                    found = (a, b, i, size, j, piece, new, s)
                                    break
                            if found:
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if found:
            a, b, i, size, j, piece, new, s = found
            rest = routes[a][:i] + routes[a][i + size :]
            if b == a:
                routes[a] = rest[:j] + list(piece) + rest[j:]
                length[a] = new[0]
            else:
                routes[a] = rest
                routes[b] = routes[b][:j] + list(piece) + routes[b][j:]
                length[a], length[b] = new[0], new[1]
            best = s
            continue
        for a in range(2):
            r, sa = routes[a], starts[a]
            for i in range(len(r)):
                p = r[i - 1] if i else sa
                for j in range(i + 2, len(r) + 1):
                    q = r[j] if j < len(r) else None
                    delta = d[p][r[j - 1]] - d[p][r[i]]
                    if q is not None:
                        delta += d[r[i]][q] - d[r[j - 1]][q]
                    new = list(length)
                    new[a] += delta
                    s = (max(new), new[0] + new[1])
                    if s < best:
                        found = (a, i, j, new, s)
                        break
                if found:
                    break
            if found:
                break
        if not found:
            break
        a, i, j, new, s = found
        routes[a] = routes[a][:i] + routes[a][i:j][::-1] + routes[a][j:]
        length, best = new, s
    return routes, best


def tsp(spec, restarts=24, kicks=40, seed=2026):
    """The min-max two-route cover by local search from the greedy routes and from random
    splits, each kicked (a few blocks moved at random) and searched again; seeded, so the same
    floor always gives the same routes."""
    neighbours, dist, starts = _graph(spec)
    n = len(dist)
    bound = lower_bound(spec)
    d = dist.tolist()
    rng = np.random.default_rng(seed)
    others = [v for v in range(n) if v not in starts]
    g = greedy(spec)
    seen = [set(), set()]
    first = [[], []]
    for k in range(2):  # the greedy robots' blocks, in the order each first reached them
        here = starts[k]
        for v in g["routes"][k]:
            while here != v:
                here = _step(neighbours, dist, here, v)
                if here not in seen[0] | seen[1] and here not in starts:
                    seen[k].add(here)
                    first[k].append(here)
    starts_list = [first]
    for _ in range(restarts - 1):
        side = [[], []]
        for v in rng.permutation(others):
            d0, d1 = dist[starts[0], v], dist[starts[1], v]
            side[int(d1 < d0 or (d1 == d0 and rng.random() < 0.5))].append(int(v))
        starts_list.append(
            [sorted(s, key=lambda v, k=k: dist[starts[k], v]) for k, s in enumerate(side)]
        )
    best_routes, best = None, (math.inf, math.inf)
    for routes in starts_list:
        missing = [v for v in others if v not in routes[0] and v not in routes[1]]
        routes = [list(routes[0]), list(routes[1]) + missing]
        routes, score = _improve(d, starts, routes, bound)
        for _ in range(kicks):
            if score[0] <= bound:
                break
            trial = [list(routes[0]), list(routes[1])]
            for _ in range(3):
                a = int(rng.integers(2))
                if not trial[a]:
                    a = 1 - a
                v = trial[a].pop(int(rng.integers(len(trial[a]))))
                b = int(rng.integers(2))
                trial[b].insert(int(rng.integers(len(trial[b]) + 1)), v)
            trial, s = _improve(d, starts, trial, bound)
            if s < score:
                routes, score = trial, s
        if score < best:
            best_routes, best = routes, score
        if best[0] <= bound:
            break
    curve, lengths = _walk(neighbours, dist, starts, best_routes)
    return _result("tsp", spec, best_routes, curve, lengths)


def _result(method, spec, routes, curve, lengths):
    n = len(spec["network_nodes"])
    bound = lower_bound(spec)
    makespan = float(len(curve) - 1)
    return dict(
        method=method,
        makespan=makespan,  # m: when the last block is first covered
        seconds=makespan / SPEED,
        lengths=[float(x) for x in lengths],
        routes=[[int(v) for v in r] for r in routes],
        curve=[c / n for c in curve],  # covered share of the floor's blocks after each metre
        lower_bound=bound,
        optimal=bool(makespan <= bound + 1e-9),
    )


def coverage_at(reference, seconds, speed=SPEED):
    """The share of the floor a reference has covered ``seconds`` in."""
    curve = reference["curve"]
    k = int(math.floor(seconds * speed + 1e-9))
    return float(curve[min(k, len(curve) - 1)])


def references(spec):
    """Both references for ``spec``'s floor and starts."""
    return {"greedy": greedy(spec), "tsp": tsp(spec)}
