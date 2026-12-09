"""B0: how much a coefficient chosen per world family could add over one constant for every world.

A coefficient net on the seek drive can beat the best fixed ``(alpha, beta, gamma)`` only where
different places want different coefficients. On Austin they do not: a constant chosen per 375 m
block adds nothing over the best single constant (docs/learning-validation.md section 12). This
asks the same of whole kinds of world: open country, lakes, a town, a city, a shore
(``experiments/families/``), each a ``cvc.world_family/1`` with a split.

``sweep`` drives every constant of a grid on the same pairs of each family's validation worlds and
keeps every pair's outcome:

- the worlds: ``--worlds`` of each split's ``--role`` drawn with ``--seed``, and ``--pairs`` pairs on
  each, drawn with ``--seed`` and the world's id, as ``grl-snam train --val-worlds N --val-pairs
  N*M --val-seed SEED`` draws its held-out worlds and pairs (:func:`grl_snam.worlds.sample_worlds`,
  :func:`grl_snam.worlds.world_pairs`);
- the drive: :func:`grl_snam.tools.sdf_eval.seek_drive` in the 20 m frame, ``--ticks`` ticks, the
  physics of ``grl-snam train`` (a 3 m robot, :data:`grl_snam.learning.objective.SDF_DEFAULTS`),
  the 36 m carrot and arrival within 15 m, as ``grl-snam arms-eval --cases worlds`` drives;
- the constants: each is ``grl-snam arms-eval``'s ``const:alpha,beta,gamma`` arm
  (:func:`grl_snam.learning.arms.constant_coef_mlp`). Its output is the same for every input, so all
  of them drive in one batch, a row per (constant, pair); ``--verify`` drives that many constants
  of each world alone again and checks the batch gave the same outcome on every pair, bit for bit;
- the chaos probes: ``--probe`` constants driven twice more, with alpha 0.1 % up and down. How
  often a pair's outcome flips under a change that small is how much of a per-pair difference
  between near-equal constants is chaos, not a preference.

``report`` reads the sweep and answers B0 (section 12 of docs/learning-validation.md has the
pre-registered analysis): the best single constant and each family's best, both chosen on half of
each family's worlds and scored on the other half (split by world, never by pair), over many
random halvings, with intervals from a nested bootstrap (worlds, then pairs) around each halving;
a per-world oracle as an upper bound; and how much of it is chaos. ``routes`` says which pairs
have a route at all.

    python experiments/learning_proof/family_headroom.py sweep \\
        --split experiments/families/open.split.json --split experiments/families/lakes.split.json \\
        ... --worlds 32 --pairs 128 --jobs 8 --out b0.npz
    python experiments/learning_proof/family_headroom.py report b0.npz --json b0.report.json
    python experiments/learning_proof/family_headroom.py routes b0.npz --json b0.routes.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

#: The pre-declared grid, the one the Austin measurement used (section 12).
ALPHA = (0.5, 1.0, 2.0, 4.0, 8.0)
BETA = (0.375, 0.75, 1.5, 3.0)
GAMMA = (0.0001, 0.25, 1.0, 2.0, 4.0)
#: The chaos probes: Austin's best constant and the coefficient net's starting point (its bias).
PROBES = ((2.0, 0.375, 0.0001), (1.0, 3.0, 4.0))
#: A probe's alpha is driven this much up and down (relative).
PROBE_EPS = 1e-3
#: The seek drive's carrot, metres: ``grl-snam arms-eval``'s and the task objective's.
CARROT_M = 36.0
#: The distance left is kept in decimetres (uint16; a 600 m world leaves at most ~850 m).
GAP_DM = 10.0


# --------------------------------------------------------------------------- sweep


def family_name(split_path: str) -> str:
    """A family's short name: its split file's name before the first dot (``open.split.json``)."""
    return Path(split_path).name.split(".")[0]


def drive_settings(scale: float, ticks: int) -> dict:
    from grl_snam import worlds as W
    from grl_snam.learning.objective import SDF_DEFAULTS as D

    return dict(rr=D["robot_radius_world"] * scale, d_hat=D["d_hat"], dt=D["dt"], vmax=D["vmax"],
                nsub=3, ticks=int(ticks), reach_tol=W.REACH_M * scale, carrot=CARROT_M * scale)  # fmt: skip


class ConstantRows:
    """The coefficient net's stand-in for a batch of constants: row ``k * n + p`` is constant
    ``k`` on pair ``p``, and its heads are ``values[k]`` whatever the row sees."""

    def __init__(self, values, n: int):
        self.v = values.repeat_interleave(n, 0)

    def __call__(self, feats):
        return self.v[:, 0], self.v[:, 1], self.v[:, 2]


def constant_values(grid):
    """Each constant's heads exactly as its ``const:`` arm outputs them (float32 through the
    softplus fold): ``[K, 3]``."""
    import torch

    from grl_snam.learning.arms import constant_coef_mlp

    feat = torch.zeros(1, 5)
    rows = []
    with torch.no_grad():
        for abg in grid:
            al, be, ga = constant_coef_mlp(abg)(feat)
            rows.append(torch.stack([al, be, ga]).reshape(3))
    return torch.stack(rows)


def drive_world(job: dict) -> dict:
    """Every constant (and probe) on one world's pairs: see the module docstring."""
    import torch

    from grl_snam import worlds as W
    from grl_snam.learning.arms import constant_coef_mlp
    from grl_snam.tools import sdf_eval

    torch.set_num_threads(1)
    t0 = time.time()
    scale = 1.0 / job["metres_per_unit"]
    split = W.Split(job["split"])
    role = split.role(job["role"])
    w = W.sample_worlds(role.worlds, job["worlds"], job["seed"])[job["k"]]
    drive = drive_settings(scale, job["ticks"])
    scenes = W.WorldScenes(split, metres_per_unit=job["metres_per_unit"], rr=drive["rr"],
                           cache=job["cache"], keep=1, log=lambda *a: None)  # fmt: skip
    ws = scenes(w)
    s, g = W.world_pairs(ws, job["pairs"], job["seed"], rr=drive["rr"], pair_m=W.PAIR_M)
    grid = [tuple(c) for c in job["grid"]]
    probes = [tuple(c) for c in job["probes"]]
    eps = job["probe_eps"]
    probe_rows = [(a * (1 + sgn * eps), b, c) for a, b, c in probes for sgn in (1, -1)]
    consts = grid + probe_rows
    vals = constant_values(consts)
    n, K = len(s), len(consts)
    with torch.no_grad():
        d = sdf_eval.seek_drive(ConstantRows(vals, n), ws.scene, s.repeat(K, 1), g.repeat(K, 1),
                                **drive)  # fmt: skip
    clean = sdf_eval.clean_reach(d).reshape(K, n).astype(np.uint8)
    reached = np.asarray(d["reached"]).reshape(K, n).astype(np.uint8)
    gap = np.asarray(d["gap_m"], np.float64).reshape(K, n)
    gap_dm = np.clip(np.rint(gap * GAP_DM), 0, 65535).astype(np.uint16)
    # The batch is the const: arms driven one by one: check it on --verify of them.
    checked = []
    rng = np.random.default_rng([job["seed"], job["k"], 7])
    for k in sorted(rng.choice(len(grid), size=min(job["verify"], len(grid)), replace=False)):
        with torch.no_grad():
            e = sdf_eval.seek_drive(constant_coef_mlp(grid[k]), ws.scene, s, g, **drive)
        same = bool((sdf_eval.clean_reach(e).astype(np.uint8) == clean[k]).all()) and bool(
            (np.asarray(e["gap_m"], np.float64) == gap[k]).all()
        )
        if not same:
            raise RuntimeError(f"world {w.short}: the batch and constant {grid[k]} alone differ")
        checked.append(int(k))
    cx, cy = ws.scene.center
    to_m = lambda t: (t.cpu().numpy().astype(np.float64) / scale + [cx, cy]).astype(np.float32)  # noqa: E731
    G = len(grid)
    return {
        "family": family_name(job["split"]), "split": split.id, "world": dict(w.record(),
        digest=ws.digest, blocked=ws.info.get("blocked")), "starts_m": to_m(s), "goals_m": to_m(g),
        "clean": clean[:G], "reached": reached[:G], "gap_dm": gap_dm[:G],
        "probe_clean": clean[G:], "probe_gap_dm": gap_dm[G:], "verified": checked,
        "seconds": round(time.time() - t0, 1),
    }  # fmt: skip


def floats(text: str) -> tuple:
    return tuple(float(x) for x in text.split(","))


def triple(text: str) -> tuple:
    a, b, c = floats(text)
    return a, b, c


def sweep(args) -> int:
    from grl_snam import worlds as W

    W.require()
    grid = list(itertools.product(args.alpha, args.beta, args.gamma))
    jobs = []
    for sp in args.split:
        split = W.Split(sp)
        n = len(W.sample_worlds(split.role(args.role).worlds, args.worlds, args.seed))
        for k in range(n):
            jobs.append(dict(split=sp, role=args.role, worlds=args.worlds, k=k, seed=args.seed,
                             pairs=args.pairs, metres_per_unit=args.metres_per_unit,
                             ticks=args.ticks, cache=args.cache, grid=grid, probes=args.probe,
                             probe_eps=PROBE_EPS, verify=args.verify))  # fmt: skip
    print(f"{len(jobs)} worlds x {args.pairs} pairs x {len(grid)} constants "
          f"(+{2 * len(args.probe)} probes), {args.jobs} jobs", flush=True)  # fmt: skip
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(drive_world, jobs):
            rows.append(r)
            best = r["clean"].mean(1).max()
            print(f"  {r['family']:6s} world {r['world']['id'][:12]} (#{r['world'].get('index')}, "
                  f"{r['world']['blocked']:.0%} blocked): best constant {best:.1%}, "
                  f"{r['seconds']:.0f} s", flush=True)  # fmt: skip
    cat = lambda key: np.concatenate([r[key] for r in rows], axis=1)  # noqa: E731  [K, pairs]
    pair_world = np.concatenate(
        [np.full(len(r["starts_m"]), i, np.int32) for i, r in enumerate(rows)]
    )
    meta = {
        "format": "grl-snam.family_headroom/1",
        "role": args.role, "seed": args.seed, "worlds_per_family": args.worlds,
        "pairs_per_world": args.pairs, "metres_per_unit": args.metres_per_unit,
        "drive": dict(drive_settings(1.0 / args.metres_per_unit, args.ticks),
                      carrot_m=CARROT_M, reach_m=W.REACH_M, pair_m=list(W.PAIR_M),
                      robot_radius_m=3.0, cell_m=W.CELL_M, edge_m=W.EDGE_M),
        "splits": {family_name(sp): {"path": sp, "id": W.Split(sp).id,
                                     "family": W.Split(sp).family_id} for sp in args.split},
        "worlds": [dict(r["world"], family_name=r["family"], verified=r["verified"]) for r in rows],
        "probes": [list(p) for p in args.probe], "probe_eps": PROBE_EPS,
        "gap_units": "decimetres", "seconds": round(time.time() - t0, 1),
    }  # fmt: skip
    np.savez_compressed(
        args.out, abg=np.asarray(grid, np.float64), clean=cat("clean"), reached=cat("reached"),
        gap_dm=cat("gap_dm"), probe_clean=cat("probe_clean"), probe_gap_dm=cat("probe_gap_dm"),
        pair_world=pair_world, starts_m=np.concatenate([r["starts_m"] for r in rows]),
        goals_m=np.concatenate([r["goals_m"] for r in rows]), meta=json.dumps(meta),
    )  # fmt: skip
    print(f"wrote {args.out}: {len(rows)} worlds, {len(pair_world)} pairs, "
          f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
    return 0


# --------------------------------------------------------------------------- report


class Sweep:
    """A sweep's arrays (see :func:`sweep`), by family and by world."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.abg = z["abg"]
        self.C = z["clean"].astype(np.float64)  # [K, P]
        self.G = z["gap_dm"].astype(np.float64) / GAP_DM  # [K, P], m
        self.PC = z["probe_clean"].astype(np.float64)
        self.pw = z["pair_world"]
        self.worlds = self.meta["worlds"]
        self.families = list(dict.fromkeys(w["family_name"] for w in self.worlds))
        fam_of = np.array([self.families.index(w["family_name"]) for w in self.worlds])
        self.fam_world = [np.flatnonzero(fam_of == f) for f in range(len(self.families))]
        self.world_pairs = [np.flatnonzero(self.pw == i) for i in range(len(self.worlds))]
        self.K, self.P = self.C.shape
        #: Per world: its pairs' outcomes ``[K, m]`` and their sums ``[K, W]``.
        self.Cw = [np.ascontiguousarray(self.C[:, i]) for i in self.world_pairs]
        self.Gw = [np.ascontiguousarray(self.G[:, i]) for i in self.world_pairs]
        self.S = np.stack([c.sum(1) for c in self.Cw], 1)
        self.Gs = np.stack([g.sum(1) for g in self.Gw], 1)
        self.n = np.array([len(i) for i in self.world_pairs])

    def label(self, k: int) -> str:
        a, b, g = self.abg[k]
        return f"({a:g}, {b:g}, {g:g})"

    def index(self, abg) -> int | None:
        hit = np.flatnonzero((self.abg == np.asarray(abg, np.float64)).all(1))
        return int(hit[0]) if len(hit) else None


def best(sums_c, sums_g) -> int:
    """The constant with the most clean arrivals, then the least distance left, then the first."""
    top = np.flatnonzero(sums_c >= sums_c.max() - 1e-9)
    return int(top[np.argmin(sums_g[top])])


def sums(sw: Sweep, worlds, rng, resample: bool):
    """Each constant's clean arrivals and distance left summed over ``worlds`` (every pair once),
    and the pairs counted; with ``resample``, a nested bootstrap draw: the worlds drawn with
    replacement, then each drawn world's pairs drawn with replacement."""
    if not resample:
        return sw.S[:, worlds].sum(1), sw.Gs[:, worlds].sum(1), int(sw.n[worlds].sum())
    sc, sg, n = np.zeros(sw.K), np.zeros(sw.K), 0
    for i in rng.choice(worlds, size=len(worlds), replace=True):
        m = int(sw.n[i])
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(np.float64)
        sc += sw.Cw[i] @ w
        sg += sw.Gw[i] @ w
        n += m
    return sc, sg, n


def halving(sw: Sweep, rng, resample: bool) -> dict:
    """One random halving of every family's worlds: the single constant (on every family's first
    half) and each family's constant (on its own first half) chosen, and both scored on each
    family's second half; with ``resample``, a nested bootstrap draw inside each half."""
    A, B = [], []
    for ws in sw.fam_world:
        perm = rng.permutation(ws)
        h = len(perm) // 2
        A.append(sums(sw, perm[:h], rng, resample))
        B.append(sums(sw, perm[h:], rng, resample))
    g = best(np.sum([a[0] for a in A], 0), np.sum([a[1] for a in A], 0))
    out = {"global": g, "family": [], "headroom": [], "at_global": [], "at_family": []}
    for f in range(len(sw.families)):
        c = best(A[f][0], A[f][1])
        sc, _, n = B[f]
        out["family"].append(c)
        out["at_global"].append(sc[g] / n)
        out["at_family"].append(sc[c] / n)
        out["headroom"].append((sc[c] - sc[g]) / n)
    return out


def ranks(x) -> np.ndarray:
    """Ranks of ``x``, ties given their mean rank (for Spearman's rho)."""
    x = np.asarray(x)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]


def interval(x, alpha=0.05):
    x = np.sort(np.asarray(x, np.float64))
    return float(x[int(alpha / 2 * len(x))]), float(
        x[min(len(x) - 1, int((1 - alpha / 2) * len(x)))]
    )


def per_world_oracle(sw: Sweep, g_all: int, rng, reps: int) -> list[dict]:
    """Per world: the best constant on its own pairs (in sample: an upper bound), and the same
    choice made on half its pairs and scored on the other half (``reps`` random halvings), each
    against the best single constant on the same pairs."""
    rows = []
    for i, idx in enumerate(sw.world_pairs):
        Ci, Gi = sw.C[:, idx], sw.G[:, idx]
        k = best(Ci.sum(1), Gi.sum(1))
        cv = []
        for _ in range(reps):
            p = rng.permutation(len(idx))
            a, b = p[: len(p) // 2], p[len(p) // 2 :]
            kk = best(Ci[:, a].sum(1), Gi[:, a].sum(1))
            cv.append(Ci[kk, b].mean() - Ci[g_all, b].mean())
        rows.append({"oracle": float(Ci[k].mean() - Ci[g_all].mean()), "cv": float(np.mean(cv)),
                     "any": float(Ci.max(0).mean()), "at_global": float(Ci[g_all].mean())})  # fmt: skip
    return rows


def report(args) -> int:
    sw = Sweep(args.npz)
    rng = np.random.default_rng(args.seed)
    # The point estimate: the mean over random halvings of the worlds, every pair once.
    halves = [halving(sw, rng, resample=False) for _ in range(args.halvings)]
    # The interval: a random halving, then a nested bootstrap draw (worlds, then pairs) in each half.
    boots = [halving(sw, rng, resample=True) for _ in range(args.boot)]
    g_all = best(sw.S.sum(1), sw.Gs.sum(1))
    kb = sw.index(PROBES[1])  # the coefficient net's starting point, its bias
    fams = []
    for f, name in enumerate(sw.families):
        pairs = np.concatenate([sw.world_pairs[i] for i in sw.fam_world[f]])
        Cf = sw.C[:, pairs]
        kf = best(Cf.sum(1), sw.G[:, pairs].sum(1))
        h = np.array([r["headroom"][f] for r in halves])
        hb = [r["headroom"][f] for r in boots]
        lo, hi = interval(hb)
        picks = [r["family"][f] for r in halves]
        fams.append({
            "family": name, "worlds": len(sw.fam_world[f]), "pairs": len(pairs),
            "blocked": float(np.mean([sw.worlds[i]["blocked"] for i in sw.fam_world[f]])),
            "global_best": sw.label(g_all), "at_global_best": float(Cf[g_all].mean()),
            "family_best": sw.label(kf), "at_family_best": float(Cf[kf].mean()),
            "held_out_global": float(np.mean([r["at_global"][f] for r in halves])),
            "held_out_family": float(np.mean([r["at_family"][f] for r in halves])),
            "headroom": float(h.mean()), "ci": [lo, hi],
            "passes": bool(h.mean() > 0.01 and lo > 0.0),
            "family_pick_share": float(np.mean(np.array(picks) == kf)),
            "any_constant": float(Cf.max(0).mean()),
            "at_bias": None if kb is None else float(Cf[kb].mean()),
            "top": [{"constant": sw.label(k), "clean_reach": float(Cf[k].mean())}
                    for k in np.argsort(-Cf.mean(1), kind="stable")[: args.top]],
        })  # fmt: skip
    # Descriptive (not pre-registered): how alike the families rank the constants.
    R = [
        ranks(sw.C[:, np.concatenate([sw.world_pairs[i] for i in ws])].mean(1))
        for ws in sw.fam_world
    ]
    rho = np.corrcoef(R)
    pooled = np.array([np.mean(r["headroom"]) for r in halves])
    pooled_b = [np.mean(r["headroom"]) for r in boots]
    # The per-world oracle and how much of it is chaos.
    pwo = per_world_oracle(sw, g_all, rng, args.world_reps)
    for f, row in enumerate(fams):
        ws = sw.fam_world[f]
        row["per_world_oracle"] = float(np.mean([pwo[i]["oracle"] for i in ws]))
        row["per_world_cv"] = float(np.mean([pwo[i]["cv"] for i in ws]))
        row["per_world_cv_ci"] = list(interval([np.mean(rng.choice([pwo[i]["cv"] for i in ws], len(ws)))
                                                for _ in range(args.boot)]))  # fmt: skip
    means = sw.C.mean(1)
    order = np.argsort(-means, kind="stable")
    top = [int(k) for k in order[: args.top]]
    b1, b2 = top[0], top[1]
    chaos = {
        "top": [{"constant": sw.label(k), "clean_reach": float(means[k])} for k in top],
        "best_vs_second_differ": float(np.mean(sw.C[b1] != sw.C[b2])),
        "best_vs_second_gap": float(means[b1] - means[b2]),
        "best_or_second": float(np.maximum(sw.C[b1], sw.C[b2]).mean()),
        "any_of_top": float(sw.C[top].max(0).mean()),
        "any_constant": float(sw.C.max(0).mean()),
        "probes": [],
    }
    pc = sw.PC
    for j, p in enumerate(sw.meta["probes"]):
        up, down = pc[2 * j], pc[2 * j + 1]
        k = sw.index(p)
        flips = {"constant": "({:g}, {:g}, {:g})".format(*p), "eps": sw.meta["probe_eps"],
                 "up_vs_down": float(np.mean(up != down))}  # fmt: skip
        if k is not None:
            flips["base_vs_up"] = float(np.mean(sw.C[k] != up))
            flips["base_vs_down"] = float(np.mean(sw.C[k] != down))
            flips["clean_reach"] = float(means[k])
            # A per-pair choice among three copies of one constant: what chaos alone gives.
            flips["any_of_copies"] = float(np.maximum.reduce([sw.C[k], up, down]).mean())
        chaos["probes"].append(flips)
    out = {
        "sweep": {k: sw.meta[k] for k in ("role", "seed", "worlds_per_family", "pairs_per_world", "drive", "splits")},
        "constants": sw.K, "halvings": args.halvings, "boot": args.boot,
        "global_best": sw.label(g_all), "global_best_clean_reach": float(means[g_all]),
        "families": fams,
        "pooled_headroom": float(pooled.mean()), "pooled_ci": list(interval(pooled_b)),
        "passes_family": any(r["passes"] for r in fams),
        "passes_pooled": bool(pooled.mean() > 0.01 and interval(pooled_b)[0] > 0.0),
        "chaos": chaos,
        "rank_agreement": {"families": sw.families, "spearman": np.round(rho, 4).tolist()},
    }  # fmt: skip
    out["passes"] = out["passes_family"] or out["passes_pooled"]
    print(markdown(out))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


def routes(args) -> int:
    """Which of a sweep's pairs have a route at all: start and goal in one 4-connected region of
    the world's grid where the SDF clears the robot's radius. Remakes (or reads from the cache)
    each world, checked against the digest the sweep recorded."""
    from scipy import ndimage

    from grl_snam import worlds as W

    sw = Sweep(args.npz)
    z = np.load(args.npz, allow_pickle=False)
    starts, goals = z["starts_m"], z["goals_m"]
    mpu = float(sw.meta["metres_per_unit"])
    rr_m = float(sw.meta["drive"]["robot_radius_m"])
    scenes, roles = {}, {}
    for name, s in sw.meta["splits"].items():
        split = W.Split(s["path"])
        roles[name] = {w.id: w for w in split.role(sw.meta["role"]).worlds}
        scenes[name] = W.WorldScenes(split, metres_per_unit=mpu, rr=rr_m / mpu, cache=args.cache,
                                     keep=1, log=lambda *a: None)  # fmt: skip
    routed = np.zeros(sw.P, bool)
    for i, rec in enumerate(sw.worlds):
        ws = scenes[rec["family_name"]](roles[rec["family_name"]][rec["id"]])
        if ws.digest != rec["digest"]:
            raise ValueError(f"world {rec['id'][:12]}: digest {ws.digest[:12]}, the sweep's "
                             f"{rec['digest'][:12]}")  # fmt: skip
        phi = np.asarray(ws.scene.phi) * mpu
        lab, _ = ndimage.label(phi > rr_m)
        x0, y0, x1, y1 = ws.scene.bounds
        rows, cols = phi.shape

        def at(p):
            c = np.clip(np.rint((p[:, 0] - x0) / (x1 - x0) * (cols - 1)).astype(int), 0, cols - 1)
            r = np.clip(np.rint((p[:, 1] - y0) / (y1 - y0) * (rows - 1)).astype(int), 0, rows - 1)
            return lab[r, c]

        idx = sw.world_pairs[i]
        a, b = at(starts[idx]), at(goals[idx])
        routed[idx] = (a > 0) & (a == b)
    g = best(sw.S.sum(1), sw.Gs.sum(1))
    out = {"robot_radius_m": rr_m, "families": []}
    for f, name in enumerate(sw.families):
        idx = np.concatenate([sw.world_pairs[i] for i in sw.fam_world[f]])
        none = sw.C[:, idx].max(0) == 0
        row = {"family": name, "no_route": float(1 - routed[idx].mean()),
               "no_route_of_unreached": float((~routed[idx] & none).sum() / max(1, none.sum())),
               "best_single": sw.label(g), "best_on_routed": float(sw.C[g, idx][routed[idx]].mean())}  # fmt: skip
        out["families"].append(row)
        print(f"{name}: {pct(row['no_route'])} of pairs have no route at {rr_m:g} m clearance; "
              f"of the pairs no constant reaches, {pct(row['no_route_of_unreached'])} have none; "
              f"{row['best_single']} reaches {pct(row['best_on_routed'])} of the routed ones")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


def pt(x: float) -> str:
    return f"{100 * x:+.1f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(r: dict) -> str:
    s = r["sweep"]
    lines = [
        f"{len(r['families'])} families x {s['worlds_per_family']} {s['role']} worlds x "
        f"{s['pairs_per_world']} pairs, {r['constants']} constants; {r['halvings']} halvings by "
        f"world, {r['boot']} nested-bootstrap draws",
        f"best single constant on every pair: {r['global_best']} {pct(r['global_best_clean_reach'])} "
        "clean reach",
        "",
        "| family | blocked | best single | family's best | held out: single | held out: family's "
        "| headroom, points [95% CI] | per-world oracle | per-world, held out |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in r["families"]:
        lines.append(
            f"| {f['family']} | {pct(f['blocked'])} | {f['global_best']} {pct(f['at_global_best'])} "
            f"| {f['family_best']} {pct(f['at_family_best'])} | {pct(f['held_out_global'])} "
            f"| {pct(f['held_out_family'])} | **{pt(f['headroom'])}** [{pt(f['ci'][0])}, "
            f"{pt(f['ci'][1])}] | {pt(f['per_world_oracle'])} | {pt(f['per_world_cv'])} "
            f"[{pt(f['per_world_cv_ci'][0])}, {pt(f['per_world_cv_ci'][1])}] |"
        )
    lines += [
        f"| all (mean of the families) | | | | | | {pt(r['pooled_headroom'])} "
        f"[{pt(r['pooled_ci'][0])}, {pt(r['pooled_ci'][1])}] | | |",
        "",
        "pass bar (headroom > 1 point and its CI above 0): in a family: "
        + (", ".join(f["family"] for f in r["families"] if f["passes"]) or "none")
        + f"; over the families' mean: {'yes' if r['passes_pooled'] else 'no'}"
        + f" -> {'PASS' if r['passes'] else 'no headroom'}",
    ]
    lines += ["", "each family's top constants:"]
    for f in r["families"]:
        lines.append(f"  {f['family']}: " + "; ".join(f"{t['constant']} {pct(t['clean_reach'])}" for t in f["top"])
                     + (f"; the bias (1, 3, 4) {pct(f['at_bias'])}" if f.get("at_bias") is not None else ""))  # fmt: skip
    rho = np.asarray(r["rank_agreement"]["spearman"])
    off = rho[~np.eye(len(rho), dtype=bool)]
    lines.append(
        f"the families' rankings of the constants agree: Spearman {off.min():.2f} to {off.max():.2f}"
    )
    c = r["chaos"]
    lines += ["", "chaos: top constants " + "; ".join(f"{t['constant']} {pct(t['clean_reach'])}"
                                                   for t in c["top"]),  # fmt: skip
              f"best and second differ on {pct(c['best_vs_second_differ'])} of pairs "
              f"({pt(c['best_vs_second_gap'])} points apart; either of them {pct(c['best_or_second'])}); "
              f"any of the top: {pct(c['any_of_top'])}; "
              f"any constant: {pct(c['any_constant'])}"]  # fmt: skip
    for p in c["probes"]:
        lines.append(f"probe {p['constant']}: alpha +/-{100 * p['eps']:g}% flips "
                     f"{pct(p['up_vs_down'])} of pairs (up vs down)"
                     + (f", {pct(p['base_vs_up'])} vs the constant itself; any of the three copies "
                        f"{pct(p['any_of_copies'])} against {pct(p['clean_reach'])}" if "base_vs_up" in p else ""))  # fmt: skip
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sweep", help="drive the grid on every family's worlds")
    a.add_argument("--split", action="append", required=True, help="a family's split (repeatable)")
    a.add_argument("--role", default="validation")
    a.add_argument("--worlds", type=int, default=8, help="worlds a family, drawn with --seed")
    a.add_argument("--pairs", type=int, default=128, help="pairs a world")
    a.add_argument(
        "--seed", type=int, default=0, help="the worlds' and pairs' draw (train's --val-seed)"
    )
    a.add_argument("--metres-per-unit", type=float, default=20.0)
    a.add_argument("--ticks", type=int, default=1000)
    a.add_argument("--alpha", type=floats, default=ALPHA)
    a.add_argument("--beta", type=floats, default=BETA)
    a.add_argument("--gamma", type=floats, default=GAMMA)
    a.add_argument(
        "--probe",
        type=triple,
        action="append",
        default=None,
        help="a chaos probe alpha,beta,gamma (repeatable; default Austin's best and the bias)",
    )
    a.add_argument(
        "--verify", type=int, default=1, help="constants a world driven alone to check the batch"
    )
    a.add_argument("--cache", default=os.path.join(os.environ.get("XDG_CACHE_HOME") or
                   os.path.join(os.path.expanduser("~"), ".cache"), "grl-snam", "worlds"))  # fmt: skip
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--out", required=True)
    b = sub.add_parser("report", help="the headroom per family from a sweep")
    b.add_argument("npz")
    b.add_argument("--halvings", type=int, default=2000)
    b.add_argument("--boot", type=int, default=2000)
    b.add_argument("--world-reps", type=int, default=200)
    b.add_argument("--top", type=int, default=5)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--json")
    c = sub.add_parser("routes", help="which of a sweep's pairs have a route at all")
    c.add_argument("npz")
    c.add_argument("--cache", default=a.get_default("cache"))
    c.add_argument("--json")
    args = ap.parse_args(argv)
    if args.cmd == "sweep":
        args.probe = args.probe or list(PROBES)
        return sweep(args)
    return report(args) if args.cmd == "report" else routes(args)


if __name__ == "__main__":
    sys.exit(main())
