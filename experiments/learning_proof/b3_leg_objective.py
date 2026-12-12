"""B3: the coefficient net trained on the leg objective, scored against the best constant on the
five families' test worlds (docs/learning-validation.md §14).

Subcommands:

- ``gate``: does the leg objective rank constants as clean reach does? From B0's sweep
  (``docs/learning-validation/b0/b0_sweep.npz``: 100 constants on 20,480 validation pairs, the seek
  drive), each constant's leg term and loss (:mod:`grl_snam.tools.train_leg`), and Spearman's rho
  against its clean reach. Beside it, the task objective's (§9) held-out terms for the same
  constants, from rest on the pairs (``--task``: 28 ticks a pair, one batch a world).
- ``merge``: score chunks of the same worlds and pairs, each with some of the arms (the state
  runs finish hours before the base runs), into one chunk with all of them. Every key that is not
  an arm's must agree (for world chunks: the worlds, the pairs and the drive; for Austin's: the
  test seed and the pairs), and no arm may be in two inputs.
- ``behaviour``: what a state net does with what it reads (descriptive). Each ``--run``'s pick
  drives fixed pairs on training-pool worlds (never test worlds), and every tick of every live
  pair is binned by the drive's state (the progress rate, the clearance, the time on the leg):
  the mean (alpha, beta, gamma) per bin, beside the constant's outcomes on the same pairs.
- ``where``: of the test pairs the best constant misses, by §13.10's categories (no route at the
  robot's 3 m clearance; a route and ``sim_world`` reaches it; a route and neither), the share each
  net's picks reach, beside its step-0 nets' (the constant give or take a fresh initialisation:
  what chaos alone reaches) (descriptive).
- ``pairs``: every arm's clean reach and reach per pair, both scorers and Austin, in one npz (as
  §13.12's ``pairs.npz``).
- ``pilot``: the evolution-strategies signal on training worlds only. A net at the best constant,
  ``--pairs`` fixed directions, each driven at ``+sigma`` and ``-sigma`` on two independent sets of
  training-world pairs. For each ``sigma``, how well the two sets agree on which way each
  direction moves the loss (Pearson and rank correlation of the antithetic differences, and the
  cosine of the two gradient estimates), and what the members cost against the centre.

The training is ``grl-snam train --objective leg``; scoring, the report and the routes are
``b2_family_training.py``'s, with ``--nets`` naming B3's nets.

    python experiments/learning_proof/b3_leg_objective.py gate docs/learning-validation/b0/b0_sweep.npz \\
        --json gate.json
    python experiments/learning_proof/b3_leg_objective.py pilot --split F/open.split.json ... \\
        --cache $CACHE --sigma 0.01 --sigma 0.03 --sigma 0.1 --json pilot.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: The best constant (B0, §12.5) and the reg term's centre for B2 and B3.
BEST = (1.0, 0.375, 0.0001)
#: The leg objective's reach, metres (``worlds.REACH_M``).
REACH_M = 15.0


# --------------------------------------------------------------------------- gate


def _ranks(x) -> np.ndarray:
    """Ranks from 0, ties given their mean rank."""
    x = np.asarray(x, np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / counts)[inv]


def spearman(a, b) -> float:
    """Spearman's rho: Pearson's r of the ranks (scipy's ``spearmanr``, without scipy)."""
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def gate_cmd(args) -> int:
    from grl_snam.tools.train_leg import REG_WEIGHT, leg_cost

    z = np.load(args.sweep, allow_pickle=False)
    abg = np.asarray(z["abg"], np.float64)
    clean = np.asarray(z["clean"], bool)
    gap_m = np.asarray(z["gap_dm"], np.float64) / 10.0
    r0_m = np.linalg.norm(np.asarray(z["goals_m"]) - np.asarray(z["starts_m"]), axis=1)
    reach = clean.mean(1)
    leg = np.stack([leg_cost(clean[i], gap_m[i], r0_m, REACH_M) for i in range(len(abg))])
    leg_mean = leg.mean(1)
    reg = ((abg - np.asarray(BEST)) ** 2).sum(1)
    loss = leg_mean + REG_WEIGHT * reg
    progress = 1.0 - np.minimum(np.maximum(gap_m - REACH_M, 0) / np.maximum(r0_m - REACH_M, 1e-6),
                                1.0).mean(1)  # fmt: skip
    out = {
        "sweep": os.path.abspath(args.sweep),
        "constants": len(abg),
        "pairs": int(clean.shape[1]),
        "rule": "Spearman's rho of -leg against clean reach over the constants; the gate passes "
        "above 0.8",
        "rho_leg": spearman(-leg_mean, reach),
        "rho_loss": spearman(-loss, reach),
        "rho_progress": spearman(progress, reach),
        "per_constant": [
            {"abg": [float(x) for x in abg[i]], "clean_reach": float(reach[i]),
             "leg": float(leg_mean[i]), "loss": float(loss[i]), "progress": float(progress[i])}
            for i in range(len(abg))
        ],  # fmt: skip
    }
    if args.task:
        out["task"] = task_terms(z, abg, args)
        t = out["task"]
        for k in ("goal", "loss"):
            out[f"rho_task_{k}"] = spearman(-np.asarray(t[k]), reach)
    out["passes"] = bool(out["rho_leg"] > 0.8)
    order = np.argsort(-reach)
    print(f"{len(abg)} constants on {clean.shape[1]} pairs")
    print(f"Spearman vs clean reach: -leg {out['rho_leg']:+.3f}  -loss {out['rho_loss']:+.3f}  "
          f"progress {out['rho_progress']:+.3f}" + (
              f"  -task goal {out['rho_task_goal']:+.3f}  -task loss {out['rho_task_loss']:+.3f}"
              if args.task else ""))  # fmt: skip
    print("gate (rho of -leg > 0.8):", "PASS" if out["passes"] else "FAIL")
    for i in order[:8]:
        print(f"  {tuple(float(x) for x in abg[i])}: clean {reach[i]:.3f} leg {leg_mean[i]:.4f}"
              + (f" task goal {out['task']['goal'][i]:.4f}" if args.task else ""))  # fmt: skip
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


class ConstTable:
    """Constant coefficients over contiguous blocks of rows: rows ``[k n, (k + 1) n)`` get
    ``abg[k]``, whatever they read."""

    use_state = False

    def __init__(self, abg, n: int):
        import torch

        self.c = torch.as_tensor(np.repeat(np.asarray(abg, np.float32), n, axis=0))

    def __call__(self, feat):
        return self.c[:, 0], self.c[:, 1], self.c[:, 2]


def task_terms(z, abg, args) -> dict:
    """The task objective's (§9) held-out terms, from rest on every pair (28 ticks), for every
    constant: per constant the mean over the pairs of ``goal``, ``col``, ``reg`` and ``loss``,
    with the reg centre at the best constant. One batch a world, a block of rows a constant."""
    import torch

    from grl_snam import worlds as W
    from grl_snam.learning.objective import SDF_DEFAULTS as D
    from grl_snam.tools import sdf_eval

    torch.set_num_threads(args.threads)
    meta = json.loads(str(z["meta"]))
    worlds = meta["worlds"]
    pw = np.asarray(z["pair_world"])
    starts_m, goals_m = np.asarray(z["starts_m"]), np.asarray(z["goals_m"])
    scale = 1.0 / 20.0
    rr = D["robot_radius_world"] * scale
    split = W.read_splits(args.split) if args.split else None
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=rr, cache=args.cache, keep=2,
                           log=lambda *a: None)  # fmt: skip
    kw = dict(rr=rr, d_hat=D["d_hat"], dt=D["dt"], vmax=D["vmax"], horizon=D["horizon"])
    obj = dict(kind="task", carrot_m=36.0, col_margin_m=0.4, col_temp_m=0.4, reach_tol_m=REACH_M,
               reg_centre=list(BEST), window=7, col_grad=True)  # fmt: skip
    K = len(abg)
    sums = {k: np.zeros(K) for k in ("goal", "col", "reg", "loss")}
    n_all = 0
    t0 = time.time()
    for wi, rec in enumerate(worlds):
        sel = np.nonzero(pw == wi)[0]
        if not len(sel):
            continue
        ws = scenes(W.World(rec["id"], rec["family"], rec["index"]))
        cx, cy = ws.scene.center
        s = torch.from_numpy(((starts_m[sel] - [cx, cy]) * scale).astype(np.float32))
        g = torch.from_numpy(((goals_m[sel] - [cx, cy]) * scale).astype(np.float32))
        n = len(sel)
        with torch.no_grad():
            t, _ = sdf_eval.loss_terms(ConstTable(abg, n), ws.scene.field, s.repeat(K, 1),
                                       g.repeat(K, 1), per_pair=True, **kw, **obj)  # fmt: skip
        for k in sums:
            sums[k] += t[k].reshape(K, n).sum(1).numpy()
        n_all += n
        if wi % 20 == 0:
            print(f"task terms: world {wi + 1}/{len(worlds)} ({time.time() - t0:.0f}s)", flush=True)
    return {k: (v / n_all).tolist() for k, v in sums.items()}


# --------------------------------------------------------------------------- pilot


def pilot_cmd(args) -> int:
    import torch
    from b2_family_training import role_worlds

    import grl_snam.sdf_nav as sdf_nav
    from grl_snam import worlds as W
    from grl_snam.learning.objective import SDF_DEFAULTS as D
    from grl_snam.tools import train_leg

    torch.set_num_threads(args.threads)
    scale = 1.0 / 20.0
    rr = D["robot_radius_world"] * scale
    split, rw, _ = role_worlds(args.split, "train", first=args.train_worlds)
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=rr, cache=args.cache,
                           keep=2 * args.worlds, log=lambda *a: None)  # fmt: skip
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(rw.worlds), size=2 * args.worlds, replace=False)
    sets = []
    for half in (pick[: args.worlds], pick[args.worlds :]):
        ws = [scenes(rw.worlds[int(i)]) for i in half]
        pr = [W.world_pairs(w, args.legs, 4_000_000 + args.seed, rr=rr) for w in ws]
        sets.append((ws, torch.stack([p[0] for p in pr]), torch.stack([p[1] for p in pr])))
    drive = train_leg.drive_for_leg(dict(rr=rr, d_hat=D["d_hat"], dt=D["dt"], vmax=D["vmax"]),
                                    ticks=args.ticks, nsub=3, reach_m=REACH_M, scale=scale)  # fmt: skip
    out = {"args": {k: v for k, v in vars(args).items() if k != "func"}, "nets": {}}
    for net in args.net:
        torch.manual_seed(args.seed)
        model = sdf_nav.CoefMLP(in_dim=9 if net == "state" else 5, use_state=net == "state",
                                bias=BEST)  # fmt: skip
        theta = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        eps = torch.randn(args.pairs, theta.numel(), generator=torch.Generator().manual_seed(1))
        res = {}
        for sigma in args.sigma:
            thetas = torch.cat([theta[None], theta + sigma * eps, theta - sigma * eps])
            per_set = []
            for ws, s, g in sets:
                t0 = time.time()
                d = train_leg.population_drive(model, thetas, [w.scene for w in ws], s, g, drive,
                                               reg_centre=BEST, device=args.device)  # fmt: skip
                r0_m = ((g - s).norm(dim=-1).reshape(-1) / scale).numpy()
                clean = d["reached"] & (d["pen_ticks"] == 0)
                leg = train_leg.leg_cost(clean, d["gap_m"], r0_m[None], REACH_M).mean(1)
                loss = leg + train_leg.REG_WEIGHT * d["reg"].mean(1)
                per_set.append({"leg": leg, "loss": loss, "clean": clean.mean(1),
                                "beta": d["beta"].mean(1), "gamma": d["gamma"].mean(1),
                                "secs": time.time() - t0})  # fmt: skip
            N = args.pairs
            r = {}
            for term in ("leg", "loss"):
                da = per_set[0][term][1 : N + 1] - per_set[0][term][N + 1 :]
                db = per_set[1][term][1 : N + 1] - per_set[1][term][N + 1 :]
                ga = train_leg.es_gradient(per_set[0][term][1 : N + 1],
                                           per_set[0][term][N + 1 :], eps, sigma)  # fmt: skip
                gb = train_leg.es_gradient(per_set[1][term][1 : N + 1],
                                           per_set[1][term][N + 1 :], eps, sigma)  # fmt: skip
                r[term] = {
                    "pearson": float(np.corrcoef(da, db)[0, 1]),
                    "spearman": spearman(da, db),
                    "cos_grad": float(ga @ gb / (ga.norm() * gb.norm())),
                    "diff_sd": [float(da.std()), float(db.std())],
                }
            r["centre"] = [{k: float(p[k][0]) for k in ("leg", "loss", "clean")} for p in per_set]
            r["members"] = [{k: float(p[k][1:].mean()) for k in ("leg", "loss", "clean")}
                            | {"loss_sd": float(p["loss"][1:].std()),
                               "beta_sd": float(p["beta"][1:].std()),
                               "gamma_sd": float(p["gamma"][1:].std())}
                            for p in per_set]  # fmt: skip
            r["secs"] = [p["secs"] for p in per_set]
            res[str(sigma)] = r
            print(f"{net} sigma {sigma}: leg r {r['leg']['pearson']:+.3f} rho "
                  f"{r['leg']['spearman']:+.3f} cos {r['leg']['cos_grad']:+.3f} | loss r "
                  f"{r['loss']['pearson']:+.3f} cos {r['loss']['cos_grad']:+.3f} | centre clean "
                  f"{r['centre'][0]['clean']:.3f}/{r['centre'][1]['clean']:.3f} members "
                  f"{r['members'][0]['clean']:.3f}/{r['members'][1]['clean']:.3f} beta sd "
                  f"{r['members'][0]['beta_sd']:.4f} gamma sd {r['members'][0]['gamma_sd']:.2e} "
                  f"({r['secs'][0]:.0f}+{r['secs'][1]:.0f}s)", flush=True)  # fmt: skip
        out["nets"][net] = res
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


# --------------------------------------------------------------------------- behaviour

#: ``behaviour``'s bins: the progress rate (``sdf_nav.STATE_FEATS``' ``rate``), the clearance
#: (metres beyond the robot's radius) and the time on the leg (ticks).
RATE_BINS = (-1.01, 0.1, 0.5, 1.01)
CLEAR_BINS = (-1e9, 3.0, 10.0, 1e9)
TICK_BINS = (0, 250, 500, 1001)


class _Recorder:
    """A net that records, for each call, its inputs and outputs (a state net: each live row's
    ``elapsed`` has moved since the call before, so arrived rows are left out)."""

    def __init__(self, model):
        self.model, self.use_state, self.in_dim = model, True, model.in_dim
        self.rows, self._last = [], None

    def __call__(self, feat):
        al, be, ga = self.model(feat)
        el = feat[:, 8]
        live = el > self._last if self._last is not None else el >= 0
        self._last = el.clone()
        self.rows.append(np.column_stack([feat[live].numpy(), al[live].numpy(), be[live].numpy(),
                                          ga[live].numpy()]))  # fmt: skip
        return al, be, ga


def behaviour_cmd(args) -> int:
    import torch
    from b2_family_training import drive_settings, role_worlds

    import grl_snam.sdf_nav as sdf_nav
    from grl_snam import worlds as W
    from grl_snam.learning.arms import constant_coef_mlp
    from grl_snam.learning.objective import SDF_DEFAULTS as D
    from grl_snam.tools import sdf_eval
    from grl_snam.tools.scorecard_eval import load_model

    torch.set_num_threads(args.threads)
    scale = 1.0 / 20.0
    drive = drive_settings(scale, args.ticks)
    rr_m = D["robot_radius_world"]
    split, rw, _ = role_worlds(args.split, "train", first=args.train_worlds)
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=drive["rr"], cache=args.cache, keep=2,
                           log=lambda *a: None)  # fmt: skip
    pick = np.random.default_rng(args.seed).choice(len(rw.worlds), size=args.worlds, replace=False)
    ws = [scenes(rw.worlds[int(i)]) for i in sorted(pick)]
    pairs = [W.world_pairs(w, args.pairs, 9_000_000 + args.seed, rr=drive["rr"]) for w in ws]
    const = constant_coef_mlp(BEST)
    out = {"args": {k: v for k, v in vars(args).items() if k != "func"}, "runs": {}}
    for run in args.run:
        net = load_model(os.path.join(run, "coef_sdf.best_heldout.pt"))
        rec = _Recorder(net)
        res_net, res_const = [], []
        for w, (s, g) in zip(ws, pairs, strict=True):
            rec._last = None
            with torch.no_grad():
                res_net.append(sdf_eval.seek_drive(rec, w.scene, s, g, **drive))
                res_const.append(sdf_eval.seek_drive(const, w.scene, s, g, **drive))
        t = np.concatenate(rec.rows)
        phi_m = t[:, 0] / scale - rr_m
        rate, ticks = t[:, 7], t[:, 8] * sdf_nav.STATE_TICKS
        abg = t[:, -3:]

        def binned(x, edges, labels):
            got = {}
            for lo, hi, lab in zip(edges[:-1], edges[1:], labels, strict=True):
                m = (x >= lo) & (x < hi)
                got[lab] = {
                    "share": float(m.mean()),
                    "abg": [float(v) for v in abg[m].mean(0)] if m.any() else None,
                }
            return got

        def cat(rs, k):
            return np.concatenate([np.asarray(r[k]) for r in rs])

        cn, cc = cat(res_net, "reached") & (cat(res_net, "pen_ticks") == 0), cat(
            res_const, "reached"
        ) & (cat(res_const, "pen_ticks") == 0)
        arr = cn & cc
        out["runs"][run] = {
            "ticks": int(len(t)),
            "mean_abg": [float(v) for v in abg.mean(0)],
            "by_rate": binned(rate, RATE_BINS, ("stalled or backing", "slow", "cruising")),
            "by_clearance_m": binned(phi_m, CLEAR_BINS, ("< 3 m", "3-10 m", "> 10 m")),
            "by_ticks": binned(ticks, TICK_BINS, ("0-250", "250-500", "500-1000")),
            "clean_reach": {"net": float(cn.mean()), "best": float(cc.mean()),
                            "net_only": float((cn & ~cc).mean()),
                            "best_only": float((cc & ~cn).mean())},
            "arrivals_both": {
                "path_m": [float(cat(res_net, "path_m")[arr].mean()),
                           float(cat(res_const, "path_m")[arr].mean())],
                "time_s": [float(cat(res_net, "ticks_to_goal")[arr].mean() * drive["dt"]),
                           float(cat(res_const, "ticks_to_goal")[arr].mean() * drive["dt"])],
                "min_clear_m": [float(cat(res_net, "min_clear_m")[arr].mean()),
                                float(cat(res_const, "min_clear_m")[arr].mean())],
            },
        }  # fmt: skip
        r = out["runs"][run]
        print(
            f"{run}: clean reach net {r['clean_reach']['net']:.3f} best "
            f"{r['clean_reach']['best']:.3f}; mean abg {np.round(r['mean_abg'], 4).tolist()}"
        )
        for key in ("by_rate", "by_clearance_m", "by_ticks"):
            print("  " + key + ": " + "; ".join(
                f"{lab} {v['share']:.0%} {np.round(v['abg'], 4).tolist()}"
                for lab, v in r[key].items() if v["abg"] is not None))  # fmt: skip
        print(
            f"  arrivals both: path {r['arrivals_both']['path_m']}, time "
            f"{r['arrivals_both']['time_s']}, min clearance {r['arrivals_both']['min_clear_m']}"
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


# --------------------------------------------------------------------------- where


def routed_pairs(seek, cache) -> np.ndarray:
    """Per pair of ``seek`` (a ``b2_family_training.Scored``): start and goal in one region where
    the SDF clears the robot's 3 m (``b2_family_training.py routes``' test)."""
    from b2_family_training import role_worlds
    from scipy import ndimage

    from grl_snam import worlds as W

    m0 = seek.metas[0]
    split, test, _ = role_worlds([s["path"] for s in m0["splits"].values()], m0["role"])
    by_id = {w.id: w for w in test.worlds}
    mpu, rr_m = float(m0["metres_per_unit"]), 3.0
    scenes = W.WorldScenes(split, metres_per_unit=mpu, rr=rr_m / mpu, cache=cache, keep=1,
                           log=lambda *a: None)  # fmt: skip
    routed = np.zeros(seek.N, bool)
    for i, rec in enumerate(seek.worlds):
        ws = scenes(by_id[rec["id"]])
        if ws.digest != rec["digest"]:
            raise ValueError(f"world {rec['id'][:12]}: digest mismatch")
        lab, _ = ndimage.label(np.asarray(ws.scene.phi) * mpu > rr_m)
        x0, y0, x1, y1 = ws.scene.bounds
        rows, cols = lab.shape

        def at(p, lab=lab, x0=x0, y0=y0, x1=x1, y1=y1, rows=rows, cols=cols):
            c = np.clip(np.rint((p[:, 0] - x0) / (x1 - x0) * (cols - 1)).astype(int), 0, cols - 1)
            r = np.clip(np.rint((p[:, 1] - y0) / (y1 - y0) * (rows - 1)).astype(int), 0, rows - 1)
            return lab[r, c]

        idx = np.flatnonzero(seek.pair_world == i)
        a, b = at(seek.starts_m[idx]), at(seek.goals_m[idx])
        routed[idx] = (a > 0) & (a == b)
    return routed


def where_cmd(args) -> int:
    import glob

    from b2_family_training import Scored

    seek = Scored(glob.glob(os.path.join(args.seek, "*.npz")))
    native = Scored(glob.glob(os.path.join(args.native, "*.npz")))
    if not np.array_equal(native.starts_m, seek.starts_m):
        raise SystemExit("the seek and native chunks are not the same pairs")
    routed = routed_pairs(seek, args.cache)
    best = seek.get("best", "clean") > 0
    nat = native.get("best", "clean") > 0
    fam = seek.world_family[seek.pair_world]
    cats = {"no route": ~routed, "a route; sim_world reaches it": routed & nat,
            "a route; neither reaches it": routed & ~nat}  # fmt: skip
    out = {"pairs": seek.N, "families": {}}
    for f, name in enumerate(["all", *seek.families]):
        keep = np.ones(seek.N, bool) if name == "all" else fam == f - 1
        miss = keep & ~best
        hit = keep & best
        row = {"missed": int(miss.sum()), "reached": int(hit.sum()), "categories": {}}
        for c, m in cats.items():
            cell = {"share_of_missed": float((miss & m).sum() / max(1, miss.sum()))}
            for net in args.net:
                for kind, key in (("trained", ""), ("untrained", "_untrained")):
                    arms = [a for a in seek.arms if a.startswith(f"{net}.{kind}.")]
                    got = np.mean([seek.get(a, "clean")[miss & m].mean() for a in arms])
                    cell[f"{net}{key}_reaches"] = float(got)
            row["categories"][c] = cell
        for net in args.net:
            arms = [a for a in seek.arms if a.startswith(f"{net}.trained.")]
            row[f"{net}_misses_of_best_reached"] = float(
                np.mean([1 - seek.get(a, "clean")[hit].mean() for a in arms]))  # fmt: skip
        out["families"][name] = row
        print(f"{name}: missed {row['missed']}; " + "; ".join(
            f"{c} {v['share_of_missed']:.1%} (" + ", ".join(
                f"{n} {v[f'{n}_reaches']:.1%} [step 0: {v[f'{n}_untrained_reaches']:.1%}]"
                for n in args.net) + ")"
            for c, v in row["categories"].items()) + "; " + ", ".join(
            f"{n} misses {row[f'{n}_misses_of_best_reached']:.1%} of best's" for n in args.net))  # fmt: skip
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def pairs_cmd(args) -> int:
    import glob

    from b2_family_training import AustinScored, Scored

    out = {}
    seek = Scored(glob.glob(os.path.join(args.seek, "*.npz")))
    for name, sc in (("seek", seek),
                     ("native", Scored(glob.glob(os.path.join(args.native, "*.npz"))))):  # fmt: skip
        out[f"{name}_arms"] = np.array(sc.arms)
        for m in ("clean", "reached"):
            out[f"{name}_{m}"] = np.stack([sc.get(a, m) > 0 for a in sc.arms]).astype(np.uint8)
    out["pair_world"] = seek.pair_world.astype(np.int32)
    out["starts_m"] = seek.starts_m.astype(np.float32)
    out["goals_m"] = seek.goals_m.astype(np.float32)
    for name, d in (("austin_seek", args.austin_seek), ("austin_native", args.austin_native)):
        sc = AustinScored(glob.glob(os.path.join(d, "*.npz")))
        out[f"{name}_arms"] = np.array(sc.arms)
        out[f"{name}_clean"] = np.stack([sc.get(a, "clean") > 0 for a in sc.arms]).astype(np.uint8)
    m0 = seek.metas[0]
    out["meta"] = json.dumps({"worlds": seek.worlds, "arms": m0["arms"], "drive": m0["drive"],
                              "pair_seed": m0["pair_seed"]})  # fmt: skip
    np.savez_compressed(args.out, **out)
    print(f"{args.out}: {seek.N} pairs, {len(out['seek_arms'])} seek arms")
    return 0


# --------------------------------------------------------------------------- merge


def merge_cmd(args) -> int:
    import glob

    names = sorted(
        {os.path.basename(p) for d in args.dirs for p in glob.glob(os.path.join(d, "*.npz"))}
    )
    os.makedirs(args.out, exist_ok=True)
    for name in names:
        paths = [os.path.join(d, name) for d in args.dirs]
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"{name}: not in {', '.join(os.path.dirname(p) for p in missing)}")
        zs = [dict(np.load(p, allow_pickle=False)) for p in paths]
        out = {}
        metas = []
        for p, z in zip(paths, zs, strict=True):
            for k, v in z.items():
                if k == "meta":
                    metas.append(json.loads(str(v)))
                elif k.startswith("arm."):
                    if k in out:
                        raise SystemExit(f"{name}: {k} is in two inputs")
                    out[k] = v
                elif k in out:
                    if not np.array_equal(out[k], v):
                        raise SystemExit(f"{name}: {k} differs in {p}")
                else:
                    out[k] = v
        if metas:
            m0 = metas[0]
            for p, m in zip(paths[1:], metas[1:], strict=True):
                for k in m0:
                    if k not in ("arms", "verified") and m.get(k) != m0[k]:
                        raise SystemExit(f"{name}: meta {k!r} differs in {p}")
            m0["arms"] = {a: sp for m in metas for a, sp in m["arms"].items()}
            m0["verified"] = [list(v) for v in zip(*(m["verified"] for m in metas), strict=True)]
            m0["merged"] = [os.path.abspath(p) for p in paths]
            out["meta"] = json.dumps(m0)
        np.savez_compressed(os.path.join(args.out, name), **out)
    print(f"merged {len(names)} chunks of {len(args.dirs)} inputs into {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="does the leg objective rank constants as clean reach does?")
    g.add_argument("sweep", help="B0's b0_sweep.npz")
    g.add_argument("--task", action="store_true", help="the task objective's terms too (drives)")
    g.add_argument("--cache", help="--task: the world cache")
    g.add_argument(
        "--split",
        action="append",
        help="--task: the families' splits (to make a " "world the cache lacks)",
    )
    g.add_argument("--threads", type=int, default=4)
    g.add_argument("--json")
    g.set_defaults(func=gate_cmd)
    b = sub.add_parser("behaviour", help="what a state net does with its state (descriptive)")
    b.add_argument("--split", action="append", required=True)
    b.add_argument("--train-worlds", type=int, default=200)
    b.add_argument("--cache", required=True)
    b.add_argument("--run", action="append", required=True, help="a run dir (its pick is driven)")
    b.add_argument("--worlds", type=int, default=40)
    b.add_argument("--pairs", type=int, default=16)
    b.add_argument("--ticks", type=int, default=1000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--json")
    b.set_defaults(func=behaviour_cmd)
    w = sub.add_parser("where", help="of the pairs best misses, by route category, what nets reach")
    w.add_argument("--seek", required=True)
    w.add_argument("--native", required=True)
    w.add_argument("--cache", required=True)
    w.add_argument("--net", action="append", default=None)
    w.add_argument("--json")
    w.set_defaults(func=where_cmd)
    q = sub.add_parser("pairs", help="every arm's outcome per pair, in one npz")
    q.add_argument("--seek", required=True)
    q.add_argument("--native", required=True)
    q.add_argument("--austin-seek", required=True)
    q.add_argument("--austin-native", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=pairs_cmd)
    m = sub.add_parser("merge", help="score chunks with some arms each into chunks with all")
    m.add_argument("dirs", nargs="+", help="chunk directories, the same chunk names in each")
    m.add_argument("--out", required=True)
    m.set_defaults(func=merge_cmd)
    p = sub.add_parser("pilot", help="the evolution-strategies signal on training worlds")
    p.add_argument("--split", action="append", required=True)
    p.add_argument("--train-worlds", type=int, default=200)
    p.add_argument("--cache", required=True)
    p.add_argument("--net", action="append", choices=("state", "base"))
    p.add_argument("--sigma", action="append", type=float, required=True)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--legs", type=int, default=16)
    p.add_argument("--ticks", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--json")
    p.set_defaults(func=pilot_cmd)
    args = ap.parse_args(argv)
    if args.cmd == "pilot" and not args.net:
        args.net = ["state"]
    if args.cmd == "where" and not args.net:
        args.net = ["state", "base"]
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
