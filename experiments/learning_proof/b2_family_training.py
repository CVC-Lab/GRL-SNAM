"""B2: nets trained on five world families, scored against the best constant on their test worlds
(docs/learning-validation.md §13).

Subcommands:

- ``worlds``: make every world a run needs and keep it in the cache by its id, in parallel: the
  training pool (the first ``--train-worlds`` of each split's train role), the validation worlds
  the pick drives (``--val-worlds`` of each, drawn with ``--val-seed`` as ``grl-snam train`` draws
  them) and, with ``--test``, every test world.
- ``ownmean``: each run's pick (``coef_sdf.best_heldout.pt``) on its own validation pairs (the
  ones its history says the pick was made on); each head's mean there, over the pairs of each
  pair's mean over its ticks, is the run's own-mean constant (``const:A,B,G``).
- ``score``: every arm on one chunk of the test worlds (world ``k`` of the merged test roles is in
  chunk ``k % chunks``), ``--pairs`` pairs a world drawn as ``grl-snam arms-eval --cases worlds``
  draws them (``worlds.world_pairs``, ``--pair-seed``), on the seek drive or on libcvc's
  ``sim_world`` (the deployed navigator: the carrot FSM with its wall-follow escape, on nav's
  kinematic bicycle, as ``sdf_arms.austin_native`` drives Austin). Per pair outcomes to an npz.
- ``report``: the pre-registered comparisons (§13.4) from every chunk of a scorer, each a paired
  difference with a 95% percentile interval from a three-level bootstrap: the training seeds,
  then each family's worlds, then each drawn world's pairs, all with replacement. With
  ``--arms-dir``, one ``grl_snam.arms/v1`` table per training run for ``grl-snam learn-report``.
- ``routes``: which test pairs have a route at all at the robot's clearance (start and goal in one
  region of the grid where the SDF clears 3 m), and where the pairs the best constant misses go:
  no route, reached by ``sim_world``'s escape, or neither (§13.4's "where next").

Arm names are ``NET.KIND.SEED`` (``state.trained.0``, ``base.ownmean.2``) or a constant's own name
(``best``, ``bias``).

    python experiments/learning_proof/b2_family_training.py score --split F/open.split.json ... \\
        --scorer seek --chunk 0 --chunks 20 --arm best=const:1,0.375,0.0001 \\
        --arm state.trained.0=runs/state/seed0/coef_sdf.best_heldout.pt --out seek/0.npz
    python experiments/learning_proof/b2_family_training.py report seek/ --json b2_seek.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: The seek drive's carrot, metres (``arms-eval``'s and the task objective's).
CARROT_M = 36.0
#: The pre-registered comparisons (§13.4): ``(name, a, b, nets)``. ``a`` and ``b`` are arm kinds
#: (``trained``, ``untrained``, ``ownmean``) of the net, or a constant's name.
COMPARISONS = (
    ("trained-best", "trained", "best"),
    ("trained-untrained", "trained", "untrained"),
    ("trained-ownmean", "trained", "ownmean"),
    ("untrained-best", "untrained", "best"),
    ("ownmean-best", "ownmean", "best"),
)
#: Descriptive, not pre-registered: the run's last net (step 4000), what training made of it.
EXTRA = (
    ("final-best", "final", "best"),
    ("final-untrained", "final", "untrained"),
)
NETS = ("state", "base")


def family_name(split_path: str) -> str:
    """A family's short name: its split file's name before the first dot."""
    return Path(split_path).name.split(".")[0]


def drive_settings(scale: float, ticks: int) -> dict:
    from grl_snam import worlds as W
    from grl_snam.learning.objective import SDF_DEFAULTS as D

    return dict(rr=D["robot_radius_world"] * scale, d_hat=D["d_hat"], dt=D["dt"], vmax=D["vmax"],
                nsub=3, ticks=int(ticks), reach_tol=W.REACH_M * scale, carrot=CARROT_M * scale)  # fmt: skip


def role_worlds(paths, role, first=None):
    """The merged role of the splits at ``paths`` (``worlds.SplitSet``), each world's family name
    beside it."""
    from grl_snam import worlds as W

    split = W.read_splits(list(paths))
    parts = getattr(split, "splits", [split])
    names = {s.family_id: family_name(p) for s, p in zip(parts, paths, strict=True)}
    if len(parts) > 1:
        rw = split.role(role, first=first)
    else:
        rw = split.role(role)
        if first is not None:
            rw.worlds = rw.worlds[: int(first)]
    return split, rw, names


# --------------------------------------------------------------------------- worlds


def _make(job):
    import torch

    from grl_snam import worlds as W

    torch.set_num_threads(1)
    split = W.read_splits(job["paths"])
    scenes = W.WorldScenes(split, metres_per_unit=job["mpu"], rr=job["rr"], cache=job["cache"],
                           keep=1, log=lambda *a: None)  # fmt: skip
    t0 = time.time()
    out = []
    for wid, fam, idx in job["worlds"]:
        ws = scenes(W.World(wid, fam, idx))
        out.append((wid, ws.digest, ws.info.get("blocked")))
    return out, time.time() - t0


def worlds_cmd(args) -> int:
    from multiprocessing import Pool

    from grl_snam import worlds as W

    mpu = 20.0
    rr = 3.0 / mpu
    todo = []
    _, train, _ = role_worlds(args.split, "train", args.train_worlds)
    todo += train.worlds
    split = W.read_splits(list(args.split))
    for s in getattr(split, "splits", [split]):
        todo += W.sample_worlds(s.role("validation").worlds, args.val_worlds, args.val_seed)
        if args.test:
            todo += s.role("test").worlds
    seen, jobs = set(), []
    flat = [w for w in todo if not (w.id in seen or seen.add(w.id))]
    for k in range(args.jobs):
        part = flat[k :: args.jobs]
        if part:
            jobs.append({"paths": list(args.split), "mpu": mpu, "rr": rr, "cache": args.cache,
                         "worlds": [(w.id, w.family, w.index) for w in part]})  # fmt: skip
    t0 = time.time()
    with Pool(len(jobs)) as pool:
        done = pool.map(_make, jobs)
    n = sum(len(d) for d, _ in done)
    print(f"{n} worlds in the cache {args.cache} ({time.time() - t0:.0f}s wall, "
          f"{sum(t for _, t in done):.0f}s on {len(jobs)} processes)")  # fmt: skip
    return 0


# --------------------------------------------------------------------------- own-mean constant


def ownmean_cmd(args) -> int:
    import torch

    from grl_snam import worlds as W
    from grl_snam.learning_history import read_history
    from grl_snam.tools import sdf_eval
    from grl_snam.tools.scorecard_eval import load_model

    torch.set_num_threads(1)
    out = {}
    for run in args.run:
        hist = read_history(os.path.join(run, "history.jsonl"))
        hdr = hist[0]
        rec = hdr["worlds"]
        split = W.read_splits(list(args.split))
        val = split.role("validation")
        by_id = {w.id: w for w in val.worlds}
        ids = rec["validation"]["ids"]
        scale = 1.0 / float(hdr["metres_per_unit"])
        drive = drive_settings(scale, int(hdr["heldout_ticks"]))
        scenes = W.WorldScenes(split, metres_per_unit=1.0 / scale, rr=drive["rr"],
                               cache=args.cache, keep=1, log=lambda *a: None)  # fmt: skip
        counts = W.split_pairs(int(hdr["heldout_pairs"]), len(ids))
        model = load_model(os.path.join(run, "coef_sdf.best_heldout.pt"))
        sums, npairs = np.zeros(3), 0
        for wid, n in zip(ids, counts, strict=True):
            ws = scenes(by_id[wid])
            if ws.digest != rec["digests"][wid]:
                raise ValueError(f"world {wid[:12]}: digest {ws.digest[:12]}, the run's "
                                 f"{rec['digests'][wid][:12]}")  # fmt: skip
            s, g = W.world_pairs(ws, n, int(hdr["val_seed"]), rr=drive["rr"],
                                 pair_m=tuple(rec["pair_m"]))  # fmt: skip
            with torch.no_grad():
                d = sdf_eval.seek_drive(model, ws.scene, s, g, **drive)
            sums += [float(np.sum(d[h])) for h in ("alpha", "beta", "gamma")]
            npairs += n
        abg = (sums / npairs).tolist()
        end = [r for r in hist if r.get("kind") == "end"]
        out[run] = {"const": "const:" + ",".join(f"{x:.6g}" for x in abg), "abg": abg,
                    "pairs": npairs, "worlds": len(ids),
                    "best_step": end[0].get("best_step") if end else None}  # fmt: skip
        print(f"{run}: pick at step {out[run]['best_step']}, own mean {out[run]['const']} "
              f"({npairs} validation pairs on {len(ids)} worlds)")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


# --------------------------------------------------------------------------- score


def load_arm(spec: str, like=None):
    from grl_snam.learning.arms import ArmSpec, load_arm_model

    return load_arm_model(ArmSpec("arm", spec), like=like)


def seek_arms(models, ws, starts, goals, drive: dict) -> list[dict]:
    """Every arm on ``ws``'s pairs in one seek drive: arm ``k``'s rows are block ``k``, through
    its net alone (``sdf_nav.RowBlocks``), all on the world's field. A net's matmul rounds by its
    batch, so each net sees only its own rows; the field's sampling and the rollout are per row,
    as B0 found for constants. :func:`score_cmd` drives one arm a world alone again and stops if
    it differs. Per arm the drive's arrays."""
    import torch

    import grl_snam.sdf_nav as sdf_nav
    from grl_snam.tools import sdf_eval

    K, n = len(models), len(starts)
    with torch.no_grad():
        d = sdf_eval.seek_drive(sdf_nav.RowBlocks(models, [n] * K), ws.scene, starts.repeat(K, 1),
                                goals.repeat(K, 1), **drive)  # fmt: skip
    return [{k: np.asarray(v)[j * n : (j + 1) * n] for k, v in d.items()} for j in range(K)]


def native_drive(model, ws, starts, goals, drive: dict, ticks: int, tmp: str) -> dict:
    """``model`` on ``ws``'s pairs on libcvc's ``sim_world`` (``sdf_arms.austin_native``'s call):
    per pair reached, penetration ticks, path, closest clearance and the gap left, metres."""
    from grl_snam import nav_native
    from grl_snam.nav import SdfNavigator
    from grl_snam.tools.coef_export import write_coef_mlp

    _pycvc = nav_native._pycvc
    scene = ws.scene
    occ = np.ascontiguousarray(scene.phi < 0.0, np.uint8)
    rows, cols = occ.shape
    mnx, mny, mxx, mxy = scene.bounds
    v = SdfNavigator.VEHICLE_DEFAULTS
    o = np.ascontiguousarray(starts.cpu().numpy(), np.float32)
    g = np.ascontiguousarray(goals.cpu().numpy(), np.float32)
    n = o.shape[0]
    wp = os.path.join(tmp, "arm.cvcnav")
    write_coef_mlp(model, wp)
    h = _pycvc.nav_sim_world_create(
        occ, occ, wp, o, g, np.ones((n, 3), np.float32), rows, cols, mnx, mny, mxx, mxy,
        scene.center[0], scene.center[1], scene.scale, 60.0, 240, 2 * np.pi,
        drive["rr"], drive["d_hat"], drive["dt"], drive["vmax"], v["L"], v["delta_max"],
        v["a_max"], v["a_lat_max"], v["k_steer"], int(drive["nsub"]),
        int(bool(v["allow_reverse"])), drive["reach_tol"], 4, 1, 2.2, -1.4, 8.0, 1, 0.5, 0.15,
        4.0,
    )  # fmt: skip
    world = nav_native.NativeSimWorld(h, n)
    world.set_plant(None)
    world.begin_nav_stats(scene_id=ws.world.short, seed=0, checkpoint="arm")
    for _ in range(int(ticks)):
        world.step(1)  # one thread: the same outcomes, without a thread pool per tick
        if bool(world.snapshot()[4].all()):
            break
    pos, *_ = world.snapshot()
    veh = world.nav_stats()["per_vehicle"]
    gw = np.stack([g[:, 0] / scene.scale + scene.center[0],
                   g[:, 1] / scene.scale + scene.center[1]], 1)  # fmt: skip
    out = {k: np.zeros(n) for k in ("reached", "pen_ticks", "path_m", "min_clear_m", "gap_m")}
    for i, r in enumerate(veh):
        arrived = int(r.get("goals_reached", 0)) >= 1 or bool(r.get("arrived", False))
        out["reached"][i] = float(arrived)
        out["pen_ticks"][i] = float(r.get("penetration_steps", 0))
        out["path_m"][i] = float(r.get("total_path_m", 0.0))
        out["min_clear_m"][i] = float(r.get("min_clearance_m", np.nan))
        out["gap_m"][i] = float(np.hypot(*(pos[i] - gw[i])))
    return out


def score_cmd(args) -> int:
    import torch

    from grl_snam import worlds as W
    from grl_snam.tools import sdf_eval

    torch.set_num_threads(1)
    t0 = time.time()
    split, test, names = role_worlds(args.split, args.role)
    mine = [w for k, w in enumerate(test.worlds) if k % args.chunks == args.chunk]
    scale = 1.0 / 20.0
    ticks = args.ticks or (1000 if args.scorer == "seek" else 3000)
    drive = drive_settings(scale, 1000 if args.scorer == "native" else ticks)
    scenes = W.WorldScenes(split, metres_per_unit=20.0, rr=drive["rr"], cache=args.cache, keep=2,
                           log=lambda *a: None)  # fmt: skip
    specs = [a.partition("=") for a in args.arm]
    models = {}
    for name, _, spec in specs:
        if not spec.startswith("const:"):
            models[name] = load_arm(spec)
    like = next(iter(models.values()), None)
    for name, _, spec in specs:
        if spec.startswith("const:"):
            models[name] = load_arm(spec, like=like)
    arms = [name for name, _, _ in specs]
    if args.scorer == "native":
        bad = [a for a in arms if getattr(models[a], "use_state", False)]
        if bad:
            raise SystemExit(f"sim_world cannot drive a state net: {', '.join(bad)}")
    keys = ("reached", "clean", "pen_ticks", "gap_m", "min_clear_m", "path_m")
    if args.scorer == "seek":
        keys += ("ticks_to_goal", "alpha", "beta", "gamma")
    vals = {a: {k: [] for k in keys} for a in arms}
    recs, starts_m, goals_m, pair_world, verified = [], [], [], [], []
    tmp = tempfile.mkdtemp(prefix="b2-native-")
    for i, w in enumerate(mine):
        ws = scenes(w)
        s, g = W.world_pairs(ws, args.pairs, args.pair_seed, rr=drive["rr"], pair_m=W.PAIR_M)
        recs.append(dict(w.record(), family_name=names.get(w.family, ""), digest=ws.digest,
                         blocked=ws.info.get("blocked"), pairs=len(s)))  # fmt: skip
        cx, cy = ws.scene.center
        starts_m.append(s.cpu().numpy() / scale + [cx, cy])
        goals_m.append(g.cpu().numpy() / scale + [cx, cy])
        pair_world.append(np.full(len(s), i, np.int32))
        if args.scorer == "seek":
            got = seek_arms([models[a] for a in arms], ws, s, g, drive)
            # One arm, drawn per world, driven alone again: the batch must be it, bit for bit.
            rng = np.random.default_rng([args.pair_seed, int(w.id[:8], 16)])
            k = int(rng.integers(0, len(arms)))
            with torch.no_grad():
                e = sdf_eval.seek_drive(models[arms[k]], ws.scene, s, g, **drive)
            for key in ("reached", "gap_m", "pen_ticks", "path_m"):
                if not np.array_equal(np.asarray(e[key]), got[k][key]):
                    raise RuntimeError(f"world {w.short}: arm {arms[k]} batched and alone differ")
            verified.append(arms[k])
        for j, a in enumerate(arms):
            if args.scorer == "seek":
                d = got[j]
                d["clean"] = sdf_eval.clean_reach(d)
            else:
                d = native_drive(models[a], ws, s, g, drive, ticks, tmp)
                d["clean"] = (d["reached"] > 0) & (d["pen_ticks"] == 0)
            for k in keys:
                vals[a][k].append(np.asarray(d[k], np.float64))
        print(f"world {w.short} ({names.get(w.family, '?')}): {len(s)} pairs, {len(arms)} arms "
              f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    out = {"meta": json.dumps({
        "scorer": args.scorer, "ticks": ticks, "role": args.role, "pairs": args.pairs,
        "pair_seed": args.pair_seed, "chunk": args.chunk, "chunks": args.chunks,
        "splits": {family_name(p): {"path": p, "id": s.id} for p, s in
                   zip(args.split, getattr(split, "splits", [split]), strict=True)},
        "worlds": recs, "arms": dict((n, sp) for n, _, sp in specs),
        "drive": {k: v for k, v in drive.items() if k != "ticks"}, "metres_per_unit": 20.0,
        "verified": verified,
    })}  # fmt: skip
    out["pair_world"] = np.concatenate(pair_world)
    out["starts_m"] = np.concatenate(starts_m).astype(np.float32)
    out["goals_m"] = np.concatenate(goals_m).astype(np.float32)
    for a in arms:
        for k in keys:
            out[f"arm.{a}.{k}"] = np.concatenate(vals[a][k])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"{args.scorer} chunk {args.chunk}/{args.chunks}: {len(mine)} worlds, "
          f"{len(out['pair_world'])} pairs, {len(arms)} arms ({time.time() - t0:.0f}s)")  # fmt: skip
    return 0


# --------------------------------------------------------------------------- report


class Scored:
    """Every chunk of one scorer, pooled: per arm and metric a ``[N]`` array over the pairs; each
    pair's world, and each world's family."""

    def __init__(self, paths):
        paths = sorted(paths)
        if not paths:
            raise SystemExit("no chunks")
        self.metas, parts = [], []
        for p in paths:
            z = np.load(p, allow_pickle=False)
            self.metas.append(json.loads(str(z["meta"])))
            parts.append({k: z[k] for k in z.files if k != "meta"})
        m0 = self.metas[0]
        self.scorer = m0["scorer"]
        self.worlds, pw, base = [], [], 0
        for m, z in zip(self.metas, parts, strict=True):
            self.worlds += m["worlds"]
            pw.append(z["pair_world"] + base)
            base += len(m["worlds"])
        self.pair_world = np.concatenate(pw)
        self.arms = sorted({k.split(".", 1)[1].rsplit(".", 1)[0] for k in parts[0]
                            if k.startswith("arm.")})  # fmt: skip
        self.v = {}
        for k in parts[0]:
            if k.startswith("arm."):
                self.v[k[4:]] = np.concatenate([z[k] for z in parts])
        self.starts_m = np.concatenate([z["starts_m"] for z in parts])
        self.goals_m = np.concatenate([z["goals_m"] for z in parts])
        self.families = sorted({w["family_name"] for w in self.worlds})
        self.world_family = np.array([self.families.index(w["family_name"]) for w in self.worlds])
        ids = [w["id"] for w in self.worlds]
        if len(set(ids)) != len(ids):
            raise SystemExit("a world is in two chunks")
        self.N = len(self.pair_world)

    def get(self, arm, metric):
        return self.v[f"{arm}.{metric}"]

    def seeds(self, net, kind):
        """The seeds of ``net.kind.*`` arms, sorted."""
        p = f"{net}.{kind}."
        return sorted(int(a[len(p) :]) for a in self.arms if a.startswith(p))

    def rows(self, net, kind, metric, seeds):
        """``[S, N]``: the arm per seed, or a constant's one row broadcast."""
        if kind in self.arms:
            return self.get(kind, metric)[None, :].repeat(len(seeds), 0)
        return np.stack([self.get(f"{net}.{kind}.{s}", metric) for s in seeds])


class AustinScored(Scored):
    """``b1_power.py score`` chunks (Austin's test seeds) as a :class:`Scored`: one family, and each
    pair its own unit (the bootstrap resamples seeds, then pairs)."""

    def __init__(self, paths):
        paths = sorted(paths)
        if not paths:
            raise SystemExit("no chunks")
        zs = [np.load(p, allow_pickle=False) for p in paths]
        self.metas = [{"test_seed": int(z["test_seed"]), "ticks": int(z["ticks"])} for z in zs]
        names = sorted({k[4:].rsplit(".", 1)[0] for k in zs[0].files if k.startswith("arm.")})
        self.arms = names
        self.v = {}
        for a in names:
            for m in ("reached", "pen_ticks", "gap_m"):
                self.v[f"{a}.{m}"] = np.concatenate([z[f"arm.{a}.{m}"] for z in zs])
            self.v[f"{a}.clean"] = ((self.v[f"{a}.reached"] > 0)
                                    & (self.v[f"{a}.pen_ticks"] == 0)).astype(np.float64)  # fmt: skip
        self.N = len(self.v[f"{names[0]}.clean"])
        self.scorer = "austin"
        self.families = ["austin"]
        self.pair_world = np.arange(self.N)
        self.world_family = np.zeros(self.N, np.int64)
        self.worlds = [{"id": f"pair{i}", "family_name": "austin"} for i in range(self.N)]


def nested_boot(d, pair_world, world_family, *, n_boot=2000, seed=0, batch=50,
                families=None) -> np.ndarray:  # fmt: skip
    """The three-level bootstrap's draws of the mean of ``d`` (``[S, N]``, seeds x pairs; the
    seeds drove the same pairs): each draw resamples the seeds, then within each family its
    worlds, then within each drawn world its pairs, all with replacement. ``families`` (a set of
    family indices) restricts it to those families' worlds. Returns ``[n_boot]``."""
    rng = np.random.default_rng(seed)
    S, N = d.shape
    W = len(world_family)
    order = np.argsort(pair_world, kind="stable")
    counts = np.bincount(pair_world, minlength=W)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ds = d[:, order]
    fams = sorted(set(world_family.tolist()) if families is None else families)
    fam_worlds = [np.flatnonzero(world_family == f) for f in fams]
    out = np.empty(n_boot)
    for b0 in range(0, n_boot, batch):
        k = min(batch, n_boot - b0)
        sw = rng.integers(0, S, (k, S))
        wts = np.zeros((k, S))
        np.add.at(wts, (np.arange(k)[:, None], sw), 1.0 / S)
        dm = wts @ ds  # [k, N]: the drawn seeds' mean, pair by pair
        tot = np.zeros(k)
        cnt = np.zeros(k)
        for fw in fam_worlds:
            wd = fw[rng.integers(0, len(fw), (k, len(fw)))]  # [k, Wf]
            n_w = counts[wd]  # [k, Wf]
            P = int(n_w.max())
            u = rng.random((k, len(fw), P))
            pi = starts[wd][..., None] + np.minimum((u * n_w[..., None]).astype(np.int64),
                                                    n_w[..., None] - 1)  # fmt: skip
            valid = np.arange(P)[None, None, :] < n_w[..., None]
            vals = np.take_along_axis(dm, pi.reshape(k, -1), 1).reshape(pi.shape)
            tot += np.where(valid, vals, 0.0).sum((1, 2))
            cnt += n_w.sum(1)
        out[b0 : b0 + k] = tot / cnt
    return out


def compare(sc: Scored, a_rows, b_rows, *, n_boot, seed, families=None) -> dict:
    d = (a_rows - b_rows).astype(np.float64)
    if families is not None:
        keep = np.isin(sc.world_family[sc.pair_world], list(families))
        mean = float(d[:, keep].mean())
        per_seed = [float(x) for x in d[:, keep].mean(1)]
    else:
        mean = float(d.mean())
        per_seed = [float(x) for x in d.mean(1)]
    boots = nested_boot(d, sc.pair_world, sc.world_family, n_boot=n_boot, seed=seed,
                        families=families)  # fmt: skip
    lo, hi = np.percentile(boots, [2.5, 97.5])
    disc = a_rows != b_rows
    if families is not None:
        disc = disc[:, keep]
    return {"mean": mean, "ci": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0),
            "per_seed": per_seed, "discordant": float(disc.mean())}  # fmt: skip


def report_cmd(args) -> int:
    paths = glob.glob(os.path.join(args.dir, "*.npz"))
    sc = AustinScored(paths) if args.austin else Scored(paths)
    metric = "clean"
    out = {"scorer": sc.scorer, "pairs": sc.N, "worlds": len(sc.worlds), "families": sc.families,
           "n_boot": args.boot, "levels": {}, "nets": {}}  # fmt: skip
    for a in sc.arms:
        out["levels"][a] = {"clean_reach": float(sc.get(a, "clean").mean()),
                            "reach": float(sc.get(a, "reached").mean())}  # fmt: skip
        if "alpha" in [k.rsplit(".", 1)[1] for k in sc.v if k.startswith(a + ".")]:
            out["levels"][a]["abg"] = [
                float(sc.get(a, h).mean()) for h in ("alpha", "beta", "gamma")
            ]
    lines = [f"{sc.scorer}: {sc.N} pairs on {len(sc.worlds)} worlds ({', '.join(sc.families)})"]
    for net in NETS:
        seeds = sc.seeds(net, "trained")
        if not seeds:
            continue
        rows = {}
        for name, a, b in COMPARISONS + EXTRA:
            have = all(k in sc.arms or sc.seeds(net, k) for k in (a, b))
            if not have:
                continue
            ra, rb = sc.rows(net, a, metric, seeds), sc.rows(net, b, metric, seeds)
            r = compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed)
            r["by_family"] = {}
            for f, fam in enumerate(sc.families if len(sc.families) > 1 else []):
                r["by_family"][fam] = compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed,
                                              families={f})  # fmt: skip
            rows[name] = r
            lines.append(f"{net} {name}: {100 * r['mean']:+.2f} pts "
                         f"[{100 * r['ci'][0]:+.2f}, {100 * r['ci'][1]:+.2f}]"
                         f"{' *' if r['excludes_zero'] else ''}; per seed "
                         + ", ".join(f"{100 * x:+.2f}" for x in r["per_seed"])
                         + f"; pairs differing {100 * r['discordant']:.1f}%")  # fmt: skip
        out["nets"][net] = {"seeds": seeds, "comparisons": rows}
    if all(sc.seeds(n, "trained") for n in NETS):
        seeds = sorted(set(sc.seeds("state", "trained")) & set(sc.seeds("base", "trained")))
        ra, rb = sc.rows("state", "trained", metric, seeds), sc.rows(
            "base", "trained", metric, seeds
        )
        r = compare(sc, ra, rb, n_boot=args.boot, seed=args.boot_seed)
        out["state-base"] = r
        lines.append(f"state trained - base trained: {100 * r['mean']:+.2f} pts "
                     f"[{100 * r['ci'][0]:+.2f}, {100 * r['ci'][1]:+.2f}]")  # fmt: skip
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if args.arms_dir:
        write_arms_tables(sc, args)
    return 0


def write_arms_tables(sc: Scored, args) -> None:
    """One ``grl_snam.arms/v1`` table per net and training seed (arms ``trained``, ``untrained``,
    ``constant`` = the own-mean constant, ``best``), case ``worlds``, for ``learn-report``."""
    from grl_snam import worlds as W
    from grl_snam.learning.arms import ArmSpec, arms_table
    from grl_snam.tools.arms_eval import DIRECTION, FAMILY, PRIMARY, UNIT

    os.makedirs(args.arms_dir, exist_ok=True)
    units, k_in = [], {}
    for w in sc.pair_world:
        k = k_in.get(w, 0)
        k_in[w] = k + 1
        units.append(f"{W.short(sc.worlds[w]['id'])}{W.UNIT_SEP}{k}")
    records = {W.short(w["id"]): {"id": w["id"], "family": w["family"], "kind": w["kind"],
                                  "index": w.get("index"), "digest": w["digest"],
                                  "pairs": w["pairs"], "from": "drawn"} for w in sc.worlds}  # fmt: skip
    metrics = {"clean_reach": "clean", "reach": "reached", "gap_m": "gap_m",
               "min_clear_m": "min_clear_m"}  # fmt: skip
    for net in NETS:
        for s in sc.seeds(net, "trained"):
            names = {"trained": f"{net}.trained.{s}", "untrained": f"{net}.untrained.{s}",
                     "constant": f"{net}.ownmean.{s}", "best": "best"}  # fmt: skip
            names = {k: v for k, v in names.items() if v in sc.arms}
            values = {"worlds": {m: {a: dict(zip(units, sc.get(src, key).tolist(), strict=True))
                                     for a, src in names.items()}
                                 for m, key in metrics.items()}}  # fmt: skip
            specs = [ArmSpec(a, sc.metas[0]["arms"][src]) for a, src in names.items()]
            table = arms_table(
                values, specs, reference="best",
                direction={m: DIRECTION["worlds"][m] for m in metrics},
                primary={"worlds": [m for m in PRIMARY["worlds"] if m in metrics]},
                case_flags={"worlds": [f"{sc.scorer}: {sc.N} test pairs on {len(sc.worlds)} "
                                       f"worlds ({', '.join(sc.families)})"]},
                family={"worlds": FAMILY["worlds"]}, unit={"worlds": UNIT["worlds"]},
                n_boot=args.table_boot, seed=1, worlds={"worlds": records},
                meta={"tool": "experiments/learning_proof/b2_family_training.py",
                      "label": f"{net} seed {s} ({sc.scorer})"},
            )  # fmt: skip
            p = os.path.join(args.arms_dir, f"{net}.seed{s}.{sc.scorer}.arms.json")
            Path(p).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
            print(f"wrote {p}")


# --------------------------------------------------------------------------- routes


def routes_cmd(args) -> int:
    """Where the reach the best constant leaves is (see the module docstring)."""
    from scipy import ndimage

    from grl_snam import worlds as W

    seek = Scored(glob.glob(os.path.join(args.seek, "*.npz")))
    native = Scored(glob.glob(os.path.join(args.native, "*.npz"))) if args.native else None
    m0 = seek.metas[0]
    paths = [s["path"] for s in m0["splits"].values()]
    split, test, _ = role_worlds(paths, m0["role"])
    by_id = {w.id: w for w in test.worlds}
    mpu = float(m0["metres_per_unit"])
    rr_m = 3.0
    scenes = W.WorldScenes(split, metres_per_unit=mpu, rr=rr_m / mpu, cache=args.cache, keep=1,
                           log=lambda *a: None)  # fmt: skip
    routed = np.zeros(seek.N, bool)
    for i, rec in enumerate(seek.worlds):
        ws = scenes(by_id[rec["id"]])
        if ws.digest != rec["digest"]:
            raise ValueError(f"world {rec['id'][:12]}: digest mismatch")
        phi = np.asarray(ws.scene.phi) * mpu
        lab, _ = ndimage.label(phi > rr_m)
        x0, y0, x1, y1 = ws.scene.bounds
        rows, cols = phi.shape

        def at(p, lab=lab, x0=x0, y0=y0, x1=x1, y1=y1, rows=rows, cols=cols):
            c = np.clip(np.rint((p[:, 0] - x0) / (x1 - x0) * (cols - 1)).astype(int), 0, cols - 1)
            r = np.clip(np.rint((p[:, 1] - y0) / (y1 - y0) * (rows - 1)).astype(int), 0, rows - 1)
            return lab[r, c]

        idx = np.flatnonzero(seek.pair_world == i)
        a, b = at(seek.starts_m[idx]), at(seek.goals_m[idx])
        routed[idx] = (a > 0) & (a == b)
    best = seek.get("best", "clean") > 0
    out = {"robot_radius_m": rr_m, "pairs": seek.N, "families": {}}
    if native is not None:
        if not np.array_equal(native.starts_m, seek.starts_m):
            raise SystemExit("the seek and native chunks are not the same pairs")
        nat_best = native.get("best", "clean") > 0
    for f, fam in enumerate([None, *seek.families]):
        keep = np.ones(seek.N, bool) if fam is None else (
            seek.world_family[seek.pair_world] == f - 1)  # fmt: skip
        miss = keep & ~best
        row = {"pairs": int(keep.sum()), "best_clean": float(best[keep].mean()),
               "no_route": float((~routed & keep).mean() / keep.mean()),
               "missed": int(miss.sum()),
               "missed_no_route": float((miss & ~routed).sum() / max(1, miss.sum()))}  # fmt: skip
        if native is not None:
            row["native_best_clean"] = float(nat_best[keep].mean())
            row["missed_routed_escape_reaches"] = float(
                (miss & routed & nat_best).sum() / max(1, miss.sum()))  # fmt: skip
            row["missed_routed_neither"] = float(
                (miss & routed & ~nat_best).sum() / max(1, miss.sum()))  # fmt: skip
        out["families"]["all" if fam is None else fam] = row
        print(f"{'all' if fam is None else fam}: " + ", ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worlds", help="make the worlds a run needs, into the cache")
    w.add_argument("--split", action="append", required=True)
    w.add_argument("--train-worlds", type=int, required=True)
    w.add_argument("--val-worlds", type=int, default=16)
    w.add_argument("--val-seed", type=int, default=0)
    w.add_argument("--test", action="store_true", help="the test worlds too")
    w.add_argument("--cache", required=True)
    w.add_argument("--jobs", type=int, default=8)
    o = sub.add_parser("ownmean", help="each run's own-mean constant, on its validation pairs")
    o.add_argument("--split", action="append", required=True)
    o.add_argument("--run", action="append", required=True, help="a run dir (history.jsonl, picks)")
    o.add_argument("--cache", required=True)
    o.add_argument("--json")
    s = sub.add_parser("score", help="every arm on a chunk of the test worlds")
    s.add_argument("--split", action="append", required=True)
    s.add_argument("--role", default="test")
    s.add_argument("--scorer", choices=("seek", "native"), required=True)
    s.add_argument("--ticks", type=int, help="seek 1000, native 3000 (default)")
    s.add_argument("--chunk", type=int, required=True)
    s.add_argument("--chunks", type=int, required=True)
    s.add_argument("--pairs", type=int, default=64)
    s.add_argument("--pair-seed", type=int, default=777)
    s.add_argument("--arm", action="append", required=True, metavar="NAME=SPEC")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    r = sub.add_parser("report", help="the pre-registered comparisons on one scorer's chunks")
    r.add_argument("dir")
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--boot-seed", type=int, default=0)
    r.add_argument("--json")
    r.add_argument("--arms-dir", help="write a grl_snam.arms/v1 table per net and seed here")
    r.add_argument("--table-boot", type=int, default=1000)
    r.add_argument("--austin", action="store_true",
                   help="DIR holds b1_power.py score chunks of Austin (each pair its own unit)")  # fmt: skip
    q = sub.add_parser("routes", help="where the reach the best constant leaves is")
    q.add_argument("--seek", required=True)
    q.add_argument("--native")
    q.add_argument("--cache", required=True)
    q.add_argument("--json")
    args = ap.parse_args(argv)
    return {"worlds": worlds_cmd, "ownmean": ownmean_cmd, "score": score_cmd,
            "report": report_cmd, "routes": routes_cmd}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
