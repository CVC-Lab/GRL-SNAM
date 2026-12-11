"""B1: re-score existing arms on many fresh Austin test pairs, to see whether #182's held-out gain
is a real small effect or a null (docs/learning-validation.md §11).

The pairs are drawn in chunks with ``sdf_eval.heldout_pairs``, one chunk per test seed (the same
recipe as ``sdf_arms.py``'s 1024 pairs at seed 777, inside the runs' held-out blocks), so the
chunks are independent replicates of that test and can run in parallel. Two steps:

``score``: one chunk, one scorer, the arms given; writes per-pair arrays (``.npz``).

- ``--scorer seek``: the seek drive (``sdf_arms.austin``), ``--ticks`` or the runs' heldout ticks;
- ``--scorer native``: libcvc's ``sim_world`` (``sdf_arms.austin_native``), 3x those ticks;
- ``--arm NAME=PATH`` (repeatable): a ``coef_sdf`` checkpoint, or ``const:A,B,G`` for a constant
  net (``sdf_arms.constant_coef_mlp``).

``report``: every chunk of a scorer pooled; per arm its level, and per comparison the paired
difference with a 95% bootstrap CI that resamples seeds and pairs, the pair draw shared by the
seeds (they drove the same pairs; ``stats.paired``, as §9.6), and for reach also ``nested``,
which resamples pairs independently within each resampled seed (``stats.paired_nested``). Per
seed: the difference, its CI over pairs, and the pairs where only one arm arrived; per chunk: the
difference one 1024-pair test would have seen; and the seed x pair random-effects model that says
which interval fits (``seed_pair_anova``). A chunk may be split over several files, one per group
of arms. Arm names are ``RUN.KIND.SEED`` (``182.trained.0``), ``untrained.SEED``, or a single
constant's name. ``--pairs-out`` also writes every arm's per-pair reach.

    python experiments/learning_proof/b1_power.py score --sdf nav_sdf.npz --runs runs/retrain \\
        --scorer seek --test-seed 770000 --out b1/seek/770000.npz \\
        --arm untrained.0=runs/retrain/seed0/coef_sdf.step000000.pt --arm best=const:2,0.375,0.0001
    python experiments/learning_proof/b1_power.py report b1/ --json b1.json --pairs-out pairs.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from grl_snam.learning_history import read_history
from grl_snam.tools import sdf_eval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf_arms  # noqa: E402
from stats import level, paired, paired_nested  # noqa: E402

METRICS = ("reached", "pen_ticks", "path_m", "min_clear_m", "time_to_goal_s", "gap_m")
RUNS = ("182", "185d", "185u")


# --------------------------------------------------------------------------- score


def load_arm(spec: str):
    if spec.startswith("const:"):
        a, b, g = (float(x) for x in spec[len("const:") :].split(","))
        return sdf_arms.constant_coef_mlp(a, b, g)
    return sdf_arms.load(spec)


def score(args):
    torch.set_num_threads(1)
    t0 = time.time()
    seeds = sorted(glob.glob(os.path.join(args.runs, "seed*")))
    header = read_history(os.path.join(seeds[0], "history.jsonl"))[0]
    arms = {}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        arms[name] = [load_arm(path)]
    ns = SimpleNamespace(
        sdf=args.sdf, runs=args.runs, test_pairs=args.test_pairs, test_seed=args.test_seed,
        ticks=args.ticks, native_ticks=args.native_ticks, reach_tol=args.reach_tol,
    )  # fmt: skip
    meta = sdf_arms.run_meta(args.runs)
    scene, starts, goals = sdf_arms.austin_pairs(ns, header, meta)
    if args.scorer == "seek":
        units, _ = sdf_arms.austin(arms, ns, header)
        n_ticks = sdf_arms.ticks(ns, header)
    else:
        units = sdf_arms.austin_native(arms, ns, header)
        n_ticks = args.native_ticks or 3 * sdf_arms.ticks(ns, header)
    out = {
        "test_seed": np.int64(args.test_seed),
        "ticks": np.int64(n_ticks),
        "starts": starts.cpu().numpy(),
        "goals": goals.cpu().numpy(),
        "block": sdf_eval.block_ids(starts.cpu().numpy(), scene.region_n, header["val_blocks"]),
    }
    for name, (u,) in units.items():
        for k in METRICS:
            out[f"arm.{name}.{k}"] = np.asarray(u[k], np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"{args.scorer} seed {args.test_seed}: {len(arms)} arms ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- report


def load_scorer(paths):
    """Every chunk of one scorer, pooled in test-seed order: ``{arm: {metric: [P]}}``. A chunk may
    be split over several files (groups of arms on the same test seed); they must hold the same
    pairs."""
    chunks = {}
    for p in paths:
        z = dict(np.load(p))
        c = chunks.setdefault(int(z["test_seed"]), z)
        if c is not z:
            for k in ("starts", "goals", "ticks"):
                if not np.array_equal(c[k], z[k]):
                    raise SystemExit(f"{p}: {k} differs from test seed {int(z['test_seed'])}'s")
            c.update({k: v for k, v in z.items() if k.startswith("arm.")})
    chunks = [chunks[t] for t in sorted(chunks)]
    names = None
    for z in chunks:
        arms = {k.split(".", 1)[1].rsplit(".", 1)[0] for k in z if k.startswith("arm.")}
        if names is not None and arms != names:
            raise SystemExit(f"test seed {int(z['test_seed'])} has other arms than the first")
        names = arms
    units = {
        a: {k: np.concatenate([z[f"arm.{a}.{k}"] for z in chunks]) for k in METRICS}
        for a in sorted(names)
    }
    info = {
        "test_seeds": [int(z["test_seed"]) for z in chunks],
        "chunk_pairs": [int(len(z["starts"])) for z in chunks],
        "ticks": int(chunks[0]["ticks"]),
        "starts": np.concatenate([z["starts"] for z in chunks]),
        "goals": np.concatenate([z["goals"] for z in chunks]),
        "pair_seed": np.concatenate([np.full(len(z["starts"]), z["test_seed"]) for z in chunks]),
    }
    return units, info


def group(units, prefix, metric):
    """``[S, P]``: the arms ``prefix.0..S-1`` (one row each), or ``[1, P]`` for a single arm."""
    if prefix in units:
        return units[prefix][metric][None, :]
    rows, s = [], 0
    while f"{prefix}.{s}" in units:
        rows.append(units[f"{prefix}.{s}"][metric])
        s += 1
    if not rows:
        raise KeyError(prefix)
    return np.stack(rows)


def comparisons_of(units):
    """The B1 comparisons that the scored arms allow: ``label -> (a, b)``."""
    have = {n.rsplit(".", 1)[0] if n.rsplit(".", 1)[-1].isdigit() else n for n in units}
    out = {}
    for r in RUNS:
        if f"{r}.trained" not in have:
            continue
        out[f"{r}: trained - untrained"] = (f"{r}.trained", "untrained")
        out[f"{r}: final - untrained"] = (f"{r}.final", "untrained")
        out[f"{r}: trained - constant_trained"] = (f"{r}.trained", f"{r}.constant_trained")
        out[f"{r}: final - constant_final"] = (f"{r}.final", f"{r}.constant_final")
        for c in ("best", "fixed1", "centre_d"):
            if c in have and not (r == "185u" and c == "centre_d"):
                out[f"{r}: trained - {c}"] = (f"{r}.trained", c)
    for c in ("best", "fixed1", "centre_d"):
        if c in have:
            out[f"{c} - untrained"] = (c, "untrained")
    if {"best", "fixed1"} <= have:
        out["best - fixed1"] = ("best", "fixed1")
    return {k: (a, b) for k, (a, b) in out.items() if a in have and b in have}


def diff(units, a, b, metric, *, n_boot, seed):
    xa, xb = group(units, a, metric), group(units, b, metric)
    valid = ~(np.isnan(xa) | np.isnan(xb))
    if metric in sdf_arms.BOTH_ARRIVED:
        valid = valid & (group(units, a, "reached") > 0) & (group(units, b, "reached") > 0)
    xa, xb = np.nan_to_num(xa), np.nan_to_num(xb)
    r = paired(xa, xb, valid, n_boot=n_boot, seed=seed)
    if metric == "reached":
        n = paired_nested(xa, xb, valid, n_boot=n_boot, seed=seed)
        r["nested"] = {"lo": n["lo"], "hi": n["hi"], "excludes_zero": n["excludes_zero"]}
    return r


def per_seed(units, a, b, *, n_boot, seed):
    """Reach, seed by seed: the difference, its CI over pairs, and the discordant pairs."""
    ra, rb = group(units, a, "reached"), group(units, b, "reached")
    S = max(len(ra), len(rb))
    out = []
    for s in range(S):
        xa, xb = ra[min(s, len(ra) - 1)], rb[min(s, len(rb) - 1)]
        r = paired(xa, xb, n_boot=n_boot, seed=seed)
        out.append(
            {
                "mean": r["mean"],
                "lo": r["lo"],
                "hi": r["hi"],
                "only_a": int(((xa > 0) & (xb == 0)).sum()),
                "only_b": int(((xa == 0) & (xb > 0)).sum()),
            }
        )
    return out


def seed_pair_anova(units, a, b):
    """Reach, ``a - b`` as a two-way random-effects model (seed x pair, one cell each): its
    standard error and normal 95% interval, against the error the nested resampling assumes
    (each seed's pairs independent). ``shared`` is the pair variance's share common to every
    seed; when it is near 1 the seeds' differences fall on the same pairs, so the seeds add
    little and the nested interval is too narrow. None with one seed."""
    d = group(units, a, "reached") - group(units, b, "reached")
    S, P = d.shape
    if S < 2:
        return None
    gm, sm, pm = d.mean(), d.mean(1), d.mean(0)
    ms_seed = P * ((sm - gm) ** 2).sum() / (S - 1)
    ms_pair = S * ((pm - gm) ** 2).sum() / (P - 1)
    ms_int = ((d - sm[:, None] - pm[None, :] + gm) ** 2).sum() / ((S - 1) * (P - 1))
    v_seed = max((ms_seed - ms_int) / P, 0.0)
    v_pair = max((ms_pair - ms_int) / S, 0.0)
    se = float(np.sqrt(v_seed / S + v_pair / P + ms_int / (S * P)))
    se_nested = float(np.sqrt(v_seed / S + (v_pair + ms_int) / (S * P)))
    differ = d != 0
    return {
        "mean": float(gm),
        "se": se,
        "lo": float(gm - 1.96 * se),
        "hi": float(gm + 1.96 * se),
        "se_nested": se_nested,
        "shared": float(v_pair / (v_pair + ms_int)) if v_pair + ms_int > 0 else None,
        "differ_any_seed": int(differ.any(0).sum()),
        "differ_every_seed": int(differ.all(0).sum()),
        "seed_mean_favours_a": int((pm > 0).sum()),
        "seed_mean_favours_b": int((pm < 0).sum()),
    }


def per_chunk(units, a, b, chunk_pairs):
    """Reach difference on each chunk alone: what one 1024-pair test would have said."""
    d = (group(units, a, "reached") - group(units, b, "reached")).mean(0)
    edges = np.cumsum([0, *chunk_pairs])
    return [float(d[lo:hi].mean()) for lo, hi in zip(edges[:-1], edges[1:])]


def report(args):
    t0 = time.time()
    out = {"schema": "grl_snam.b1_power/v1", "args": vars(args), "scorers": {}}
    pairs = {}
    for scorer in args.scorers:
        paths = sorted(glob.glob(os.path.join(args.dir, scorer, "*.npz")))
        if not paths:
            continue
        units, info = load_scorer(paths)
        for k in ("starts", "goals", "pair_seed"):
            if k in pairs and not np.array_equal(pairs[k], info[k]):
                raise SystemExit(f"{scorer}: {k} differs from the other scorer's")
            pairs[k] = info[k]
        pairs.update({f"{scorer}.{a}": u["reached"].astype(np.uint8) for a, u in units.items()})
        P = len(info["starts"])
        sg = np.concatenate([info["starts"], info["goals"]], 1)
        res = {
            "test_seeds": info["test_seeds"],
            "pairs": P,
            "distinct_pairs": int(len(np.unique(sg, axis=0))),
            "ticks": info["ticks"],
            "levels": {},
            "diffs": {},
        }
        prefixes = sorted({n.rsplit(".", 1)[0] if n[-1].isdigit() else n for n in units})
        for p in prefixes:
            x = group(units, p, "reached")
            res["levels"][p] = level(x, n_boot=args.n_boot, seed=args.boot_seed)
            res["levels"][p]["per_seed"] = [float(v) for v in x.mean(1)]
            res["levels"][p]["pen_ticks"] = float(group(units, p, "pen_ticks").mean())
            clean = (x > 0) & (group(units, p, "pen_ticks") == 0)
            res["levels"][p]["clean_reach"] = float(clean.mean())
        for label, (a, b) in comparisons_of(units).items():
            res["diffs"][label] = {
                m: diff(units, a, b, m, n_boot=args.n_boot, seed=args.boot_seed)
                for m in args.metrics
            }
            res["diffs"][label]["per_seed"] = per_seed(
                units, a, b, n_boot=args.n_boot, seed=args.boot_seed
            )
            res["diffs"][label]["per_chunk"] = per_chunk(units, a, b, info["chunk_pairs"])
            res["diffs"][label]["anova"] = seed_pair_anova(units, a, b)
            print(f"{scorer} {label} ({time.time() - t0:.0f}s)", flush=True)
        out["scorers"][scorer] = res
    if "seek" in out["scorers"]:
        g = out["scorers"]["seek"]["diffs"]["182: trained - untrained"]["reached"]
        if g["lo"] > 0:
            verdict = "a real gain"
        elif g["hi"] < 0:
            verdict = "a real loss"
        elif g["hi"] < 0.005:
            verdict = "null: any gain is under +0.5 points"
        else:
            verdict = "inconclusive"
        out["pass"] = {
            "rule": "the #182 seek gain's CI excludes 0, or its upper bound is below +0.5 points",
            "mean": g["mean"],
            "lo": g["lo"],
            "hi": g["hi"],
            "passes": bool(g["excludes_zero"] or g["hi"] < 0.005),
            "verdict": verdict,
        }
    with open(args.json, "w") as f:
        json.dump(out, f, indent=1)
    if args.pairs_out:
        np.savez_compressed(args.pairs_out, **pairs)
    print(f"wrote {args.json} ({time.time() - t0:.0f}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score arms on one chunk of test pairs")
    s.add_argument("--sdf", required=True)
    s.add_argument("--runs", required=True, help="seed*/ runs: the frame, physics and split")
    s.add_argument("--scorer", choices=("seek", "native"), required=True)
    s.add_argument("--test-seed", type=int, required=True)
    s.add_argument("--test-pairs", type=int, default=1024)
    s.add_argument("--ticks", type=int, help="seek-drive ticks (default: the runs' heldout_ticks)")
    s.add_argument("--native-ticks", type=int, help="sim_world ticks (default: 3x the seek's)")
    s.add_argument("--reach-tol", type=float, default=0.05, help="in the npz's units")
    s.add_argument("--arm", action="append", required=True, metavar="NAME=PATH|const:A,B,G")
    s.add_argument("--out", required=True)
    r = sub.add_parser("report", help="pool the chunks and compare the arms")
    r.add_argument("dir", help="holds seek/*.npz and native/*.npz")
    r.add_argument("--json", required=True)
    r.add_argument("--pairs-out", help="also write the pairs and every arm's per-pair reach (.npz)")
    r.add_argument("--scorers", nargs="+", default=["seek", "native"], choices=("seek", "native"))
    r.add_argument("--metrics", nargs="+", default=["reached", "gap_m", "time_to_goal_s"])
    r.add_argument("--n-boot", type=int, default=10000)
    r.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args(argv)
    score(args) if args.cmd == "score" else report(args)


if __name__ == "__main__":
    main()
