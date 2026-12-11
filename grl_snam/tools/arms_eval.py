"""Score policies side by side on paired held-out seeds: the arms of a learning claim.

    python -m grl_snam.tools.arms_eval \\
        --arm trained=run/coef.best.cvcnav \\
        --arm untrained=run/coef.step000000.cvcnav \\
        --arm constant=const:hist=run/history.jsonl \\
        --seeds 20 --out arms.json

A trained policy proves it learned something only against the policies it could be confused
with: the untrained net it started from (a run's step-0 checkpoint) and a constant one (the same
coefficients everywhere, :mod:`grl_snam.learning.arms`). Every arm runs on the same seeds, so
each seed is a matched pair, and the difference that decides is the paired one.

Two task cases, each one unit per seed (``--seed-base`` .. ``+ --seeds``, held out from the
trainers' own draws), the default:

- ``coef``: :func:`grl_snam.tools.coef_eval.evaluate` on the ice-band city, one draw of
  ``--agents`` starts and goals per seed: reach, penetration (clearance below ``-0.5 * rr``),
  mean worst clearance and the final gap to the goal.
- ``scorecard``: :func:`grl_snam.tools.scorecard_eval.episodes`, one city scene per seed, reduced
  to its one-episode scorecard: arrival, success, penetration %, path ratio, time to goal (over
  the arrivers; none when nobody arrived) and stall steps.

Two loss cases (``--cases objective-sdf`` / ``objective-coef``), the trainer's own objective on
its held-out units, so the loss family is tested against the same arms as the task
(:mod:`grl_snam.learning.objective`; every term lower is better):

- ``objective-sdf``: ``grl-snam train``'s terms (loss, goal, col, reg) per held-out pair of
  ``--sdf``, ``--pairs`` pairs drawn with ``--pair-seed`` inside the run's held-out blocks
  (``--split-history``, the run's history, or ``--val-frac``/``--val-seed``/``--val-blocks``).
  The rollout settings (sim frame, physics, objective) are the ``.pt`` arms' ``meta``, or
  ``--meta-from ARM``'s, in which every arm is then scored.
- ``objective-coef``: coef-train's terms (loss, goal, coll) per held-out start of the city on
  ``--grid``, ``--heldout-agents`` drawn with ``--heldout-seed``, ``--horizon`` steps of
  ``--rollout`` (surrogate or bicycle, with the trainer's ``--w-coll`` and window unless given).

    python -m grl_snam.tools.arms_eval --cases objective-sdf --sdf nav_sdf.npz \\
        --split-history run/history.jsonl \\
        --arm trained=run/coef_sdf.best_heldout.pt --arm untrained=run/coef_sdf.step000000.pt \\
        --arm constant=const:hist=run/history.jsonl --out objective.json

Two cases on worlds named by id (``--cases worlds,objective-worlds``; libcvc's generated worlds,
docs/learning-validation.md "Training on generated worlds"), on the worlds of a split's role
(``--worlds SPLIT.json --role test``; a sealed role, or ``--sealed DIGEST``, is opened from
``--sealed-store`` for ``--campaign``, once) and on data worlds (``--data-world BUNDLE``: a city
bundle with its ``nav_sdf.npz``, Austin South, named by its bundle hash):

- ``worlds``: the seek drive (:func:`grl_snam.tools.sdf_eval.seek_drive`, ``--drive-ticks``) per
  pair: reach, clean_reach (reached with no penetration tick), pen (any penetration tick),
  gap_m, min_clear_m, time_to_goal_s (the arrivers').
- ``objective-worlds``: ``grl-snam train``'s objective per pair (loss, goal, col, reg).

Each world gets ``--pairs-per-world`` pairs (a sealed manifest's own, when its entry carries
``payload.pairs``), drawn from ``--pair-seed`` and the world's id, ``--pair-m`` metres apart, in
the checkpoints' sim frame. A unit is ``<short world id>:<k>``, and the case records every
world's id, family, kind and digest (``worlds``); its intervals resample worlds, then pairs.

    python -m grl_snam.tools.arms_eval --cases worlds,objective-worlds \
        --worlds split.json --role test --data-world austin_south \
        --arm trained=run/coef_sdf.best_heldout.pt --arm untrained=run/coef_sdf.step000000.pt \
        --arm constant=const:hist=run/history.jsonl --out worlds.arms.json

A run with several training seeds is one table per seed (``--label``); ``grl-snam learn-report``
takes them all (``--arms`` repeated) and pools the runs.

The output is ``grl_snam.arms/v1`` (:func:`grl_snam.learning.arms.arms_table`): per metric and
arm, the per-seed values, mean, 95% bootstrap CI and the paired difference to the reference arm
(``--reference``, default the first). ``grl-snam learn-report --arms`` reads it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grl_snam.learning import objective
from grl_snam.learning.arms import ArmSpec, arms_table, load_arm_model, parse_arm

#: Per case: each metric's better direction ("up": higher is better), and the ones claimed on.
DIRECTION = {
    "coef": {"reach": "up", "pen": "down", "clear": "up", "gap": "down"},
    "scorecard": {
        "arrival_rate": "up",
        "success_rate": "up",
        "mean_penetration_pct": "down",
        "mean_path_ratio": "down",
        "mean_time_to_goal_s": "down",
        "mean_stall_steps": "down",
        "veh_contacts_per_run": "down",
    },
    "objective-sdf": {t: "down" for t in objective.SDF_TERMS},
    "objective-coef": {t: "down" for t in objective.COEF_TERMS},
    "worlds": {
        "clean_reach": "up",
        "reach": "up",
        "pen": "down",
        "gap_m": "down",
        "min_clear_m": "up",
        "time_to_goal_s": "down",
    },
    "objective-worlds": {t: "down" for t in objective.SDF_TERMS},
}
PRIMARY = {
    "coef": ["reach", "pen"],
    "scorecard": ["arrival_rate", "mean_penetration_pct"],
    "objective-sdf": list(objective.SDF_TERMS),
    "objective-coef": list(objective.COEF_TERMS),
    "worlds": ["clean_reach", "reach"],
    "objective-worlds": list(objective.SDF_TERMS),
}
CASES = tuple(DIRECTION)
#: The cases scored on worlds named by id.
WORLD_CASES = ("worlds", "objective-worlds")
#: The cases run when ``--cases`` is not given: the task metrics.
DEFAULT_CASES = ("coef", "scorecard")
#: Per case: the claim family (``learn-report``'s), and what one unit is.
FAMILY = {
    "coef": "task",
    "scorecard": "task",
    "objective-sdf": "loss",
    "objective-coef": "loss",
    "worlds": "task",
    "objective-worlds": "loss",
}
UNIT = {
    "coef": "seed",
    "scorecard": "seed",
    "objective-sdf": "pair",
    "objective-coef": "start",
    "worlds": "pair",
    "objective-worlds": "pair",
}


def score_coef(models: dict, seeds, *, grid=96, mu=0.18, agents=192, ticks=90) -> dict:
    """``{metric: {arm: {seed: value}}}`` from :func:`coef_eval.evaluate`, one draw per seed."""
    from grl_snam.tools import coef_eval

    field, meta, rand_on, friction = coef_eval.ice_band_world(grid, mu)
    out: dict = {m: {a: {} for a in models} for m in DIRECTION["coef"]}
    for a, model in models.items():
        for s in seeds:
            got = coef_eval.evaluate(
                model, field, meta, rand_on, friction=friction, n=agents, ticks=ticks, seed=s
            )
            for m in DIRECTION["coef"]:
                out[m][a][s] = got[m]
    return out


def score_scorecard(
    models: dict, seeds, *, agents=64, steps=400, grid=96, contact_r=0.0, material=True
) -> dict:
    """``{metric: {arm: {seed: value}}}`` from :func:`scorecard_eval.episodes`, one scene per
    seed, each reduced to its one-episode scorecard."""
    from grl_snam.scorecard import aggregate_nav
    from grl_snam.tools import scorecard_eval

    names = [m for m in DIRECTION["scorecard"] if contact_r > 0 or m != "veh_contacts_per_run"]
    out: dict = {m: {a: {} for a in models} for m in names}
    seeds = list(seeds)
    for a, model in models.items():
        eps = scorecard_eval.episodes(
            model,
            seeds,
            agents=agents,
            steps=steps,
            grid=grid,
            contact_r=contact_r,
            material=material,
        )
        for s, ep in zip(seeds, eps, strict=True):
            card = aggregate_nav([ep]).to_dict()
            for m in names:
                v = card[m]
                # Time to goal is over the arrivers: with none it is undefined, not 0 (the best).
                if m == "mean_time_to_goal_s" and card["arrival_rate"] <= 0.0:
                    v = None
                out[m][a][s] = v
    return out


def _settings(meta: dict) -> dict:
    """What a checkpoint's ``meta`` says the objective-sdf rollout is: physics, sim frame and
    objective (a checkpoint from before the 20 m frame and the task objective has neither)."""
    got = {k: meta[k] for k in ("rr", "d_hat", "dt", "vmax", "horizon", "scale")}
    obj = meta.get("objective") or {}
    got.update({k: obj[k] for k in objective.SDF_OBJECTIVE_KEYS if k in obj})
    got.setdefault("kind", "end-distance")
    return got


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(f"{x:g}" for x in v) + ")"
    return f"{v:g}"


def checkpoint_meta(arms: list[ArmSpec], meta_from: str | None = None) -> dict | None:
    """The ``meta`` that sets the objective-sdf rollout: the ``.pt`` arm ``meta_from``'s (the
    other arms are scored in its frame and objective), else that of the ``.pt`` arms (``grl-snam
    train`` checkpoints carry it), refusing arms trained under different settings. ``None`` when
    no arm has one."""
    import torch

    found = None
    for a in arms:
        if a.kind != "pt" or (meta_from is not None and a.name != meta_from):
            continue
        ck = torch.load(a.spec, map_location="cpu")
        meta = ck.get("meta") if isinstance(ck, dict) else None
        if not meta:
            continue
        if found is None:
            found = (a.name, meta)
        elif _settings(meta) != _settings(found[1]):
            raise ValueError(
                f"arms {found[0]!r} and {a.name!r} were trained with other settings "
                "(--meta-from ARM scores every arm in one arm's)"
            )
    if meta_from is not None and found is None:
        raise ValueError(f"--meta-from {meta_from!r}: no such .pt arm with a meta")
    return None if found is None else found[1]


def score_objective_sdf(
    models: dict,
    *,
    sdf: str,
    meta: dict | None = None,
    split_history: str | None = None,
    val_frac: float | None = None,
    val_seed: int = 0,
    val_blocks: int = 8,
    pairs: int = 1024,
    pair_seed: int = 777,
    notes: dict | None = None,
) -> dict:
    """``{term: {arm: {pair: value}}}``: ``grl-snam train``'s objective per held-out pair."""
    from grl_snam.tools import sdf_eval

    scene = sdf_eval.load_scene(sdf, scale=meta["scale"] if meta else None)
    m = objective.sdf_meta(scene, meta)
    blocks, held = objective.sdf_split(
        split_history, val_frac=val_frac, val_seed=val_seed, val_blocks=val_blocks
    )
    starts, goals = objective.sdf_heldout_pairs(scene, blocks, held, pairs, pair_seed, rr=m["rr"])
    out: dict = {t: {} for t in objective.SDF_TERMS}
    for a, model in models.items():
        for t, per in objective.per_unit(
            objective.sdf_terms(model, scene, starts, goals, **m)
        ).items():
            out[t][a] = per
    if notes is not None:
        notes["objective-sdf"] = [
            f"{pairs} held-out pairs, seed {pair_seed}",
            f"held-out blocks {held} of {blocks}x{blocks}",
            "rollout " + ", ".join(f"{k} {_fmt(v)}" for k, v in m.items()),
            f"sim frame {1.0 / scene.scale:g} m per unit",
        ]
    return out


def score_objective_coef(
    models: dict,
    *,
    grid: int = 96,
    horizon: int = 28,
    agents: int = 200,
    seed: int = 123,
    rollout: str = "surrogate",
    w_coll: float | None = None,
    window: int | None = None,
    notes: dict | None = None,
) -> dict:
    """``{term: {arm: {start: value}}}``: coef-train's objective per held-out start."""
    scene = objective.coef_scene(grid)
    kw = dict(grid=grid, horizon=horizon, n=agents, seed=seed, rollout=rollout, w_coll=w_coll)
    out: dict = {t: {} for t in objective.COEF_TERMS}
    for a, model in models.items():
        got = objective.coef_terms(model, window=window, scene=scene, **kw)
        for t, per in objective.per_unit(got).items():
            out[t][a] = per
    if notes is not None:
        d = objective.COEF_DEFAULTS[rollout]
        notes["objective-coef"] = [
            f"{agents} held-out starts, seed {seed}, grid {grid}",
            f"{rollout} rollout, horizon {horizon}, window {window or d['window']}, "
            f"w_coll {d['w_coll'] if w_coll is None else w_coll:g}",
        ]
    return out


def world_role(kw: dict, log=print):
    """The worlds the world cases score (:class:`grl_snam.worlds.RoleWorlds`, or None): the split's
    role, or a sealed manifest opened from its store; then each ``data_worlds`` bundle."""
    from grl_snam import worlds as W

    split = None
    if kw.get("worlds"):
        split = W.read_splits(kw["worlds"], families=kw.get("families") or (),
                              registry=kw.get("registry") or ())  # fmt: skip
    digest = kw.get("sealed") or (split.sealed_digest(kw.get("role", "test")) if split else "")
    if digest:
        if not (kw.get("sealed_store") and kw.get("campaign")):
            raise ValueError(f"the sealed set {W.short(digest)} opens from its store: "
                             "--sealed-store DIR --campaign NAME")  # fmt: skip
        role = W.open_sealed(split, digest, kw["sealed_store"], kw["campaign"],
                             again=bool(kw.get("again")), role=kw.get("role", "test"))  # fmt: skip
        log(f"opened the sealed set {W.short(digest)} for {kw['campaign']!r}: "
            f"{len(role.worlds)} worlds")  # fmt: skip
    elif split is not None:
        role = split.role(kw.get("role", "test"))
    else:
        role = W.RoleWorlds("", "", "data", [])
    role.worlds = W.sample_worlds(role.worlds, kw.get("max_worlds"), kw.get("pair_seed", 777))
    role.worlds += [W.data_world(b) for b in kw.get("data_worlds") or ()]
    if not role.worlds:
        raise ValueError(
            "the world cases need worlds: --worlds SPLIT.json, --sealed or --data-world"
        )
    return split, role


def score_worlds(models: dict, cases, *, meta: dict | None = None, notes=None, log=print, **kw):
    """``({case: {metric: {arm: {unit: value}}}}, {short id: world record})`` for the world cases
    (``worlds``, ``objective-worlds``): every arm on every pair of every world (see the module
    docstring). ``meta`` (a checkpoint's) gives the sim frame, the physics and the objective;
    without one, ``grl-snam train``'s defaults in the 20 m frame and the task objective."""
    from grl_snam import worlds as W
    from grl_snam.tools import sdf_eval

    split, role = world_role(kw, log)
    scale = float(meta["scale"]) if meta else 1.0 / sdf_eval.SIM_METRES_PER_UNIT
    reach_m = float(kw.get("reach_m", W.REACH_M))
    scenes = W.WorldScenes(
        split, cell_m=kw.get("cell_m", W.CELL_M), metres_per_unit=1.0 / scale,
        rr=objective.SDF_DEFAULTS["robot_radius_world"] * scale, inputs=kw.get("inputs"),
        cache=kw.get("cache"), keep=kw.get("keep", 32), log=log,
    )  # fmt: skip
    first = scenes(role.worlds[0])
    m = objective.sdf_meta(first.scene, meta)
    if not meta:
        m.update(kind="task", carrot_m=36.0, col_margin_m=0.4, col_temp_m=0.4, reach_tol_m=reach_m)
    scenes.rr = m["rr"]
    nsub = int((meta or {}).get("nsub", 3))
    carrot = float(m.get("carrot_m", 36.0)) * scale
    drive = dict(rr=m["rr"], d_hat=m["d_hat"], dt=m["dt"], vmax=m["vmax"], nsub=nsub,
                 ticks=int(kw.get("drive_ticks", 1000)), reach_tol=reach_m * scale, carrot=carrot)  # fmt: skip
    pair_m = kw.get("pair_m", W.PAIR_M)
    n = int(kw.get("pairs_per_world", 64))
    seed = int(kw.get("pair_seed", 777))
    out = {c: {} for c in cases}
    if "worlds" in out:
        out["worlds"] = {k: {a: {} for a in models} for k in DIRECTION["worlds"]}
    if "objective-worlds" in out:
        out["objective-worlds"] = {t: {a: {} for a in models} for t in objective.SDF_TERMS}
    records: dict = {}
    for w in role.worlds:
        ws = scenes(w)
        got = W.payload_pairs(ws, role.payloads.get(w.id))
        starts, goals = got if got is not None else W.world_pairs(
            ws, n, seed, rr=m["rr"], pair_m=pair_m
        )  # fmt: skip
        units = [f"{w.short}{W.UNIT_SEP}{k}" for k in range(len(starts))]
        rec = dict(w.record(), digest=ws.digest, pairs=len(units))
        rec["from"] = "manifest" if got is not None else "drawn"
        records[w.short] = rec
        for a, model in models.items():
            if "worlds" in out:
                with objective.scoring(model):
                    d = sdf_eval.seek_drive(model, ws.scene, starts, goals, **drive)
                per = {
                    "reach": d["reached"].astype(float),
                    "clean_reach": sdf_eval.clean_reach(d).astype(float),
                    "pen": (d["pen_ticks"] > 0).astype(float),
                    "gap_m": d["gap_m"],
                    "min_clear_m": d["min_clear_m"],
                    "time_to_goal_s": [
                        float(t * m["dt"]) if r else None
                        for t, r in zip(d["ticks_to_goal"], d["reached"], strict=True)
                    ],
                }
                for k, v in per.items():
                    out["worlds"][k][a].update(
                        {
                            u: (None if x is None else float(x))
                            for u, x in zip(units, v, strict=True)
                        }
                    )
            if "objective-worlds" in out:
                terms = objective.sdf_terms(model, ws.scene, starts, goals, **m)
                for t in objective.SDF_TERMS:
                    out["objective-worlds"][t][a].update(
                        {u: float(x) for u, x in zip(units, terms[t], strict=True)}
                    )
        log(f"world {w.short} ({w.kind}): {len(units)} pairs scored")
    if notes is not None:
        what = f"split {W.short(role.split)} role {role.role!r}" if role.split else "data worlds"
        if role.sealed:
            what += f", sealed set {W.short(role.sealed)}"
        fams = sorted({r["family"][:12] for r in records.values() if r["family"]})
        common = [
            f"{len(records)} worlds ({what}); families {', '.join(fams) or '-'}",
            f"{n} pairs a world, seed {seed}, {pair_m[0]:g}-{pair_m[1]:g} m apart",
            f"sim frame {1.0 / scale:g} m per unit; grid {scenes.cell_m:g} m",
        ]
        if "worlds" in out:
            notes["worlds"] = common + [f"seek drive {drive['ticks']} ticks, arrival within "
                                        f"{reach_m:g} m"]  # fmt: skip
        if "objective-worlds" in out:
            notes["objective-worlds"] = common + [
                "rollout " + ", ".join(f"{k} {_fmt(v)}" for k, v in m.items())
            ]
    return out, records


def load_models(arms: list[ArmSpec]) -> dict:
    """Each arm's policy; a constant arm takes its input layout from the first policy arm."""
    models: dict = {}
    for a in arms:
        if a.kind != "const":
            models[a.name] = load_arm_model(a)
    like = next(iter(models.values()), None)
    for a in arms:
        if a.kind == "const":
            models[a.name] = load_arm_model(a, like=like)
    return {a.name: models[a.name] for a in arms}


def evaluate_arms(arms: list[ArmSpec], seeds, cases=DEFAULT_CASES, notes=None, **kw) -> dict:
    """``{case: {metric: {arm: {unit: value}}}}`` for every arm on every unit. ``kw`` are the
    cases' settings: ``grid``, ``mu``, ``agents``, ``ticks`` (coef); ``scene_agents``,
    ``scene_steps``, ``scene_grid``, ``contact_r`` (scorecard); ``sdf``, ``split_history``,
    ``val_frac``, ``val_seed``, ``val_blocks``, ``pairs``, ``pair_seed``, ``meta_from``
    (objective-sdf);
    ``grid``, ``horizon``, ``heldout_agents``, ``heldout_seed``, ``rollout``, ``w_coll``,
    ``window`` (objective-coef); ``worlds``, ``role``, ``families``, ``registry``, ``sealed``,
    ``sealed_store``, ``campaign``, ``again``, ``data_worlds``, ``max_worlds``,
    ``pairs_per_world``, ``pair_seed``, ``pair_m``, ``reach_m``, ``drive_ticks``, ``cell_m``,
    ``inputs``, ``cache``, ``keep`` (the world cases, :func:`score_worlds`; ``worlds_out``, a
    dict, receives each world case's world records). ``notes`` (a dict) receives each loss
    case's description."""
    bad = [c for c in cases if c not in CASES]
    if bad:
        raise ValueError(f"unknown case {bad[0]!r} (cases: {', '.join(CASES)})")
    if "objective-sdf" in cases and not kw.get("sdf"):
        raise ValueError("objective-sdf needs sdf= (a nav_sdf.npz)")
    models = load_models(arms)
    seeds = list(seeds)
    values: dict = {}
    world_cases = [c for c in cases if c in WORLD_CASES]
    if world_cases:
        got, records = score_worlds(
            models, world_cases, meta=checkpoint_meta(arms, kw.get("meta_from")), notes=notes,
            **{k: v for k, v in kw.items() if k != "meta_from"},
        )  # fmt: skip
        if kw.get("worlds_out") is not None:
            kw["worlds_out"].update({c: records for c in world_cases})
    for case in cases:
        if case in WORLD_CASES:
            values[case] = got[case]
        elif case == "coef":
            values[case] = score_coef(
                models,
                seeds,
                grid=kw.get("grid", 96),
                mu=kw.get("mu", 0.18),
                agents=kw.get("agents", 192),
                ticks=kw.get("ticks", 90),
            )
        elif case == "scorecard":
            values[case] = score_scorecard(
                models,
                seeds,
                agents=kw.get("scene_agents", 64),
                steps=kw.get("scene_steps", 400),
                grid=kw.get("scene_grid", 96),
                contact_r=kw.get("contact_r", 0.0),
            )
        elif case == "objective-sdf":
            values[case] = score_objective_sdf(
                models,
                sdf=kw["sdf"],
                meta=checkpoint_meta(arms, kw.get("meta_from")),
                split_history=kw.get("split_history"),
                val_frac=kw.get("val_frac"),
                val_seed=kw.get("val_seed", 0),
                val_blocks=kw.get("val_blocks", 8),
                pairs=kw.get("pairs", 1024),
                pair_seed=kw.get("pair_seed", 777),
                notes=notes,
            )
        else:
            values[case] = score_objective_coef(
                models,
                grid=kw.get("grid", 96),
                horizon=kw.get("horizon", 28),
                agents=kw.get("heldout_agents", 200),
                seed=kw.get("heldout_seed", 123),
                rollout=kw.get("rollout", "surrogate"),
                w_coll=kw.get("w_coll"),
                window=kw.get("window"),
                notes=notes,
            )
    return values


def markdown(table: dict) -> str:
    """The table as the A/B harness prints it: mean [CI], and the paired difference."""
    names = [a["name"] for a in table["arms"]]
    lines = []
    for res in table["results"]:
        unit = res.get("unit", "seed")
        where = f" in {len(res['worlds'])} worlds" if res.get("worlds") else ""
        lines += [
            f"\n## {res['case']}  ({res['episodes']} {unit}s{where}, paired; diff to "
            f"{table['reference']})\n",
            "| metric | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for metric, per_arm in res["metrics"].items():
            cells = []
            for a in names:
                e = per_arm.get(a)
                if e is None:
                    cells.append("-")
                    continue
                lo, hi = e["ci95"]
                cell = f"{e['mean']:.3f} [{lo:.3f}, {hi:.3f}]"
                d = e.get("paired_diff")
                if d is not None:
                    dlo, dhi = d["ci95"]
                    sig = "" if dlo <= 0.0 <= dhi else " *"
                    cell += f"<br>diff {d['mean']:+.3f} [{dlo:+.3f}, {dhi:+.3f}]{sig}"
                cells.append(cell)
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines.append(
        "\nmean [95% bootstrap CI]; diff: paired difference to the reference (* = CI excludes 0)"
    )
    if any(res.get("worlds") for res in table["results"]):
        lines.append("on worlds: the CIs resample worlds, then pairs within them")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="grl-snam arms-eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        required=True,
        metavar="NAME=PATH|const:...",
        help="an arm: a .cvcnav, a .pt, or const:alpha,beta,gamma | const:alpha=..,.. | "
        "const:bias | const:hist=history.jsonl (repeatable; the first is the reference)",
    )
    ap.add_argument("--seeds", type=int, default=20, help="paired seeds per task case (20)")
    ap.add_argument("--seed-base", type=int, default=1000, help="the first seed (1000)")
    ap.add_argument(
        "--cases",
        default=",".join(DEFAULT_CASES),
        help=f"comma-separated, of {', '.join(CASES)} ({','.join(DEFAULT_CASES)})",
    )
    ap.add_argument("--label", help="the run this table scores (e.g. its training seed)")
    ap.add_argument("--reference", help="the arm paired differences are taken to (the first)")
    ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples (5000)")
    ap.add_argument("--boot-seed", type=int, default=1, help="the bootstrap's seed (1)")
    ap.add_argument("--out", help="write grl_snam.arms/v1 JSON here")
    g = ap.add_argument_group("coef case (coef_eval's ice-band city)")
    g.add_argument("--grid", type=int, default=96)
    g.add_argument("--mu", type=float, default=0.18, help="the ice band's grip")
    g.add_argument("--agents", type=int, default=192, help="starts and goals per seed")
    g.add_argument("--ticks", type=int, default=90, help="drive ticks per seed")
    g = ap.add_argument_group("scorecard case (scorecard_eval's city scenes)")
    g.add_argument("--scene-agents", type=int, default=64)
    g.add_argument("--scene-steps", type=int, default=400)
    g.add_argument("--scene-grid", type=int, default=96)
    g.add_argument("--contact-r", type=float, default=0.0, help="vehicle contact radius (m)")
    g = ap.add_argument_group("objective-sdf case (grl-snam train's objective, held-out pairs)")
    g.add_argument("--sdf", help="the nav_sdf.npz the run trained on")
    g.add_argument("--split-history", help="the run's history: its held-out blocks")
    g.add_argument("--val-frac", type=float, help="else: the run's --val-frac")
    g.add_argument("--val-seed", type=int, default=0, help="the run's --val-seed (0)")
    g.add_argument("--val-blocks", type=int, default=8, help="the run's --val-blocks (8)")
    g.add_argument("--pairs", type=int, default=1024, help="held-out pairs (1024)")
    g.add_argument("--pair-seed", type=int, default=777, help="their seed (777)")
    g.add_argument(
        "--meta-from",
        help="the .pt arm whose checkpoint meta (sim frame, physics, objective) every arm is "
        "scored in (default: the .pt arms' common meta; differing ones are refused)",
    )
    g = ap.add_argument_group("objective-coef case (coef-train's objective, held-out starts)")
    g.add_argument("--heldout-seed", type=int, default=123, help="held-out starts' seed (123)")
    g.add_argument("--heldout-agents", type=int, default=200, help="held-out starts (200)")
    g.add_argument("--horizon", type=int, default=28, help="rollout steps (28)")
    g.add_argument("--rollout", choices=objective.ROLLOUTS, default="surrogate")
    g.add_argument("--w-coll", type=float, help="collision weight (the trainer's: 6 / 3)")
    g.add_argument("--window", type=int, help="BPTT window (the trainer's: 7 / 6)")
    g = ap.add_argument_group("worlds and objective-worlds cases (worlds named by id)")
    g.add_argument("--worlds", metavar="SPLIT.json", action="append", default=[],
                   help="a split (cvc.world_split/1); repeat it for several (one a family), "
                   "whose roles are scored as one")  # fmt: skip
    g.add_argument("--role", default="test", help="the split's role scored (test)")
    g.add_argument("--family", action="append", default=[], help="a family file (default: "
                   "those beside the split)")  # fmt: skip
    g.add_argument("--registry", action="append", default=[], help="specs of worlds listed by "
                   "id, one a line (default: worlds.jsonl beside the split)")  # fmt: skip
    g.add_argument("--sealed", metavar="DIGEST", help="a sealed manifest's digest (else the "
                   "role's, when it is sealed)")  # fmt: skip
    g.add_argument("--sealed-store", metavar="DIR", help="the sealed store it opens from")
    g.add_argument("--campaign", help="the campaign the open is logged for (once each)")
    g.add_argument("--again", action="store_true", help="open it again for the same campaign")
    g.add_argument("--data-world", action="append", default=[], metavar="BUNDLE",
                   help="a city bundle with its nav_sdf.npz, scored as a data world (repeatable)")  # fmt: skip
    g.add_argument("--max-worlds", type=int, help="score this many of the role's worlds, drawn "
                   "with --pair-seed (default all)")  # fmt: skip
    g.add_argument("--pairs-per-world", type=int, default=64, help="pairs per world (64)")
    g.add_argument("--pair-m", default="300,600", help="start to goal, LO,HI metres (300,600)")
    g.add_argument("--reach-m", type=float, default=15.0, help="arrival within, metres (15)")
    g.add_argument("--drive-ticks", type=int, default=1000, help="seek drive ticks (1000)")
    g.add_argument("--world-cell-m", type=float, default=2.0, help="the grid's spacing, m (2)")
    g.add_argument("--world-input", action="append", default=[], metavar="NAME=PATH",
                   help="a spec's input here (building_library=buildings.glb)")  # fmt: skip
    g.add_argument("--world-cache", help="keep each world's SDF here by its id")
    args = ap.parse_args(argv)

    arms = [parse_arm(a) for a in args.arm]
    if len({a.name for a in arms}) != len(arms):
        ap.error("arm names must differ")
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    bad = [c for c in cases if c not in CASES]
    if bad:
        ap.error(f"unknown cases {bad} (cases: {', '.join(CASES)})")
    if "objective-sdf" in cases and not args.sdf:
        ap.error("objective-sdf needs --sdf")
    if "objective-sdf" in cases and not (args.split_history or args.val_frac):
        ap.error("objective-sdf needs the run's held-out split: --split-history or --val-frac")
    if any(c in WORLD_CASES for c in cases) and not (args.worlds or args.sealed or args.data_world):
        ap.error("the world cases need --worlds SPLIT.json, --sealed DIGEST or --data-world")
    try:
        pair_m = tuple(float(x) for x in args.pair_m.split(","))
        inputs = dict(t.split("=", 1) for t in args.world_input)
    except ValueError:
        ap.error("--pair-m is LO,HI metres; --world-input is NAME=PATH")
    if len(pair_m) != 2:
        ap.error("--pair-m is LO,HI metres")
    seeds = list(range(args.seed_base, args.seed_base + args.seeds))
    notes: dict = {}
    world_records: dict = {}
    values = evaluate_arms(
        arms,
        seeds,
        cases,
        notes=notes,
        grid=args.grid,
        mu=args.mu,
        agents=args.agents,
        ticks=args.ticks,
        scene_agents=args.scene_agents,
        scene_steps=args.scene_steps,
        scene_grid=args.scene_grid,
        contact_r=args.contact_r,
        sdf=args.sdf,
        split_history=args.split_history,
        val_frac=args.val_frac,
        val_seed=args.val_seed,
        val_blocks=args.val_blocks,
        pairs=args.pairs,
        pair_seed=args.pair_seed,
        meta_from=args.meta_from,
        horizon=args.horizon,
        heldout_agents=args.heldout_agents,
        heldout_seed=args.heldout_seed,
        rollout=args.rollout,
        w_coll=args.w_coll,
        window=args.window,
        worlds=args.worlds,
        role=args.role,
        families=args.family,
        registry=args.registry,
        sealed=args.sealed,
        sealed_store=args.sealed_store,
        campaign=args.campaign,
        again=args.again,
        data_worlds=args.data_world,
        max_worlds=args.max_worlds,
        pairs_per_world=args.pairs_per_world,
        pair_m=pair_m,
        reach_m=args.reach_m,
        drive_ticks=args.drive_ticks,
        cell_m=args.world_cell_m,
        inputs=inputs,
        cache=args.world_cache,
        worlds_out=world_records,
    )
    settings = {k: v for k, v in vars(args).items() if k not in ("arm", "out", "label")}
    meta = {"tool": "grl_snam.tools.arms_eval", "settings": settings}
    if args.label:
        meta["label"] = args.label
    table = arms_table(
        values,
        arms,
        reference=args.reference,
        direction={m: d for c in cases for m, d in DIRECTION[c].items()},
        primary={c: PRIMARY[c] for c in cases},
        case_flags={c: notes.get(c, [f"seeds {seeds[0]}..{seeds[-1]}"]) for c in cases},
        family={c: FAMILY[c] for c in cases},
        unit={c: UNIT[c] for c in cases},
        n_boot=args.boot,
        seed=args.boot_seed,
        meta=meta,
        worlds=world_records or None,
    )
    print(markdown(table))
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
