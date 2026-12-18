"""The baselines on demo 2c's topology ladder, reported beside CoPH's arms.

``python -m grl_snam.coph.baselines.ladder --out runs/baselines`` runs the classical planners
(:mod:`.classical`: ``frontier`` and ``auction``) on every floor of the ladder and the ladder's ten
seeds, writing each episode as ``out/<floor>/episodes/<seed>_<arm>.json.gz`` (as
``coverage_ladder`` lays out CoPH's), then ``out/baselines.json`` and ``out/BASELINES.md``. A run
that stops part way resumes. ``--learned DIR ...`` adds trained policies' last evaluations
(:mod:`.mappo`'s ``final.json``) to the report.

The report reads CoPH's arms from the published ladder (``docs/coph-ladder/ladder.json``, or
``--coph``) and measures every arm with ``coverage_ladder.MEASURES`` against the same references,
so a row of each comes from the same arithmetic. CoPH's rows are its published means; the
baselines' are this run's. With ``--coph-episodes DIR`` (a ladder run's own folder, with
``<floor>/episodes``) it also pairs the classical arms with CoPH's by seed: same floor, same
starts, same spills.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .. import coverage_demo as C
from .. import coverage_ladder as L
from .. import coverage_reference as R
from ..floor import FLOORS, LADDER, topology
from . import classical

ARMS = tuple(classical.ARMS)
COPH_ARMS = ("off", "coverage", "coverage_field", "coverage_frozen")
DOCS = Path(__file__).resolve().parents[3] / "docs" / "coph-ladder"
#: Paired comparisons: (label, arm, against), arm minus against, seed by seed.
PAIRS = (
    ("auction - frontier", "auction", "frontier"),
    ("frontier - CoPH off", "frontier", "off"),
    ("auction - CoPH coverage", "auction", "coverage"),
)


def _job(job):
    seed, arm, root, steps, name, pause = job
    while pause and Path(pause).exists():
        time.sleep(30)
    record = classical.episode(seed, arm, name, steps)
    path = Path(root) / "episodes" / f"{seed}_{arm}.json.gz"
    part = path.with_name(path.name + ".part")
    C._dump_gz(part, record)
    part.replace(path)
    return record["metrics"]


def run(out, floors, arms, seeds, steps, workers, pause=None):
    """Every floor's missing episodes."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    jobs = []
    for name in floors:
        root = Path(out) / name
        (root / "episodes").mkdir(parents=True, exist_ok=True)
        jobs += [
            (s, a, str(root), steps, name, pause)
            for s in seeds
            for a in arms
            if not (root / "episodes" / f"{s}_{a}.json.gz").exists()
        ]
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for f in as_completed([pool.submit(_job, j) for j in jobs]):
            m = f.result()
            keys = ("floor", "seed", "arm", "outcome", "end", "time_to_cover")
            print(json.dumps({k: m.get(k) for k in keys}), flush=True)


def references(floors, steps=C.STEPS):
    """Each floor's references: the published ones where the docs have them."""
    path = DOCS / "references.json"
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out = {}
    for name in floors:
        if name not in held:
            held[name] = dict(
                R.references(C.specification(C.SEEDS[0], steps, name)), topology=topology(name)
            )
        out[name] = held[name]
    return out


def _arm(ms, ref):
    """One arm's numbers on one floor, as ``coverage_ladder.summarize`` makes them."""
    return dict(
        n=len(ms),
        stats={k: C.stats([f(m, ref) for m in ms]) for k, f in L.MEASURES.items()},
        outcomes={o: sum(m["outcome"] == o for m in ms) for o in C.OUTCOMES},
        timeouts=dict(
            floor_left=sum(m["outcome"] == "timeout" and m["blocks_left"] > 0 for m in ms),
            spill_left=sum(m["outcome"] == "timeout" and m["spills_left"] > 0 for m in ms),
        ),
        stalled=sum(bool(m["stalled"]) for m in ms),
        stall_reasons={
            w: sum(w in (m.get("stall_reasons") or ()) for m in ms) for w in C.STALL_REASONS
        },
        wall_gap=min((m["wall_gap"] for m in ms if m.get("wall_gap") is not None), default=None),
        spills_unseen=sum(m["spills_unseen"] for m in ms),
        closest=min((m["closest"] for m in ms if m.get("closest") is not None), default=None),
        gave_way=sum(m.get("gave_way", 0) for m in ms),
    )


def _episodes(root):
    from ..evaluation import load

    rows = {}
    for path in sorted((Path(root) / "episodes").glob("*.json.gz")):
        if path.stat().st_size:
            m = load(path)["metrics"]
            rows.setdefault(m["arm"], {})[int(m["seed"])] = m
    return rows


def learned(dirs):
    """Trained policies' last evaluations: {floor: {arm: [metrics, ...]}}, and their configs."""
    out, configs = {}, {}
    for d in dirs or ():
        d = Path(d)
        final = json.loads((d / "final.json").read_text(encoding="utf-8"))
        cfg = final["config"]
        out.setdefault(cfg["floor"], {})[cfg["arm"]] = final["metrics"]
        configs[f"{cfg['floor']}/{cfg['arm']}"] = dict(cfg, decisions=final.get("decisions"))
    return out, configs


def summarize(out, floors, arms, coph=None, coph_episodes=None, learned_dirs=None):
    """``baselines.json`` and ``BASELINES.md`` from the episodes under ``out``."""
    from ..evaluation import dump

    out = Path(out)
    coph = Path(coph) if coph else DOCS / "ladder.json"
    published = json.loads(coph.read_text(encoding="utf-8")) if coph.exists() else {"floors": {}}
    refs = references(floors)
    extra, configs = learned(learned_dirs)
    result = dict(floors={}, speed=R.SPEED, learned=configs, coph_source=str(coph))
    for name in floors:
        root = out / name
        rows = _episodes(root) if (root / "episodes").exists() else {}
        for arm, ms in extra.get(name, {}).items():
            rows[arm] = {int(m["seed"]): m for m in ms}
        ref = refs[name]
        per = {
            a: _arm(list(rows.get(a, {}).values()), ref)
            for a in list(arms) + list(extra.get(name, {}))
        }
        theirs = published["floors"].get(name, {}).get("arms", {})
        coph_rows = _episodes(Path(coph_episodes) / name) if coph_episodes else {}
        paired = {}
        for label, a, b in PAIRS:
            left = rows.get(a)
            right = rows.get(b) if b in rows else coph_rows.get(b)
            if not left or not right:
                continue
            seeds = sorted(set(left) & set(right))
            paired[label] = dict(
                n=len(seeds),
                stats={
                    k: C.stats([f(left[s], ref) - f(right[s], ref) for s in seeds])
                    for k, f in L.MEASURES.items()
                },
            )
        result["floors"][name] = dict(
            shape=FLOORS[name]["shape"],
            topology=ref["topology"],
            references={
                k: dict(
                    makespan=ref[k]["makespan"],
                    seconds=ref[k]["seconds"],
                    covered={t: R.coverage_at(ref[k], float(t)) for t in L.LIMITS},
                )
                for k in R.METHODS
            },
            coph={a: theirs[a] for a in COPH_ARMS if a in theirs},
            arms={a: v for a, v in per.items() if v["n"]},
            paired=paired,
        )
    dump(out / "baselines.json", C._finite(result))
    (out / "BASELINES.md").write_text(report(result), encoding="utf-8")
    return result


def _f(s, digits=1, pct=False):
    return L._f(s, digits, pct)


def report(result):
    v = result["speed"]
    lines = [
        "# Demo 2c's baselines on the topology ladder",
        "",
        "CoPH's arms (published ladder) beside the baselines, on the same floors, starts, spills "
        "and seeds, measured by the same code. Means ± 95 % t intervals over seeds. The references "
        f"cover at {v} m/s and the robots cruise at 0.31 m/s.",
        "",
        "## Coverage, per floor and arm",
        "",
        "| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) "
        "| × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def row(floor, arm, a):
        st = a["stats"]
        return (
            f"| {floor} | {arm} | {a['outcomes']['done']}/{a['n']} | "
            f"{st['time_to_cover']['n']}/{a['n']} | {_f(st['time_to_cover'])} | "
            f"{_f(st['cover_vs_tsp'], 2)} | {_f(st['cover_distance'])} | "
            f"{_f(st['distance_vs_tsp'], 2)} | {_f(st['covered_60'], 0, True)} | "
            f"{_f(st['covered_120'], 0, True)} | {_f(st['task_time'])} | {_f(st['bytes'], 0)} |"
        )

    for floor, f in result["floors"].items():
        for arm, a in f["coph"].items():
            lines.append(row(floor, f"CoPH {arm}", a))
        for arm, a in f["arms"].items():
            lines.append(row(floor, arm, a))
    lines += [
        "",
        "## Failures",
        "",
        "Outcomes as the ladder counts them. Stalled: a robot under 0.05 m/s with work to do for "
        "10 s or more. Closest: the robots' closest approach (m; they touch under 0.6).",
        "",
        "| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled "
        "| spills unseen | gave way | closest (m) | closest to a wall (m) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for floor, f in result["floors"].items():
        for arm, a in f["arms"].items():
            o, to = a["outcomes"], a["timeouts"]
            gap = "-" if a["wall_gap"] is None else f"{a['wall_gap']:.2f}"
            near = "-" if a["closest"] is None else f"{a['closest']:.2f}"
            why = a["stall_reasons"]
            stalls = f"{a['stalled']}" + (
                " (" + ", ".join(f"{L._STALL[w]} {n}" for w, n in why.items() if n) + ")"
                if a["stalled"]
                else ""
            )
            lines.append(
                f"| {floor} | {arm} | {o['done']} | {o['contact']} | {o['wall']} | "
                f"{o['timeout']} ({to['floor_left']} / {to['spill_left']}) | {stalls} | "
                f"{a['spills_unseen']} | {a['gave_way']} | {near} | {gap} |"
            )
    pairs = [
        (fl, label, d) for fl, f in result["floors"].items() for label, d in f["paired"].items()
    ]
    if pairs:
        lines += [
            "",
            "## Paired by seed",
            "",
            "Arm minus arm on the same seeds (negative times are faster). Time and distance pair "
            "only the seeds both covered; task time only those both finished.",
            "",
            "| floor | comparison | seeds | both covered | time to cover (s) | distance (m) "
            "| covered by 60 s (points) | task time (s) | bytes |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for floor, label, d in pairs:
            st = d["stats"]
            lines.append(
                f"| {floor} | {label} | {d['n']} | {st['time_to_cover']['n']} | "
                f"{_f(st['time_to_cover'])} | {_f(st['cover_distance'])} | "
                f"{_f(st['covered_60'], 0, True)} | {_f(st['task_time'])} | {_f(st['bytes'], 0)} |"
            )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floors", nargs="+", default=list(LADDER), choices=list(FLOORS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pause-while", default=None)
    ap.add_argument("--coph", default=None, help="CoPH's ladder.json (default: the docs')")
    ap.add_argument("--coph-episodes", default=None, help="a CoPH ladder run, to pair by seed")
    ap.add_argument("--learned", nargs="*", default=(), help="mappo output folders to include")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.report_only:
        run(
            args.out, args.floors, args.arms, args.seeds, args.steps, args.workers, args.pause_while
        )
    return summarize(args.out, args.floors, args.arms, args.coph, args.coph_episodes, args.learned)


if __name__ == "__main__":
    main()
