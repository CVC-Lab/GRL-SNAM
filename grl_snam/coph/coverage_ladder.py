"""Demo 2c's topology ladder: every floor's episodes against full-knowledge references.

Dr. Bajaj (2026-12-03) asked to see the team's strategies across environments of increasing
complexity, with performance measures that include failure modes and communication cost, and
CoPH's learning against no learning. Yi Wang answered the questions that raised (2026-12-09): the
complexity that matters is "obstacles with different topology"; "optimal" could be a greedy
approach or a travelling-salesman route; and the measures are "full coverage with speed or limited
time with coverage rate". So, per floor of :data:`grl_snam.coph.floor.LADDER`:

- **the floor's shape**: its blocks, holes, doorways and dead ends;
- **the references** (:mod:`grl_snam.coph.coverage_reference`): the greedy and the min-max
  travelling-salesman routes for two robots that know the whole floor, their time to full coverage
  at 0.3 m/s, and the share they cover by 60 and 120 s;
- **per arm**, over seeds: time and distance to full coverage, the same against the
  travelling-salesman route, the share covered by 60 and 120 s, the task time (coverage and every
  spill cleaned), bytes sent;
- **failures**, each episode's outcome (done, robots touched, a wall hit, the horizon with work
  left), with what was left at a timeout, stalls (a robot stuck with work to do for 10 s or more),
  spills the cleaner never knew of, and updates CoPH's gate rejected;
- **learning**: ``coverage`` against ``coverage_frozen`` (CoPH's learners frozen), paired by seed;
- **communication**: ``off``, ``coverage`` and ``coverage_field``, paired by seed.

``python -m grl_snam.coph.coverage_ladder --out runs/ladder`` runs every floor's episodes into
``out/<floor>/`` (laid out as :func:`grl_snam.coph.coverage_demo.main` lays out one floor's), and
writes ``out/ladder.json``, ``out/LADDER.md`` and a drawing of each floor, ``out/floors/<floor>.svg``.
A run that stops part way resumes: finished episodes are kept.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import coverage_demo as C
from . import coverage_reference as R
from .floor import COLS, FLOORS, LADDER, ROWS, layout, topology

ARMS = ("off", "coverage", "coverage_field", "coverage_frozen")
#: The paired comparisons: (label, arm, against): arm minus against, seed by seed.
LEARNING = ("learning on - off", "coverage", "coverage_frozen")
SHARING = (
    ("coverage messages - nothing", "coverage", "off"),
    ("+ field packets - coverage messages", "coverage_field", "coverage"),
)
LIMITS = ("60", "120")
_STALL = {
    "unsafe_connector": "no way on",
    "maze_no_route": "no route",
    "held by the other robot": "held",
    "other": "other",
}  # coverage_demo.COVERAGE_TIMES shown in the report (s)


def _job(job):
    """One episode, after waiting while ``pause`` exists (another job's quiet window)."""
    *episode, pause = job
    if pause:
        while Path(pause).exists():
            time.sleep(30)
    return C.run(tuple(episode))


def run(out, floors, arms, seeds, steps, workers, pause=None):
    """Every floor's missing episodes, all floors in one pool."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .cli import archive_sources
    from .evaluation import dump

    out = Path(out)
    jobs = []
    for floor in floors:
        root = out / floor
        (root / "episodes").mkdir(parents=True, exist_ok=True)
        dump(root / "manifest.json", C.manifest(seeds, steps, arms, floor))
        jobs += [
            (s, a, str(root), steps, None, floor, pause)
            for s in seeds
            for a in arms
            if not (root / "episodes" / f"{s}_{a}.json.gz").exists()
        ]
    archive_sources(out)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(_job, j): j for j in jobs}
        for f in as_completed(futures):
            m = f.result()
            print(
                json.dumps(
                    {
                        k: m.get(k)
                        for k in ("floor", "seed", "arm", "outcome", "end", "time_to_cover")
                    }
                ),
                flush=True,
            )


def references(out, floors, steps):
    """Each floor's references, kept in ``out/references.json`` (the search takes a minute on a
    floor whose bound it cannot meet)."""
    from .evaluation import dump, load

    path = Path(out) / "references.json"
    held = load(path) if path.exists() else {}
    for floor in floors:
        if floor not in held:
            spec = C.specification(C.SEEDS[0], steps, floor)
            held[floor] = dict(R.references(spec), topology=topology(floor))
            dump(path, held)
    return {f: held[f] for f in floors}


def _rows(root):
    from .evaluation import load

    rows = {}
    for path in sorted((Path(root) / "episodes").glob("*.json.gz")):
        if path.stat().st_size:
            m = load(path)["metrics"]
            rows.setdefault(m["arm"], {})[int(m["seed"])] = m
    return rows


def _number(x):
    return math.nan if x is None else float(x)


#: The per-arm measures: (key, how a value is read from an episode's metrics and its references).
MEASURES = {
    "done": lambda m, ref: float(m["outcome"] == "done"),
    "time_to_cover": lambda m, ref: _number(m["time_to_cover"]),
    "cover_vs_tsp": lambda m, ref: _number(m["time_to_cover"]) / ref["tsp"]["seconds"],
    "cover_distance": lambda m, ref: _number(m.get("cover_distance")),
    "distance_vs_tsp": lambda m, ref: _number(m.get("cover_distance")) / ref["tsp"]["makespan"],
    "covered_60": lambda m, ref: _number(m["coverage_at"].get("60")),
    "covered_120": lambda m, ref: _number(m["coverage_at"].get("120")),
    "task_time": lambda m, ref: m["end"] if m["outcome"] == "done" else math.nan,
    "wet": lambda m, ref: float(m["avoider_wet_seconds"]),
    "bytes": lambda m, ref: float(
        m["bytes_coverage"] + m["bytes_field"] + m.get("bytes_give_way", 0)
    ),
}


def summarize(out, floors, arms, refs):
    """``ladder.json`` and ``LADDER.md`` from the episodes under ``out``."""
    from .evaluation import dump

    out = Path(out)
    result = dict(floors={}, speed=R.SPEED)
    for floor in floors:
        root = out / floor
        if not (root / "episodes").exists():
            continue
        C.summarize(root)
        rows = _rows(root)
        ref = refs[floor]
        per = {}
        for arm in arms:
            if arm not in rows:
                continue
            ms = list(rows[arm].values())
            per[arm] = dict(
                n=len(ms),
                stats={k: C.stats([f(m, ref) for m in ms]) for k, f in MEASURES.items()},
                outcomes={o: sum(m["outcome"] == o for m in ms) for o in C.OUTCOMES},
                timeouts=dict(
                    floor_left=sum(m["outcome"] == "timeout" and m["blocks_left"] > 0 for m in ms),
                    spill_left=sum(m["outcome"] == "timeout" and m["spills_left"] > 0 for m in ms),
                ),
                stalled=sum(bool(m["stalled"]) for m in ms),
                stall_reasons={
                    w: sum(w in m.get("stall_reasons", ()) for m in ms) for w in C.STALL_REASONS
                },
                wall_gap=min(
                    (m["wall_gap"] for m in ms if m.get("wall_gap") is not None), default=None
                ),
                spills_unseen=sum(m["spills_unseen"] for m in ms),
                rejected=sum(sum(m["updates_rejected"]) for m in ms),
                judged=sum(sum(m["updates_judged"]) for m in ms),
            )

        def paired(a, b):
            if a not in rows or b not in rows:
                return None
            seeds = sorted(set(rows[a]) & set(rows[b]))
            return dict(
                n=len(seeds),
                stats={
                    k: C.stats([f(rows[a][s], ref) - f(rows[b][s], ref) for s in seeds])
                    for k, f in MEASURES.items()
                },
            )

        result["floors"][floor] = dict(
            shape=FLOORS[floor]["shape"],
            topology=ref["topology"],
            references={
                k: dict(
                    makespan=ref[k]["makespan"],
                    seconds=ref[k]["seconds"],
                    lower_bound=ref[k]["lower_bound"],
                    optimal=ref[k]["optimal"],
                    covered={t: R.coverage_at(ref[k], float(t)) for t in LIMITS},
                )
                for k in R.METHODS
            },
            arms=per,
            learning=paired(LEARNING[1], LEARNING[2]),
            sharing={label: paired(a, b) for label, a, b in SHARING},
        )
        draw(floor, out / "floors" / f"{floor}.svg")
    dump(out / "ladder.json", C._finite(result))
    (out / "LADDER.md").write_text(report(result), encoding="utf-8")
    return result


def _finite(x):
    return x is not None and math.isfinite(x)


def _f(s, digits=1, pct=False):
    """A mean ± its interval; ``ladder.json`` stores a missing value as null."""
    if not s or not s["n"] or not _finite(s["mean"]):
        return "-"
    k = 100.0 if pct else 1.0
    ci = f" ± {k * s['ci']:.{digits}f}" if _finite(s["ci"]) else ""
    return f"{k * s['mean']:.{digits}f}{ci}"


def report(result):
    v = result["speed"]
    lines = [
        "# Demo 2c: the topology ladder",
        "",
        "Two robots on CoPH cover a floor while spills appear, on five floors of growing "
        "topological complexity (Yi Wang, 2026-12-09: obstacles with different topology). "
        "Each is compared with two references that know the whole floor and cover it at "
        f"{v} m/s along the same lanes: a greedy pair, and the shortest pair of routes "
        "(a min-max travelling-salesman problem). The references only cover: they clean no spills "
        "and never meet, so their times are floors under the robots'. Means ± 95 % t intervals "
        "over seeds.",
        "",
        "## The floors and the references",
        "",
        "| floor | shape | blocks | holes | doorways | dead ends | greedy: m (s) | shortest: m (s) "
        "| bound (m) | shortest covers by 60 s / 120 s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for floor, f in result["floors"].items():
        t, g, s = f["topology"], f["references"]["greedy"], f["references"]["tsp"]
        proof = "optimal" if s["optimal"] else f"{s['lower_bound']:.0f}"
        lines.append(
            f"| {floor} | {f['shape']} | {t['floor_blocks']} | {t['holes']} | {t['doorways']} | "
            f"{t['dead_ends']} | {g['makespan']:.0f} ({g['seconds']:.0f}) | "
            f"{s['makespan']:.0f} ({s['seconds']:.0f}) | {proof} | "
            f"{100 * s['covered']['60']:.0f} % / {100 * s['covered']['120']:.0f} % |"
        )
    lines += [
        "",
        "## Coverage, per floor and arm",
        "",
        "Time and distance to full coverage are over the episodes that covered the whole floor "
        "(covered), and task time over those that were done; with one episode there is no "
        'interval. "× shortest" divides by the shortest routes\' (1.0 would match them). Distance '
        "is the longer robot's path when the floor was covered.",
        "",
        "| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) "
        "| × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for floor, f in result["floors"].items():
        for arm, a in f["arms"].items():
            st = a["stats"]
            lines.append(
                f"| {floor} | {arm} | {a['outcomes']['done']}/{a['n']} | "
                f"{st['time_to_cover']['n']}/{a['n']} | {_f(st['time_to_cover'])} | "
                f"{_f(st['cover_vs_tsp'], 2)} | {_f(st['cover_distance'])} | "
                f"{_f(st['distance_vs_tsp'], 2)} | {_f(st['covered_60'], 0, True)} | "
                f"{_f(st['covered_120'], 0, True)} | {_f(st['task_time'])} | {_f(st['bytes'], 0)} |"
            )
    lines += [
        "",
        "## Failures",
        "",
        "Each episode ends one way: done (floor covered, every spill cleaned), robots touched, a "
        "wall hit, or the 300 s horizon with work left (the floor, a spill, or both). Stalled: a "
        f"robot stuck (under {C.STUCK[0]} m/s with work to do) for {C.STUCK[1]:.0f} s or more, "
        "with why at its start: no way on (the router found no clear straight line to its "
        "waypoint), "
        "no route, or held by the other robot. "
        "Spills unseen: spills the cleaner never knew of. Gate: updates CoPH's validation gate "
        "rejected, of those it judged (none are judged with learning off). Closest to a wall: the "
        "nearest any robot's centre came to a wall's drawn surface over the arm's episodes; under "
        f"{C.ROBOT_RADIUS} m the drawn robot overlapped the drawn wall, and at 0.12 m it hits.",
        "",
        "| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled "
        "| spills unseen | gate rejected | closest to a wall (m) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for floor, f in result["floors"].items():
        for arm, a in f["arms"].items():
            o, to = a["outcomes"], a["timeouts"]
            gate = f"{a['rejected']}/{a['judged']}" if a["judged"] else "-"
            gap = "-" if a["wall_gap"] is None else f"{a['wall_gap']:.2f}"
            why = a["stall_reasons"]
            stalls = f"{a['stalled']}" + (
                " (" + ", ".join(f"{_STALL[w]} {n}" for w, n in why.items() if n) + ")"
                if a["stalled"]
                else ""
            )
            lines.append(
                f"| {floor} | {arm} | {o['done']} | {o['contact']} | {o['wall']} | "
                f"{o['timeout']} ({to['floor_left']} / {to['spill_left']}) | {stalls} | "
                f"{a['spills_unseen']} | {gate} | {gap} |"
            )
    comparisons = [("learning", LEARNING[0])] + [("sharing", label) for label, _, _ in SHARING]
    lines += [
        "",
        "## Learning and communication, paired by seed",
        "",
        "Arm minus arm on the same seeds (negative times are faster). Time and distance pair only "
        "the seeds both arms covered (both covered), and task time only those both finished; the "
        "other columns pair every seed. Learning on - off is coverage - coverage_frozen.",
        "",
        "| floor | comparison | seeds | both covered | time to cover (s) | distance (m) "
        "| covered by 60 s (points) | task time (s) | avoider on wet floor (s) | bytes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for floor, f in result["floors"].items():
        for kind, label in comparisons:
            d = f["learning"] if kind == "learning" else f["sharing"][label]
            if not d:
                continue
            st = d["stats"]
            lines.append(
                f"| {floor} | {label} | {d['n']} | {st['time_to_cover']['n']} | "
                f"{_f(st['time_to_cover'])} | "
                f"{_f(st['cover_distance'])} | {_f(st['covered_60'], 0, True)} | "
                f"{_f(st['task_time'])} | {_f(st['wet'])} | {_f(st['bytes'], 0)} |"
            )
    return "\n".join(lines) + "\n"


def draw(floor, path):
    """An SVG of ``floor``: its blocks, lanes, walls and the robots' starts."""
    lay = layout(floor)
    s, pad = 48, 12
    w, h = COLS * s + 2 * pad, ROWS * s + 2 * pad

    def xy(x, y):
        return pad + (x + 0.5) * s, pad + (ROWS - 0.5 - y) * s

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect x="{pad}" y="{pad}" width="{COLS * s}" height="{ROWS * s}" fill="#f4f1ea" '
        'stroke="#9a9488"/>',
    ]
    for c, r in lay["blocked"]:
        x, y = xy(c - 0.5, r + 0.5)
        parts.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="#6b665e"/>')
    nodes = lay["nodes"]
    for i, j in lay["edges"]:
        (x0, y0), (x1, y1) = xy(*nodes[i]), xy(*nodes[j])
        parts.append(
            f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#d6d0c4" stroke-width="1"/>'
        )
    for x0, y0, x1, y1 in lay["walls"]:
        (a, b), (c, d) = xy(x0, y0), xy(x1, y1)
        parts.append(
            f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="#2f2c28" '
            f'stroke-width="{2 * 0.05 * s:.1f}" stroke-linecap="round"/>'
        )
    for (x, y), colour in zip(C.STARTS, ("#2a7fbf", "#d0672a")):
        cx, cy = xy(x, y)
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{0.3 * s:.1f}" fill="{colour}"/>')
    parts.append("</svg>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floors", nargs="+", default=list(LADDER), choices=list(FLOORS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(C.ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--pause-while",
        default=None,
        help="a file whose presence pauses new episodes (another job's quiet window)",
    )
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.report_only:
        run(
            args.out, args.floors, args.arms, args.seeds, args.steps, args.workers, args.pause_while
        )
    refs = references(args.out, args.floors, args.steps)
    return summarize(args.out, args.floors, args.arms, refs)


if __name__ == "__main__":
    main()
