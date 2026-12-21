"""Demo 2c's episode series: what a team carries from one episode to the next (GRL-SNAM's own code).

Step 1 (:mod:`grl_snam.coph.coverage_ladder`) starts every episode fresh. Here a series runs
episodes one after another, each starting from what the one before it ended with, to measure
whether a team that carries something forward gets better from episode to episode (Yi Wang,
2026-12-09: progressive learning is "the time scale of information receiving and training
episodes"). Each kind of carried state is switched on alone (:data:`ARMS`), so each is measured
against starting fresh on the same episodes:

- ``controller``: each robot's CoPH learner's policy (the risk and barrier shaping weights) and
  plant damping, as the episode before left them. These are CoPH's only learned parameters that are
  not tied to a place, so they carry within a floor and between floors.
- ``field``: each robot's CoPH route field, the cells of learned risk (value and gradient, 0.2 m
  apart, at most 256) its router prices the lanes by (``TerrainLearner.local_cells``). Each cell
  keeps its age, so fresh evidence replaces carried cells first. A cell is a place on one floor, so
  the field carries only onto the same floor. Spills are drawn afresh each episode, so a carried
  field is the last episode's hazards: this measures what that costs or gains.
- ``prior``: the coverage layer's division of labour (not CoPH's): which robot covered each block
  first in the episode before. Until its own share has nothing left for it, each robot leaves the
  other's share alone, as it leaves a claim (``Planner.set_prior``). Shares are lattice positions,
  so they carry to any floor, less the blocks a floor does not have.

What CoPH itself does not carry, and why these three. CoPH's exports come only from local
measurements and expire (a packet lives 300 s), and its learned field is a window of retained
stages about the robot. Nothing in it is meant to outlive an episode. The policy and damping are
the agent's own parameters, learned from its own transitions, so carrying them keeps to that. The
field is carried as a dated prior that the agent's own new evidence displaces, so it never
outranks a measurement. The division of labour is the coverage layer's, which is GRL-SNAM's.

A series' first episode carries nothing, so every arm shares it (it is run once, as ``fresh``).
Each later episode of an arm starts from the same arm's episode before it; ``fresh`` episodes
carry nothing. Every arm sees the same floors and spills in the same order, so arms pair episode by
episode. Episodes run the ``coverage`` arm of demo 2c (the coverage layer, coverage messages, CoPH
learning on).

``python -m grl_snam.coph.coverage_series --out runs/series --floors rooms --episodes 6`` runs a
series on one floor; ``--floors open island islands rooms aisles`` walks the topology ladder, one
episode per floor. A run that stops part way resumes. It writes ``out/series.json``,
``out/SERIES.md`` and learning curves (``out/curves/*.svg``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import coverage_demo as C
from . import coverage_ladder as L
from .floor import FLOORS

#: arm: the kinds of state it carries (``coverage_demo.CARRY_KINDS``)
ARMS = {
    "fresh": (),
    "controller": ("controller",),
    "field": ("field",),
    "prior": ("prior",),
}
EPISODE_ARM = "coverage"  # demo 2c's arm each episode runs
SERIES = 8
EPISODES = 6
#: Episode k of series s draws its spills from seed FIRST_SEED + 100 s + k: none of demo 2c's own
#: seeds (81000-81009), so the series are held out from everything tuned on those.
FIRST_SEED = 82000
#: The measures per episode: the ladder's, plus how much floor both robots covered and how often the
#: avoider gave way.
MEASURES = dict(
    L.MEASURES,
    overlap=lambda m, ref: float(m["overlap"]),
    gave_way=lambda m, ref: float(m["gave_way"]),
    stalled=lambda m, ref: float(m["stalled"]),
)
#: The measures the report's curves and tables show: (key, label, digits, as a percentage).
SHOWN = (
    ("done", "done", 0, True),
    ("time_to_cover", "time to cover (s)", 1, False),
    ("cover_vs_tsp", "× shortest", 2, False),
    ("covered_60", "covered by 60 s (%)", 0, True),
    ("task_time", "task time (s)", 1, False),
    ("overlap", "covered by both (%)", 0, True),
    ("gave_way", "gave way", 1, False),
)


def plan(floors, episodes, series, first_seed=FIRST_SEED):
    """Each series' episodes, ``[(floor, seed)]`` per series: ``floors`` one after another, or one
    floor ``episodes`` times."""
    floors = list(floors)
    if len(floors) == 1:
        floors = floors * episodes
    return [
        [(floor, first_seed + 100 * s + k) for k, floor in enumerate(floors)] for s in range(series)
    ]


def episode_path(out, s, arm, k, floor, seed):
    """Episode ``k`` (from 0) of arm ``arm`` in series ``s``: a series' first episode is the
    ``fresh`` arm's, whatever the arm."""
    arm = "fresh" if k == 0 else arm
    return Path(out) / f"s{s:02d}" / arm / f"{k + 1:02d}_{floor}_{seed}.json.gz"


def _side(path, kind):
    return path.with_name(path.name.replace(".json.gz", f".{kind}.json"))


def _json(data):
    return json.dumps(data, allow_nan=False)


def _job(job):
    """One episode of a series: wait while ``pause`` exists, start from the previous episode's
    carry (its kinds), run, and write the episode with its metrics and carry beside it."""
    import torch

    out, s, arm, k, floor, seed, steps, previous, pause = job
    if pause:
        while Path(pause).exists():
            time.sleep(30)
    torch.set_num_threads(1)
    state = None
    if previous is not None:
        state = json.loads(_side(Path(previous), "carry").read_text(encoding="utf-8"))
    kinds = ARMS[arm] if k else ()
    spec = C.specification(seed, steps, floor)
    record = C.execute(
        spec, EPISODE_ARM, C.communication(), carry=dict(kinds=list(kinds), state=state)
    )
    record["series"] = dict(series=s, arm=arm if k else "fresh", episode=k + 1, kinds=list(kinds))
    path = episode_path(out, s, arm, k, floor, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Whole files only, and the metrics last: a resumed run counts an episode done by its metrics,
    # so they are written once the record and the carry the next episode starts from are whole.
    for target, write in (
        (path, lambda p: C._dump_gz(p, record)),
        (_side(path, "carry"), lambda p: p.write_text(_json(record["carry"]), encoding="utf-8")),
        (_side(path, "metrics"), lambda p: p.write_text(_json(_summary(record)), encoding="utf-8")),
    ):
        part = target.with_name(target.name + ".part")
        write(part)
        part.replace(target)
    return dict(series=s, arm=arm, episode=k + 1, floor=floor, seed=seed, **_brief(record))


def _summary(record):
    """An episode's metrics, with what it carried in and what it ended with."""
    m = dict(record["metrics"])
    m["carried"] = record["carried"]
    m["series"] = record["series"]
    m["controller_end"] = [
        dict(policy=r["policy"], damping=r["damping"]) for r in record["carry"]["robots"]
    ]
    m["field_cells_end"] = [len(r["cells"]) for r in record["carry"]["robots"]]
    m["shares_end"] = [len(s) for s in record["carry"]["shares"]]
    return C._finite(m)


def _brief(record):
    m = record["metrics"]  # finite already: a missing value is None
    return dict(outcome=m["outcome"], end=m["end"], time_to_cover=m["time_to_cover"])


def run(out, plans, arms, steps, workers, pause=None):
    """Every series' missing episodes. An episode is ready once the one it starts from is done;
    ready episodes go to the pool first episodes first, then the longest chains' next episodes."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from multiprocessing import get_context

    from .cli import archive_sources

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    archive_sources(out)

    def done(s, arm, k):
        floor, seed = plans[s][k]
        return _side(episode_path(out, s, arm, k, floor, seed), "metrics").exists()

    todo = {
        (s, arm, k)
        for s in range(len(plans))
        for arm in arms
        for k in range(len(plans[s]))
        if (k > 0 or arm == "fresh") and not done(s, arm, k)
    }
    if not todo:
        return

    def ready(key):
        s, arm, k = key
        if arm == "fresh" or k == 0:
            return True
        return done(s, arm, k - 1)

    def priority(key):
        s, arm, k = key
        return (k > 0, arm == "fresh", k, s, arm)

    running = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        while todo or running:
            for key in sorted((k for k in todo if ready(k)), key=priority):
                if len(running) >= workers:
                    break
                s, arm, k = key
                floor, seed = plans[s][k]
                previous = None
                if k > 0 and arm != "fresh":
                    pf, ps = plans[s][k - 1]
                    previous = str(episode_path(out, s, arm, k - 1, pf, ps))
                job = (str(out), s, arm, k, floor, seed, steps, previous, pause)
                running[pool.submit(_job, job)] = key
                todo.discard(key)
            if not running:
                raise RuntimeError(f"series episodes with nothing to start from: {sorted(todo)}")
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                running.pop(f)
                print(json.dumps(f.result()), flush=True)


def _load(out, plans, arms):
    """``rows[arm][s][k]``: each episode's metrics (None where it has not run)."""
    rows = {arm: [[None] * len(p) for p in plans] for arm in arms}
    for arm in arms:
        for s, p in enumerate(plans):
            for k, (floor, seed) in enumerate(p):
                path = _side(episode_path(out, s, arm, k, floor, seed), "metrics")
                if path.exists():
                    rows[arm][s][k] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def _value(key, m, refs):
    if m is None:
        return math.nan
    v = MEASURES[key](m, refs[m["floor"]])
    return math.nan if v is None else float(v)


def summarize(out, plans, arms, refs):
    """``series.json`` and ``SERIES.md``, and the learning curves, from the episodes under ``out``."""
    from .evaluation import dump

    out = Path(out)
    rows = _load(out, plans, arms)
    n = max(len(p) for p in plans)
    floors = [plans[0][k][0] for k in range(n)]
    result = dict(
        floors=floors,
        series=len(plans),
        episodes=n,
        arms={a: list(ARMS[a]) for a in arms},
        episode_arm=EPISODE_ARM,
        seeds=[[seed for _, seed in p] for p in plans],
        curves={},
        paired={},
        pooled={},
        outcomes={},
        carried={},
    )
    for arm in arms:
        result["curves"][arm] = {
            key: [
                C.stats([_value(key, rows[arm][s][k], refs) for s in range(len(plans))])
                for k in range(n)
            ]
            for key in MEASURES
        }
        result["outcomes"][arm] = [
            {
                o: sum(1 for s in range(len(plans)) if (rows[arm][s][k] or {}).get("outcome") == o)
                for o in C.OUTCOMES
            }
            for k in range(n)
        ]
        result["carried"][arm] = [_carried(rows[arm], k) for k in range(n)]
        if arm == "fresh" or "fresh" not in rows:
            continue
        result["paired"][arm] = {
            key: [
                C.stats(
                    [
                        _value(key, rows[arm][s][k], refs) - _value(key, rows["fresh"][s][k], refs)
                        for s in range(len(plans))
                    ]
                )
                for k in range(n)
            ]
            for key in MEASURES
        }
        # Pooled over a series' later episodes (2 on): one mean difference per series, so series
        # are the independent units.
        result["pooled"][arm] = {
            key: C.stats(
                [
                    _nanmean(
                        [
                            _value(key, rows[arm][s][k], refs)
                            - _value(key, rows["fresh"][s][k], refs)
                            for k in range(1, n)
                        ]
                    )
                    for s in range(len(plans))
                ]
            )
            for key in MEASURES
        }
    result = C._finite(result)
    dump(out / "series.json", result)
    (out / "SERIES.md").write_text(report(result), encoding="utf-8")
    for key, label, digits, pct in SHOWN:
        draw_curve(result, key, label, pct, out / "curves" / f"{key}.svg")
    return result


def _nanmean(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else math.nan


def _carried(column, k):
    """What episode ``k``'s robots started from, over series: the controller's damping and policy,
    the field cells, and the share sizes carried in, and the damping they ended with."""
    ms = [col[k] for col in column if col[k] is not None]
    if not ms:
        return None
    out = dict(n=len(ms))
    controller = [m["carried"].get("controller") for m in ms if m["carried"].get("controller")]
    if controller:
        out["damping_in"] = C.stats([r["damping"] for c in controller for r in c])
        out["policy_in"] = [
            C.stats([r["policy"][j] for c in controller for r in c]) for j in range(2)
        ]
    cells = [sum(m["carried"]["field_cells"]) for m in ms if m["carried"].get("field_cells")]
    if cells:
        out["field_cells_in"] = C.stats(cells)
    dropped = sum(1 for m in ms if m["carried"].get("field_dropped"))
    if dropped:
        out["field_dropped"] = dropped
    shares = [m["carried"]["shares"] for m in ms if m["carried"].get("shares")]
    if shares:
        out["shares_in"] = [C.stats([s[i] for s in shares]) for i in range(2)]
    out["damping_end"] = C.stats([r["damping"] for m in ms for r in m["controller_end"]])
    out["policy_end"] = [
        C.stats([r["policy"][j] for m in ms for r in m["controller_end"]]) for j in range(2)
    ]
    return out


def _f(s, digits=1, pct=False):
    return L._f(s, digits, pct)


def report(result):
    n = result["episodes"]
    floors = result["floors"]
    same = len(set(floors)) == 1
    where = (
        f"{n} episodes on the {floors[0]} floor"
        if same
        else "one episode per floor, in the order " + ", ".join(floors)
    )
    lines = [
        "# Demo 2c: episode series",
        "",
        f"{result['series']} series of {where}. Each episode is demo 2c's `{result['episode_arm']}` "
        "arm (the coverage layer, coverage messages, CoPH learning on), with its own spills. Each "
        "arm starts each episode from what its episode before ended with, of one kind of state; "
        "`fresh` carries nothing. A series' first episode carries nothing in any arm, so it is "
        "shared. Means ± 95 % t intervals over series.",
        "",
        "| arm | carries |",
        "|---|---|",
    ]
    for arm, kinds in result["arms"].items():
        lines.append(f"| {arm} | {', '.join(kinds) or 'nothing'} |")
    for key, label, digits, pct in SHOWN:
        lines += ["", f"## {label[0].upper() + label[1:]}, episode by episode", ""]
        lines.append(
            "| arm | "
            + " | ".join(f"{k + 1} ({floors[k]})" if not same else f"{k + 1}" for k in range(n))
            + " |"
        )
        lines.append("|---" * (n + 1) + "|")
        for arm, curve in result["curves"].items():
            lines.append(f"| {arm} | " + " | ".join(_f(s, digits, pct) for s in curve[key]) + " |")
        for arm, paired in result["paired"].items():
            lines.append(
                f"| {arm} - fresh | "
                + " | ".join(
                    "-" if k == 0 else _f(s, digits, pct) for k, s in enumerate(paired[key])
                )
                + " |"
            )
    lines += [
        "",
        "## Each arm against fresh, over episodes 2 on",
        "",
        "Per series, the mean over its episodes 2 on of arm minus fresh, then the mean ± 95 % t "
        "interval over series (negative times are faster).",
        "",
        "| arm | " + " | ".join(label for _, label, _, _ in SHOWN) + " |",
        "|---" * (len(SHOWN) + 1) + "|",
    ]
    for arm, pooled in result["pooled"].items():
        lines.append(
            f"| {arm} - fresh | "
            + " | ".join(_f(pooled[key], digits, pct) for key, _, digits, pct in SHOWN)
            + " |"
        )
    lines += [
        "",
        "## Outcomes, episode by episode",
        "",
        "done / touched / wall / timeout, over series.",
        "",
        "| arm | " + " | ".join(str(k + 1) for k in range(n)) + " |",
        "|---" * (n + 1) + "|",
    ]
    for arm, per in result["outcomes"].items():
        lines.append(
            f"| {arm} | " + " | ".join("/".join(str(o[x]) for x in C.OUTCOMES) for o in per) + " |"
        )
    lines += [
        "",
        "## What was carried",
        "",
        "Per episode, what the robots started from (means over series and robots): damping and "
        "the policy's risk and barrier weights, the field cells carried (both robots), and each "
        "robot's carried share (cleaner, avoider; blocks). Damping and policy at the episode's end "
        "show what the learner made of it.",
        "",
        "| arm | episode | damping in | policy in | field cells in | shares in | damping at end "
        "| policy at end |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, per in result["carried"].items():
        for k, c in enumerate(per):
            if not c:
                continue
            policy_in = " / ".join(_f(p, 3) for p in c["policy_in"]) if c.get("policy_in") else "-"
            shares = " / ".join(_f(p, 1) for p in c["shares_in"]) if c.get("shares_in") else "-"
            cells = _f(c["field_cells_in"], 0) if c.get("field_cells_in") else "-"
            if c.get("field_dropped"):
                cells = f"dropped ({c['field_dropped']}: another floor)"
            lines.append(
                f"| {arm} | {k + 1} | {_f(c.get('damping_in'), 3) if c.get('damping_in') else '-'} "
                f"| {policy_in} | {cells} | {shares} | {_f(c['damping_end'], 3)} "
                f"| {' / '.join(_f(p, 3) for p in c['policy_end'])} |"
            )
    return "\n".join(lines) + "\n"


COLOURS = dict(fresh="#6b665e", controller="#2a7fbf", field="#c23b22", prior="#2e8b57")


def draw_curve(result, key, label, pct, path, colours=None):
    """An SVG of measure ``key``'s mean (with its 95 % interval) per episode, one line per arm
    (coloured by ``colours``, arm: colour; :data:`COLOURS` by default)."""
    n = result["episodes"]
    k = 100.0 if pct else 1.0
    series = {}
    for arm, curve in result["curves"].items():
        series[arm] = [
            None if s["mean"] is None else (k * s["mean"], k * (s["ci"] or 0.0)) for s in curve[key]
        ]
    values = [
        m + d * sgn for pts in series.values() for p in pts if p for m, d in [p] for sgn in (-1, 1)
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not values:  # still a chart, so the report's links hold
        Path(path).write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 60" width="560" height="60" '
            f'font-family="sans-serif" font-size="12"><text x="8" y="20">{_escape(label)}</text>'
            '<text x="8" y="44" fill="#6b665e">no episode has a value yet</text></svg>\n',
            encoding="utf-8",
        )
        return
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    w, h, left, right, top, bottom = 560, 300, 64, 120, 28, 40
    pw, ph = w - left - right, h - top - bottom

    def x(i):
        return left + (pw * i / max(n - 1, 1))

    def y(v):
        return top + ph * (1 - (v - lo) / (hi - lo))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="sans-serif" font-size="12">',
        f'<text x="{left}" y="16" fill="#2f2c28">{_escape(label)}</text>',
        f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="#9a9488"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" stroke="#9a9488"/>',
    ]
    for t in _ticks(lo, hi):
        parts.append(
            f'<text x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end" fill="#6b665e">{t:g}</text>'
        )
        parts.append(
            f'<line x1="{left}" y1="{y(t):.1f}" x2="{left + pw}" y2="{y(t):.1f}" stroke="#eee"/>'
        )
    for i in range(n):
        tick = str(i + 1) if len(set(result["floors"])) == 1 else f"{i + 1} {result['floors'][i]}"
        parts.append(
            f'<text x="{x(i):.1f}" y="{top + ph + 18}" text-anchor="middle" fill="#6b665e">'
            f"{_escape(tick)}</text>"
        )
    parts.append(
        f'<text x="{left + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="#6b665e">episode</text>'
    )
    for j, (arm, pts) in enumerate(series.items()):
        colour = (colours or COLOURS).get(arm, "#888")
        shift = (j - (len(series) - 1) / 2) * 4
        line = [(x(i) + shift, y(p[0])) for i, p in enumerate(pts) if p]
        if len(line) > 1:
            parts.append(
                '<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
                    colour, " ".join(f"{a:.1f},{b:.1f}" for a, b in line)
                )
            )
        for i, p in enumerate(pts):
            if not p:
                continue
            cx = x(i) + shift
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y(p[0] - p[1]):.1f}" x2="{cx:.1f}" '
                f'y2="{y(p[0] + p[1]):.1f}" stroke="{colour}" stroke-width="1"/>'
            )
            parts.append(f'<circle cx="{cx:.1f}" cy="{y(p[0]):.1f}" r="3" fill="{colour}"/>')
        parts.append(
            f'<text x="{left + pw + 12}" y="{top + 16 * j + 10}" fill="{colour}">{_escape(arm)}</text>'
        )
    parts.append("</svg>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def _ticks(lo, hi):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / 4))
    for m in (1, 2, 5, 10):
        if span / (m * step) <= 6:
            step *= m
            break
    first = math.ceil(lo / step) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step) + 1)]


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--floors",
        nargs="+",
        default=["rooms"],
        choices=list(FLOORS),
        help="one floor (run --episodes times) or the floors to walk, one episode each",
    )
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--series", type=int, default=SERIES)
    ap.add_argument("--first-seed", type=int, default=FIRST_SEED)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--pause-while",
        default=None,
        help="a file whose presence pauses new episodes (another job's quiet window)",
    )
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    arms = ["fresh"] + [a for a in args.arms if a != "fresh"]
    plans = plan(args.floors, args.episodes, args.series, args.first_seed)
    if not args.report_only:
        run(args.out, plans, arms, args.steps, args.workers, args.pause_while)
    refs = L.references(args.out, sorted(set(args.floors), key=list(FLOORS).index), args.steps)
    return summarize(args.out, plans, arms, refs)


if __name__ == "__main__":
    main()
