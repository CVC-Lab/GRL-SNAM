"""Demo 2c with spills that recur: the team learns where spills come (GRL-SNAM's own code).

Step 2 (:mod:`grl_snam.coph.coverage_series`) found nothing worth carrying from one episode of
demo 2c to the next, because each episode draws its spills afresh: a carried field is the last
episode's hazards, gone. Here the spills recur. Each series has :data:`~coverage_demo.SITE_COUNT`
leak sites on its floor (``coverage_demo.draw_sites``), and each episode's three spills come at
three of them, picked afresh, at new times (``coverage_demo.draw_recurring``).

**What a robot keeps.** Each robot's CoPH route field reads a spill as risk where its sensor saw
it. The runner notes the cells the field held wet (``coverage_demo.wet_cells``), so a spill the
cleaner has since cleaned still counts, and groups them into one place per spill
(``field_sites``). A robot carries those places into its next episode, added to the ones it came
in with (``remember_sites``), and how many spills it found (``expected``).

**What it does with them** (the coverage layer, ``Planner.set_sites``). Until it has found as many
spills as last time:

- the cleaner, while it still has floor of its own to cover, starts each coverage run toward the
  remembered site most overdue a look (watch mode ``pull``, :data:`WATCH`): it covers floor near
  the sites while spills come instead of driving out to look. A site is due a look when the
  cleaner has not seen it dry for :data:`~coverage_demo.WATCH` (20 s) or, past the latest time it
  first saw a remembered site wet (by when spills came, as far as it knows), not since then;
- once its floor is covered, it looks at a due site rather than patrol. Looks taken while it still
  had floor to cover, by driving out to a site, cost the team more coverage time than they saved;
- the avoider covers as it would (:data:`AVOIDER_EARLY` False). Starting its runs at remembered
  sites, so their blocks are done before a spill comes, cost coverage time for no measured gain.

The first full run (2026-12-19) used the older rule, ``after``: no pull, and the avoider's early
runs on. With the true sites (the ``oracle`` arm, 8 series) it made the task 10.7 ± 13.1 s faster
than ``fresh``, and the rule above 13.2 ± 8.7 s (pilot, 2026-12-21). ``--watch after
--avoider-early`` runs the older rule.

CoPH's own router and controller are unchanged, and its learned field is not carried: each episode
starts it fresh. What carries is the coverage layer's memory, read off what CoPH's field learned.

**Arms** (:data:`ARMS`):

- ``fresh``: nothing carried; every episode starts from nothing.
- ``sites``: each episode starts from the sites its episode before remembered. A series' first
  episode is ``fresh``'s.
- ``frozen``: ``sites`` with CoPH's learners frozen (demo 2c's ``coverage_frozen``): its route
  field never fits a spill, so it has nothing to remember. It shows where the memory comes from.
- ``decoy``: each episode starts from what the *next* series' ``sites`` remembered by then: as many
  places, as many spills expected and by when, but another series' leak sites. Against ``sites`` it
  shows what knowing the right places is worth, apart from having places to look at and a number of
  spills to look for. Its first episode is ``fresh``'s, and it needs the ``sites`` arm.
- ``oracle``: told the floor's true sites from the first episode, that three spills come, and
  that they come within the first minute. What remembering can give this layer at most.

**Scenes** (:data:`SCENES`): ``recurring``, the spills above; ``fresh``, demo 2c's own spills,
drawn anywhere each episode, run with ``fresh`` and ``sites`` only, which measures what a memory
of places costs when spills do not come back to them. Both scenes use the same seeds, so their spills come at
the same times.

**Across floors** (``--floors``): episode k of a series runs on the k-th floor given, so
``--floors open island islands rooms aisles`` walks the topology ladder, one episode a floor. The
leak sites are then drawn from the nodes every one of those floors has, so the spills come at the
same places on each, and the sites a robot remembers carry from floor to floor: they are places
on the lattice that all the floors share (:func:`~coverage_demo.carry_in`).

``python -m grl_snam.coph.spill_sites --out runs/sites`` runs both scenes on the open floor. A run
that stops part way resumes. It writes ``out/sites.json``, ``out/SITES.md`` and learning curves
(``out/curves/<scene>_<measure>.svg``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import coverage_demo as C
from . import coverage_series as CS
from .floor import FLOORS

SCENES = ("recurring", "fresh")
#: arm: (demo 2c's arm each episode runs, whether it carries sites, where they come from)
ARMS = {
    "fresh": ("coverage", None),
    "sites": ("coverage", "remembered"),
    "frozen": ("coverage_frozen", "remembered"),
    "decoy": ("coverage", "elsewhere"),
    "oracle": ("coverage", "truth"),
}
#: The arms a run has unless told: ``decoy`` is asked for (it needs two series or more).
DEFAULT_ARMS = ("fresh", "sites", "frozen", "oracle")
#: Where an arm's sites can come from an earlier episode: its own series', or the next one's.
CARRIED = ("remembered", "elsewhere")
#: The arms each scene runs.
SCENE_ARMS = {"recurring": tuple(ARMS), "fresh": ("fresh", "sites")}
SERIES = 8
EPISODES = 5
#: The rule the arms that carry sites follow (``coverage_demo.carry_in``): the cleaner's watch mode
#: (``coverage_demo.WATCH_MODES``) and whether the avoider starts its runs at remembered sites.
WATCH = "pull"
AVOIDER_EARLY = False
#: Series s draws its sites from seed FIRST_SEED + 100 s, and its episode k (from 0) its spills
#: from FIRST_SEED + 100 s + 1 + k: none of demo 2c's or step 2's seeds.
FIRST_SEED = 84000
FLOOR = "open"


def _mean(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else math.nan


def _num(value):
    return math.nan if value is None else float(value)


#: The measures per episode, from its metrics.
MEASURES = {
    "done": lambda m: float(m["outcome"] == "done"),
    "task_time": lambda m: _num(m["end"]) if m["outcome"] == "done" else math.nan,
    "time_to_cover": lambda m: _num(m["time_to_cover"]),
    "time_to_clean": lambda m: _num(m["time_to_clean"]),
    "spill_wait": lambda m: _mean(m["response"]),
    "found_after": lambda m: _mean(m["detection"]),
    "wet": lambda m: float(m["avoider_wet_seconds"]),
    "looks": lambda m: float(m["checks"][0]),
    "distance": lambda m: float(sum(m["path"])),
}
#: What the report shows: (key, label, digits, as a percentage).
SHOWN = (
    ("done", "done", 0, True),
    ("task_time", "task time (s)", 1, False),
    ("spill_wait", "spill wait, appeared to cleaned (s)", 1, False),
    ("found_after", "spill found after (s)", 1, False),
    ("time_to_cover", "time to cover (s)", 1, False),
    ("wet", "avoider on wet floor (s)", 1, False),
    ("looks", "cleaner's site looks", 1, False),
    ("distance", "distance driven, both (m)", 1, False),
)
COLOURS = dict(
    fresh="#6b665e", sites="#c23b22", frozen="#2e8b57", oracle="#2a7fbf", decoy="#b8860b"
)


def plan(series, episodes, first_seed=FIRST_SEED, floor=FLOOR, floors=None, arms=None,
         watch=WATCH, avoider_early=AVOIDER_EARLY):  # fmt: skip
    """Each series' sites seed, its episodes' seeds and each episode's floor: ``floor`` for all,
    or ``floors`` one after another, one episode each (``episodes`` is then their number); the
    arms it runs (``fresh`` among them: the others are measured against it) and the rule the arms
    that carry sites follow."""
    floors = [floor] * episodes if not floors else list(floors)
    arms = list(arms or DEFAULT_ARMS)
    if "fresh" not in arms or set(arms) - set(ARMS):
        raise ValueError(f"arms must be among {', '.join(ARMS)} and include fresh: {arms}")
    if "decoy" in arms and ("sites" not in arms or series < 2):
        raise ValueError("decoy starts from another series' sites: it needs that arm and 2 series")
    if watch not in C.WATCH_MODES:
        raise ValueError(f"no watch mode {watch!r}: {', '.join(C.WATCH_MODES)}")
    return [
        dict(
            site_seed=first_seed + 100 * s,
            seeds=[first_seed + 100 * s + 1 + k for k in range(len(floors))],
            floor=floors[0],
            floors=floors,
            arms=arms,
            watch=watch,
            avoider_early=bool(avoider_early),
        )
        for s in range(series)
    ]


def scene_arms(plans, scene):
    """The arms ``scene`` runs, of those the plans run."""
    arms = plans[0].get("arms", list(DEFAULT_ARMS))
    return tuple(a for a in SCENE_ARMS[scene] if a in arms)


def floor_of(p, k):
    """The floor episode ``k`` (from 0) of series ``p`` runs on."""
    return p.get("floors", [p["floor"]] * (k + 1))[k]


def sites_of(p):
    """Series ``p``'s leak sites: drawn from the nodes all its floors have."""
    from .floor import layout

    floors = list(dict.fromkeys(p.get("floors") or [p["floor"]]))
    shared = [tuple(n) for n in layout(floors[0])["nodes"]]
    for f in floors[1:]:
        have = {tuple(n) for n in layout(f)["nodes"]}
        shared = [n for n in shared if n in have]
    return C.draw_sites(p["site_seed"], shared)


def shared_first(arm):
    """Whether ``arm``'s first episode is ``fresh``'s (it carries nothing in either)."""
    return arm in ("sites", "decoy")


def episode_path(out, scene, s, arm, k, seed):
    """Episode ``k`` (from 0) of ``arm`` in series ``s`` of ``scene``; a shared first episode is
    ``fresh``'s."""
    if k == 0 and shared_first(arm):
        arm = "fresh"
    return Path(out) / scene / f"s{s:02d}" / arm / f"{k + 1:02d}_{seed}.json.gz"


def oracle_state(p, sites, k=0):
    """What ``oracle`` starts episode ``k`` from, for both robots: the true sites, that three
    spills come, and that they come by the end of the spill window (60 s)."""
    window = float(C.SPILL_WINDOW[1])
    robot = dict(sites=[[x, y, 1.0, window] for x, y in sites], expected=C.SPILL_COUNT)
    return dict(floor=floor_of(p, k), robots=[robot, dict(robot)])


def _job(job):
    """One episode: wait while ``pause`` exists, start from what the episode before carried out
    (``previous``'s carry), and run it (:func:`episode`)."""
    out, scene, s, arm, k, p, steps, previous, pause = job
    if pause:
        while Path(pause).exists():
            time.sleep(30)
    state = None
    if ARMS[arm][1] in CARRIED and previous is not None:
        state = json.loads(CS._side(Path(previous), "carry").read_text(encoding="utf-8"))
    return episode(out, scene, s, arm, k, p, steps, state)


def episode(out, scene, s, arm, k, p, steps=C.STEPS, state=None):
    """Run episode ``k`` (from 0) of ``arm`` in series ``s`` of ``scene`` (plan ``p``) and write it
    with its carry and metrics beside it (the metrics last). ``state``: what an arm that carries
    (:data:`CARRIED`) starts from, an earlier episode's carry (None: nothing); ``oracle`` is told
    the true sites."""
    import torch

    torch.set_num_threads(1)
    episode_arm, source = ARMS[arm]
    sites = sites_of(p)
    seed = p["seeds"][k]
    spec = C.specification(seed, steps, floor_of(p, k), sites if scene == "recurring" else None)
    kinds = []
    if source == "truth":
        state, kinds = oracle_state(p, sites, k), ["sites"]
    elif source in CARRIED and state is not None:
        kinds = ["sites"]
    else:
        state = None
    rule = dict(watch=p.get("watch", "after"), avoider_early=p.get("avoider_early", True))
    carry = dict(kinds=kinds, state=state, **rule)
    record = C.execute(spec, episode_arm, C.communication(), carry=carry)
    shown = "fresh" if k == 0 and shared_first(arm) else arm
    record["series"] = dict(scene=scene, series=s, arm=shown, episode=k + 1, sites=sites,
                            floor=floor_of(p, k))  # fmt: skip
    path = episode_path(out, scene, s, arm, k, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    for target, write in (
        (path, lambda q: C._dump_gz(q, record)),
        (CS._side(path, "carry"), lambda q: q.write_text(CS._json(record["carry"]), "utf-8")),
        (CS._side(path, "metrics"), lambda q: q.write_text(CS._json(_summary(record)), "utf-8")),
    ):
        part = target.with_name(target.name + ".part")
        write(part)
        part.replace(target)
    m = record["metrics"]
    return dict(
        scene=scene, series=s, arm=shown, episode=k + 1, seed=seed, outcome=m["outcome"],
        end=m["end"], time_to_cover=m["time_to_cover"], looks=m["checks"][0],
    )  # fmt: skip


def _summary(record):
    """An episode's metrics, with what it carried in and the sites it ends remembering."""
    m = dict(record["metrics"])
    m["carried"] = record["carried"]
    m["series"] = record["series"]
    m["sites_end"] = [len(r["sites"]) for r in record["carry"]["robots"]]
    m["sites_found"] = [r["sites_found"] for r in record["carry"]["robots"]]
    m["expected_end"] = [r["expected"] for r in record["carry"]["robots"]]
    m["true_sites"] = record["series"]["sites"]
    return C._finite(m)


def _keys(plans, scenes):
    for scene in scenes:
        for s, p in enumerate(plans):
            for arm in scene_arms(plans, scene):
                for k in range(len(p["seeds"])):
                    if k == 0 and shared_first(arm):
                        continue
                    yield scene, s, arm, k


def _done(out, plans, key):
    scene, s, arm, k = key
    path = episode_path(out, scene, s, arm, k, plans[s]["seeds"][k])
    return CS._side(path, "metrics").exists()


def _previous(plans, key):
    """The episode ``key`` starts from (``None``: none)."""
    scene, s, arm, k = key
    if ARMS[arm][1] not in CARRIED or k == 0:
        return None
    if ARMS[arm][1] == "elsewhere":  # what the next series' sites arm starts this episode from
        return _previous(plans, (scene, (s + 1) % len(plans), "sites", k))
    before = "fresh" if k == 1 and shared_first(arm) else arm
    return (scene, s, before, k - 1)


def run(out, plans, scenes, steps, workers, pause=None):
    """Every missing episode, each once the one it starts from is done."""
    from concurrent.futures import FIRST_COMPLETED, wait

    from .cli import archive_sources

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    archive_sources(out)
    todo = {key for key in _keys(plans, scenes) if not _done(out, plans, key)}

    def ready(key):
        before = _previous(plans, key)
        return before is None or _done(out, plans, before)

    def priority(key):
        scene, s, arm, k = key
        return (k, scene != "recurring", s, arm)

    running = {}
    with C.worker_pool(workers) as pool:
        while todo or running:
            for key in sorted((k for k in todo if ready(k)), key=priority):
                if len(running) >= workers:
                    break
                scene, s, arm, k = key
                before = _previous(plans, key)
                previous = None
                if before is not None:
                    bs, bss, barm, bk = before
                    previous = str(episode_path(out, bs, bss, barm, bk, plans[bss]["seeds"][bk]))
                job = (str(out), scene, s, arm, k, plans[s], steps, previous, pause)
                running[pool.submit(_job, job)] = key
                todo.discard(key)
            if not running:
                raise RuntimeError(f"episodes with nothing to start from: {sorted(todo)}")
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                running.pop(f)
                print(json.dumps(f.result()), flush=True)


def _load(out, plans, scene):
    """``rows[arm][s][k]``: each episode's metrics (None where it has not run)."""
    rows = {}
    for arm in scene_arms(plans, scene):
        rows[arm] = []
        for s, p in enumerate(plans):
            row = []
            for k, seed in enumerate(p["seeds"]):
                path = CS._side(episode_path(out, scene, s, arm, k, seed), "metrics")
                row.append(json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)
            rows[arm].append(row)
    return rows


def _value(key, m):
    if m is None:
        return math.nan
    v = MEASURES[key](m)
    return math.nan if v is None else float(v)


def summarize(out, plans, scenes):
    """``sites.json`` and ``SITES.md``, and the learning curves, from the episodes under ``out``."""
    from .evaluation import dump

    out = Path(out)
    n = max(len(p["seeds"]) for p in plans)
    result = dict(
        floor=plans[0]["floor"],
        floors=[floor_of(plans[0], k) for k in range(n)],
        series=len(plans),
        episodes=n,
        arms={a: dict(episode_arm=ARMS[a][0], sites=ARMS[a][1]) for a in plans[0]["arms"]},
        watch=plans[0]["watch"],
        avoider_early=plans[0]["avoider_early"],
        seeds=[dict(sites=p["site_seed"], episodes=p["seeds"]) for p in plans],
        scenes={},
    )
    for scene in scenes:
        rows = _load(out, plans, scene)
        r = dict(curves={}, paired={}, pooled={}, left_out={}, outcomes={}, sites_in={})
        for arm, col in rows.items():
            r["curves"][arm] = {
                key: [
                    C.stats([_value(key, col[s][k]) for s in range(len(plans))]) for k in range(n)
                ]
                for key in MEASURES
            }
            r["outcomes"][arm] = [
                {o: sum(1 for row in col if (row[k] or {}).get("outcome") == o) for o in C.OUTCOMES}
                for k in range(n)
            ]
            r["sites_in"][arm] = [
                C.stats(
                    [
                        float(row[k]["carried"]["sites"][C.CLEANER])
                        for row in col
                        if row[k] is not None and row[k]["carried"].get("sites")
                    ]
                )
                for k in range(n)
            ]
            if arm == "fresh":
                continue
            r["paired"][arm] = {
                key: [
                    C.stats(
                        [
                            _value(key, col[s][k]) - _value(key, rows["fresh"][s][k])
                            for s in range(len(plans))
                        ]
                    )
                    for k in range(n)
                ]
                for key in MEASURES
            }
            # A pair with an episode that ran out of time has no task time: count them.
            r["left_out"][arm] = sum(
                1
                for s in range(len(plans))
                for k in range(1, n)
                if not math.isfinite(
                    _value("task_time", col[s][k]) - _value("task_time", rows["fresh"][s][k])
                )
            )
            # Pooled over a series' episodes 2 on: one mean difference per series.
            r["pooled"][arm] = {
                key: C.stats(
                    [
                        _mean(
                            [
                                _value(key, col[s][k]) - _value(key, rows["fresh"][s][k])
                                for k in range(1, n)
                            ]
                        )
                        for s in range(len(plans))
                    ]
                )
                for key in MEASURES
            }
        result["scenes"][scene] = r
    result = C._finite(result)
    dump(out / "sites.json", result)
    (out / "SITES.md").write_text(report(result), encoding="utf-8")
    for scene in result["scenes"]:
        view = dict(
            episodes=n,
            floors=result["floors"],
            curves=result["scenes"][scene]["curves"],
        )
        for key, label, _, pct in SHOWN:
            CS.draw_curve(
                view,
                key,
                f"{label}, {scene} spills",
                pct,
                out / "curves" / f"{scene}_{key}.svg",
                colours=COLOURS,
            )
    return result


def _f(s, digits=1, pct=False):
    return CS._f(s, digits, pct)


def report(result):
    n = result["episodes"]
    lines = [
        "# Demo 2c with spills that recur",
        "",
        f"{result['series']} series of {n} episodes "
        + (
            f"on the {result['floor']} floor"
            if len(set(result.get("floors") or [result["floor"]])) == 1
            else "one per floor, in the order " + ", ".join(result["floors"])
        )
        + ". Each "
        "episode is demo 2c (the coverage layer, coverage messages, CoPH learning on unless "
        "frozen). `recurring`: each series has 4 leak sites and each episode's 3 spills come at 3 "
        "of them. `fresh`: demo 2c's own spills, anywhere. Means ± 95 % t intervals over series.",
        "",
        f"The arms that carry sites follow the rule `{result.get('watch', 'after')}`, with the "
        f"avoider's early runs at sites {'on' if result.get('avoider_early', True) else 'off'} "
        "(spill_sites' docstring).",
        "",
        "| arm | episode arm | sites |",
        "|---|---|---|",
    ]
    for arm, a in result["arms"].items():
        lines.append(f"| {arm} | {a['episode_arm']} | {a['sites'] or 'none'} |")
    for scene, r in result["scenes"].items():
        lines += ["", f"## {scene} spills", ""]
        for key, label, digits, pct in SHOWN:
            lines += [f"### {label[0].upper() + label[1:]}", ""]
            lines.append("| arm | " + " | ".join(str(k + 1) for k in range(n)) + " |")
            lines.append("|---" * (n + 1) + "|")
            for arm, curve in r["curves"].items():
                lines.append(
                    f"| {arm} | " + " | ".join(_f(s, digits, pct) for s in curve[key]) + " |"
                )
            for arm, paired in r["paired"].items():
                lines.append(
                    f"| {arm} - fresh | "
                    + " | ".join(_f(s, digits, pct) for s in paired[key])
                    + " |"
                )
            lines.append("")
        lines += [
            "### Each arm against fresh, over episodes 2 on",
            "",
            "Per series, the mean over its episodes 2 on of arm minus fresh, then the mean ± 95 % "
            "t interval over series (negative times are faster).",
            "",
            "| arm | " + " | ".join(label for _, label, _, _ in SHOWN) + " |",
            "|---" * (len(SHOWN) + 1) + "|",
        ]
        for arm, pooled in r["pooled"].items():
            lines.append(
                f"| {arm} - fresh | "
                + " | ".join(_f(pooled[key], digits, pct) for key, _, digits, pct in SHOWN)
                + " |"
            )
        pairs = (n - 1) * result["series"]
        left = ", ".join(f"{arm} {k}" for arm, k in r.get("left_out", {}).items())
        lines += [
            "",
            f"Task time counts finished episodes only. Of the {pairs} pairs, those with a timeout "
            f"on either side are left out: {left}.",
            "",
            "### Outcomes and sites carried in",
            "",
            "done / touched / wall / timeout per episode, and the sites the cleaner started from.",
            "",
            "| arm | " + " | ".join(str(k + 1) for k in range(n)) + " |",
            "|---" * (n + 1) + "|",
        ]
        for arm, per in r["outcomes"].items():
            cells = []
            for k, o in enumerate(per):
                inn = r["sites_in"][arm][k]
                tail = f", {_f(inn, 1)} sites" if inn and inn.get("n") else ""
                cells.append("/".join(str(o[x]) for x in C.OUTCOMES) + tail)
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor", default=FLOOR, choices=list(FLOORS))
    ap.add_argument(
        "--floors",
        nargs="+",
        choices=list(FLOORS),
        help="one episode per floor, in this order (the topology ladder: open island islands "
        "rooms aisles); --episodes is then their number",
    )
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=list(ARMS),
                    help="the arms to run (fresh among them)")  # fmt: skip
    ap.add_argument("--watch", default=WATCH, choices=list(C.WATCH_MODES),
                    help="the cleaner's watch mode for the arms that carry sites")  # fmt: skip
    ap.add_argument("--avoider-early", action="store_true",
                    help="the avoider starts its runs at remembered sites (the older rule)")  # fmt: skip
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--series", type=int, default=SERIES)
    ap.add_argument("--first-seed", type=int, default=FIRST_SEED)
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--pause-while",
        default=None,
        help="a file whose presence pauses new episodes (another job's quiet window)",
    )
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    plans = plan(args.series, args.episodes, args.first_seed, args.floor, args.floors, args.arms,
                 args.watch, args.avoider_early)  # fmt: skip
    if not args.report_only:
        run(args.out, plans, args.scenes, args.steps, args.workers, args.pause_while)
    return summarize(args.out, plans, args.scenes)


if __name__ == "__main__":
    main()
