"""The hazard demo across episodes: a robot alone keeps what its CoPH learner fitted (GRL-SNAM's own code).

The hazard demo (:mod:`grl_snam.coph.hazard_demo`) is CoPH-Sense's own task: a risk-tolerant scout
and a risk-averse carrier (risk weight 6) cross a network past a fixed Gaussian hazard. Every
episode starts fresh, so the carrier finds the hazard only when it senses it, and with nothing
shared it either drives through (mild, moderate, two mild patches) or turns back late (severe).

Here episodes run one after another and each robot starts from the route field its CoPH learner
ended the episode before with: the cells of fitted risk (value and gradient, 0.2 m apart) its router
prices the lanes by (``TerrainLearner.local_cells``). Nothing passes between the robots (the
runner's ``disabled`` channel), so whatever the carrier does better in a later episode it learned
itself. This is the across-episode learning demo 2c's series could not show
(:mod:`grl_snam.coph.coverage_series`): there spills are drawn afresh each episode, here the hazard
stays put.

What is carried (:data:`MEMORIES`):

- ``fresh``: nothing. The demo is deterministic, so every episode repeats the first.
- ``recent``: CoPH's own route memory as the episode ended, the 256 newest cells. The carried cells
  are the oldest the next episode holds, so its own new evidence evicts them first.
- ``episode``: every cell the learner fitted during the episode (the newest value per cell), and
  the carried cells are kept out of the 256-cell cap's eviction (new evidence at a cell still
  replaces it). CoPH's recency memory forgets a hazard the robot turned back from by the time it
  has driven the detour; this keeps it.

Each runs with the learners on (``full``) and frozen (the vendored ``Learner``'s ``mode="frozen"``:
no field fit, damping fit or replay). A frozen learner's route field is flat, about 0.155 wherever
it has sensed and the unknown risk 0.02 elsewhere, so carried forward it steers the robot off
wherever it drove before, hazard or not. The ``clear`` scene (the same crossing with no hazard) and
``mild`` (cheaper to cross than to avoid) tell that apart from learning the hazard.

The chains (:data:`CHAINS`) repeat each scene :data:`EPISODES` times, and ``ladder`` walks mild,
moderate, severe: what the carrier learned on an easier hazard, carried to a harder one. The
reference (``shared``) is one episode per scene with the scout's field shared, learners on: the
within-episode gain from sharing that CoPH-Sense established.

``python -m grl_snam.coph.hazard_series --out runs/hazard-series`` runs it all (resumes a run that
stopped); it writes ``out/results.json``, ``out/REPORT.md`` and ``out/curves/*.svg``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from . import hazard_demo as H
from .coverage_series import _escape, _ticks

CLEAR = "clear"
#: The control scene first, then the hazard demo's four.
SCENES = (CLEAR, "mild", "moderate", "double_mild", "severe")
EPISODES = 3
LADDER = ("mild", "moderate", "severe")
#: chain: its scenes, one per episode
CHAINS = {**{s: (s,) * EPISODES for s in SCENES}, "ladder": LADDER}
MEMORIES = ("fresh", "recent", "episode")
#: (learner mode, memory) per chain
RUNS = (("full", "fresh"), ("full", "recent"), ("full", "episode"), ("frozen", "episode"))
SEED = 79000  # the hazard demo's seed; the demo is deterministic, other seeds give the same runs
STEPS = 1800
CARRIER = 1  # agent 1, risk weight 6
SHARED = (
    "reciprocal_fixed"  # the reference: the scout's field shared both ways (hazard demo `field`)
)


def specification(scene, steps=STEPS, seed=SEED, stagger=None):
    """The hazard demo's spec for ``scene``; ``clear`` is its crossing with no hazard. ``stagger``
    overrides the carrier's 25 s start delay (the tests' short episodes)."""
    spec = H.specification("mild" if scene == CLEAR else scene, seed, steps)
    if scene == CLEAR:
        spec.update(name=f"hazard_{CLEAR}", scene=CLEAR, patches=[])
    if stagger is not None:
        spec["start_seconds"] = [0.0, float(stagger)]
    return spec


class RouteMemory(H.MODES["field"]):
    """The hazard demo's field learner, started from carried route-field cells.

    ``carried``: cells as :meth:`carry_out` wrote them (``[kx, ky, age, *anchor]``, the age
    relative to the end of the episode they came from, so never positive). ``hold`` keeps carried
    cells out of the 256-cell cap's eviction; ``remember`` keeps every cell fitted this episode for
    :meth:`carry_out`. With neither and nothing carried it is the hazard demo's learner unchanged.
    """

    def __init__(self, *args, carried=None, hold=False, remember=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.hold, self.remember, self.seen, self.carried = (
            bool(hold),
            bool(remember),
            {},
            frozenset(),
        )
        if carried:
            self.local_cells = {
                (int(c[0]), int(c[1])): (float(c[2]), tuple(float(v) for v in c[3:]))
                for c in carried
            }
            self.local_model_anchors = [v[1] for v in self.local_cells.values()]
            if self.hold:
                self.carried = frozenset(self.local_cells)
            self.refresh_terrain()

    def update(self, x):
        if not (self.hold or self.remember):
            return super().update(x)
        saved = {k: self.local_cells[k] for k in self.carried if k in self.local_cells}
        result = super().update(x)
        if self.remember:
            self.seen.update(self.local_cells)
        for k, v in saved.items():
            self.local_cells.setdefault(k, v)  # evicted: put back; replaced in place: keep the new
        self.local_model_anchors = [v[1] for v in self.local_cells.values()]
        self.refresh_terrain()
        return result

    def carry_out(self):
        """The cells the next episode starts from (JSON): every cell fitted this episode with
        ``remember``, else the route memory as it ends."""
        cells = {**self.seen, **self.local_cells} if self.remember else self.local_cells
        return [
            [int(k[0]), int(k[1]), float(t) - float(self.now), *map(float, a)]
            for k, (t, a) in cells.items()
        ]


def episode_path(out, chain, learner, memory, k, scene):
    return Path(out) / "chains" / chain / f"{learner}-{memory}" / f"{k + 1:02d}_{scene}.json.gz"


def shared_path(out, scene):
    return Path(out) / "shared" / f"{scene}.json.gz"


def _side(path, kind):
    return path.with_name(path.name.replace(".json.gz", f".{kind}.json"))


def _episode(spec, channel, learner, memory, carried):
    """Run one episode; the record and each robot's carry out."""
    import torch

    from .cooperative import CommunicationConfig
    from .crossing_demo import configuration
    from .maze_family import NetworkWorld
    from .staggered_demo import execute

    torch.set_num_threads(1)
    net = (
        tuple(map(tuple, spec["network_nodes"])),
        tuple(map(tuple, spec["network_edges"])),
    )
    made = {}

    def factory(cfg, x, goal, agent_id, communication):
        i = int(agent_id)
        made[i] = RouteMemory(
            cfg,
            x,
            goal,
            network=net,
            risk_weight=spec["risk_weights"][i],
            unknown_risk=spec["unknown_risk"],
            agent_id=agent_id,
            communication=communication,
            mode=learner,
            carried=None if carried is None else carried[i],
            hold=memory == "episode",
            remember=memory == "episode",
        )
        return made[i]

    comm = CommunicationConfig(byte_budget=4000000, ttl=300.0, anchors=4)
    record = execute(
        spec,
        channel,
        comm,
        learner_factory=factory,
        world_factory=NetworkWorld,
        config=configuration(spec["steps"]),
    )
    return record, [made[i].carry_out() for i in range(2)]


def _summary(record, **meta):
    agents = record["agents"]
    comp = [a["components"] for a in agents]
    return dict(
        meta,
        success=[bool(a["success"]) for a in agents],
        cost=[float(c["time"] + c["risk"]) for c in comp],
        time=[float(c["time"]) for c in comp],
        risk=[float(c["risk"]) for c in comp],
    )


def _write(path, record, extra, metrics):
    """The record, its carry (if any), and its metrics last: a resumed run counts an episode done by
    its metrics, so they are written once the rest is whole."""
    from .evaluation import dump

    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, record)
    if extra is not None:
        _side(path, "carry").write_text(json.dumps(extra, allow_nan=False), encoding="utf-8")
    _side(path, "metrics").write_text(json.dumps(metrics, allow_nan=False), encoding="utf-8")


def _wait(pause):
    if pause:
        while Path(pause).exists():
            time.sleep(30)


def _chain(job):
    """One chain under one (learner, memory), episode after episode; episodes already written are
    kept and the next starts from the last one's carry."""
    out, chain, learner, memory, steps, stagger, pause, *upto = job
    carried, done = None, []
    for k, scene in enumerate(CHAINS[chain][: upto[0] if upto else None]):
        path = episode_path(out, chain, learner, memory, k, scene)
        if _side(path, "metrics").exists():
            done.append(json.loads(_side(path, "metrics").read_text(encoding="utf-8")))
            carried = json.loads(_side(path, "carry").read_text(encoding="utf-8"))
            continue
        _wait(pause)
        cin = None if memory == "fresh" else carried
        record, carried = _episode(
            specification(scene, steps, stagger=stagger), "disabled", learner, memory, cin
        )
        meta = dict(
            chain=chain,
            learner=learner,
            memory=memory,
            episode=k + 1,
            scene=scene,
            carried_in=None if cin is None else [len(c) for c in cin],
        )
        metrics = _summary(record, **meta)
        _write(path, record, carried, metrics)
        done.append(metrics)
    return done


def chain(out, name, learner, memory, steps=STEPS, stagger=None, pause=None, episodes=None):
    """Run chain ``name`` under one (``learner``, ``memory``) into ``out``, keeping the episodes
    already there, up to ``episodes`` of them (None: all); their metrics."""
    return _chain((str(out), name, learner, memory, steps, stagger, pause, episodes))


def _shared(job):
    out, scene, steps, stagger, pause = job
    path = shared_path(out, scene)
    if _side(path, "metrics").exists():
        return [json.loads(_side(path, "metrics").read_text(encoding="utf-8"))]
    _wait(pause)
    record, _ = _episode(
        specification(scene, steps, stagger=stagger), SHARED, "full", "fresh", None
    )
    metrics = _summary(
        record,
        chain="shared",
        learner="full",
        memory="fresh",
        episode=1,
        scene=scene,
        carried_in=None,
    )
    _write(path, record, None, metrics)
    return [metrics]


def run(out, chains=tuple(CHAINS), steps=STEPS, workers=8, stagger=None, pause=None, runs=RUNS):
    """Every chain under every run in :data:`RUNS`, and the shared reference per scene; then
    :func:`summarize`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = sorted({s for c in chains for s in CHAINS[c]}, key=SCENES.index)
    jobs = [
        (_chain, (str(out), c, lm, mem, steps, stagger, pause)) for c in chains for lm, mem in runs
    ]
    jobs += [(_shared, (str(out), s, steps, stagger, pause)) for s in scenes]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for f in as_completed([pool.submit(fn, job) for fn, job in jobs]):
            for m in f.result():
                print(json.dumps(m), flush=True)
    return summarize(out)


def collect(out):
    """Every episode's metrics under ``out``: ``{chain: {"learner-memory": [per episode]}}`` and
    ``{scene: shared metrics}``."""
    out = Path(out)
    chains, shared = {}, {}
    for p in sorted(out.glob("chains/*/*/*.metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        chains.setdefault(m["chain"], {}).setdefault(f"{m['learner']}-{m['memory']}", []).append(m)
    for runs in chains.values():
        for eps in runs.values():
            eps.sort(key=lambda m: m["episode"])
    for p in sorted(out.glob("shared/*.metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        shared[m["scene"]] = m
    return chains, shared


def summarize(out):
    """Write ``results.json``, ``REPORT.md`` and ``curves/<chain>.svg`` from the episodes under
    ``out``; the results."""
    out = Path(out)
    chains, shared = collect(out)
    result = dict(
        chains=chains,
        shared=shared,
        order=[c for c in CHAINS if c in chains],
        runs=[f"{lm}-{mem}" for lm, mem in RUNS],
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=1, allow_nan=False), encoding="utf-8"
    )
    for chain in result["order"]:
        draw_curve(result, chain, out / "curves" / f"{chain}.svg")
    (out / "REPORT.md").write_text(report(result), encoding="utf-8")
    return result


def _carrier(m, key="cost"):
    return m[key][CARRIER]


def report(result):
    lines = [
        "# The hazard demo across episodes: what a robot alone keeps of its CoPH route field",
        "",
        "The carrier's cost (time + 4 w × exposure, w = 6) per episode, nothing shared between the",
        "robots. Each row is one learner mode and memory; `shared` is one episode with the scout's",
        "field shared (learners on). A chain repeats a scene, or (`ladder`) walks mild, moderate,",
        "severe. The demo is deterministic: each cell is one episode.",
        "",
    ]
    runs = result["runs"]
    for chain in result["order"]:
        scenes = CHAINS[chain]
        lines += [f"## {chain}", "", f"![{chain}](curves/{chain}.svg)", ""]
        head = (
            "| run | "
            + " | ".join(f"{k + 1}: {s}" for k, s in enumerate(scenes))
            + " | carried in |"
        )
        lines += [head, "|---" * (len(scenes) + 2) + "|"]
        for run_ in runs:
            eps = result["chains"][chain].get(run_, [])
            cells = []
            for k in range(len(scenes)):
                m = eps[k] if k < len(eps) else None
                if m is None:
                    cells.append("-")
                    continue
                flag = "" if all(m["success"]) else " (failed)"
                cells.append(
                    f"{_carrier(m):.1f} ({_carrier(m, 'time'):.1f} s, risk {_carrier(m, 'risk'):.1f}){flag}"
                )
            cin = " / ".join(
                "-" if m["carried_in"] is None else str(m["carried_in"][CARRIER]) for m in eps
            )
            lines.append(f"| {run_} | " + " | ".join(cells) + f" | {cin} |")
        ref = [result["shared"].get(s) for s in scenes]
        if any(ref):
            lines.append(
                "| shared (1 episode) | "
                + " | ".join(
                    "-" if m is None else f"{_carrier(m):.1f} ({_carrier(m, 'time'):.1f} s)"
                    for m in ref
                )
                + " | - |"
            )
        lines.append("")
    return "\n".join(lines)


COLOURS = {
    "full-fresh": "#6b665e",
    "full-recent": "#2a7fbf",
    "full-episode": "#c23b22",
    "frozen-episode": "#2e8b57",
}


def draw_curve(result, chain, path):
    """An SVG of the carrier's cost per episode in ``chain``, one line per run; the shared
    reference dashed, per episode's scene."""
    scenes = CHAINS[chain]
    n = len(scenes)
    series = {r: [_carrier(m) for m in result["chains"][chain].get(r, [])] for r in result["runs"]}
    ref = [result["shared"].get(s) for s in scenes]
    ref = [None if m is None else _carrier(m) for m in ref]
    values = [v for pts in series.values() for v in pts] + [v for v in ref if v is not None]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not values:
        Path(path).write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 60" width="560" height="60" '
            f'font-family="sans-serif" font-size="12"><text x="8" y="20">{_escape(chain)}</text>'
            '<text x="8" y="44" fill="#6b665e">no episode has a value yet</text></svg>\n',
            encoding="utf-8",
        )
        return
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    w, h, left, right, top, bottom = 600, 300, 64, 160, 28, 40
    pw, ph = w - left - right, h - top - bottom

    def x(i):
        return left + (pw * i / max(n - 1, 1))

    def y(v):
        return top + ph * (1 - (v - lo) / (hi - lo))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="sans-serif" font-size="12">',
        f'<text x="{left}" y="16" fill="#2f2c28">{_escape(chain)}: the carrier\'s cost per episode</text>',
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
    for i, s in enumerate(scenes):
        tick = str(i + 1) if len(set(scenes)) == 1 else f"{i + 1} {s}"
        parts.append(
            f'<text x="{x(i):.1f}" y="{top + ph + 18}" text-anchor="middle" fill="#6b665e">{_escape(tick)}</text>'
        )
    parts.append(
        f'<text x="{left + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="#6b665e">episode</text>'
    )
    pts = [(x(i), y(v)) for i, v in enumerate(ref) if v is not None]
    if pts:
        parts.append(
            '<polyline fill="none" stroke="#9a9488" stroke-width="1.5" stroke-dasharray="5,4" points="{}"/>'.format(
                " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
            )
        )
    legend = list(series) + (["shared (1 episode)"] if pts else [])
    for j, name in enumerate(series):
        colour = COLOURS.get(name, "#888")
        shift = (j - (len(series) - 1) / 2) * 3
        line = [(x(i) + shift, y(v)) for i, v in enumerate(series[name])]
        if len(line) > 1:
            parts.append(
                '<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
                    colour, " ".join(f"{a:.1f},{b:.1f}" for a, b in line)
                )
            )
        for cx, cy in line:
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{colour}"/>')
    for j, name in enumerate(legend):
        colour = COLOURS.get(name, "#9a9488")
        parts.append(
            f'<text x="{left + pw + 12}" y="{top + 16 * j + 10}" fill="{colour}">{_escape(name)}</text>'
        )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chains", nargs="+", default=list(CHAINS), choices=list(CHAINS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pause", default=None, help="wait before each episode while this file exists")
    ap.add_argument(
        "--summary-only",
        action="store_true",
        help="only rewrite results.json, REPORT.md and curves/",
    )
    args = ap.parse_args(argv)
    if args.summary_only:
        return summarize(args.out)
    return run(args.out, args.chains, args.steps, args.workers, pause=args.pause)


if __name__ == "__main__":
    main()
