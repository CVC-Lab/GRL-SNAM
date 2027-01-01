"""CoPH-Stagewise's crossing and hazard episodes in 3-D, communication off beside CoPH (demo 2a).

    python -m grl_snam.ariadne coph crossing                  # live, seed 76000, both arms
    python -m grl_snam.ariadne coph hazard --scene severe     # live, none beside field
    python -m grl_snam.ariadne coph crossing --from runs/crossing   # replay a grl-snam coph run
    python -m grl_snam.ariadne coph crossing --headless --steps 200 --log run.npz
    python -m grl_snam.ariadne coph walkthrough --from runs/coph    # the scripted walkthrough
    python -m grl_snam.ariadne coph walkthrough --from runs/coph --offscreen --record coph.mp4
    python -m grl_snam.ariadne coph crossing --from runs/crossing --bake crossing.coph.npz
    python -m grl_snam.ariadne coph crossing --from crossing.coph.npz --tour  # needs no torch

The episodes are the vendored demos' own (``grl_snam.coph``, roadmap §3.2). A live run calls the
runner exactly as ``grl-snam coph`` does, one worker process per arm, and keeps the episodes with
``--out`` in ``grl-snam coph``'s layout. ``--from`` replays such a run's episodes. Either way the
viewer reads the episode through :mod:`grl_snam.coph.feed`'s messages and changes nothing, so its
outcomes are T1's (``tests/test_coph_feed.py``).

The two arms run on the same seed and stand side by side, communication off on the left:
- **the floor:** the surveyed corridors, with the risk field as a heat map (the truth, or one
  agent's own ``r``: the Heat map combo), each agent's three kept stages (the newest brightest) and
  its sensor disc, and a nameplate north of each floor naming its arm;
- **the doors** (crossing): full-width slabs, drawn once an agent of that arm has sensed or been
  told about them;
- **the agents:** round omnidirectional robots (0.30 m in radius) at the point's position,
  heading along its velocity, for display only (CoPH drives a point);
- **packets:** an arc from sender to receiver at delivery, green when the receiver's gate accepted
  the update that took it in, red when not, as wide as its bytes;
- **the panels:** per agent, its status, version, ``pi`` (risk, barrier), damping, accepts and
  rejects with the last reason, payload bytes sent and received, and its energy ledger (work,
  heat, kinetic change, shaping jumps, the balance residual);
- **the learning panels** (:class:`Learning`, on pycvc_gl's ``chart:``, libcvc 3.7.14): for one
  agent, each arm's held-out field loss before and after each update, with the gate's
  threshold, and a chosen statistic (the field against the truth, damping, ``pi``, the plant's
  held-out loss, replay cost). An older pycvc_gl hides them.

The headline labels the claims as the roadmap's §8 has them: what the reference established, with
its own seed counts (green); this run's own number once both arms finish; what the reference has
not established (replay, receiver field fitting, adaptive-rate sharing; amber); and that the
validation gate cannot reject an update at its 0.003 slack, with this run's count (amber).

The panels are docked: the CoPH window and Learning down the right, the Headline above and Agents
below, and the camera frames the floors in the rest (:data:`RIGHT`, :data:`TOP`, :data:`BOTTOM`).
The window opens at 1600x900 unless ``--width`` and ``--height`` say otherwise.

``--tour`` plays the scripted walkthrough of the default arms and seed (:func:`tour_steps`): camera
moves, the play head and the heat map, with a caption per step in the CoPH window, whose Next,
Back and Restart buttons drive it; Playing, or a drag of the position slider, hands the run back.
``walkthrough`` runs the crossing tour, then the hazard tour ('severe'), each in its own process.
A tour replays episodes: those under ``--from`` (``<from>/crossing``, ``<from>/hazard`` for
``walkthrough``), computed there first, headless, when missing. ``--shots DIR`` writes a PNG at
the end of each step, and ``--record PATH`` an mp4 of every frame (ffmpeg on PATH, or
``--ffmpeg``); with ``--offscreen`` the frames step at 30 per simulated second whatever the
machine's speed.

A run file (:mod:`grl_snam.coph.runfile`, ``*.coph.npz``, about 0.7 MB a demo) packs a run so
that it plays back without torch: ``--bake FILE`` writes one from the episodes under ``--from``
(computing them first when missing), and ``--from FILE`` plays it. Reading episodes builds each
arm's world from the vendored demos, which import torch; a run file carries what the viewer
draws instead (each arm's messages, its floor's corridors and true risk field, its nameplate, the
Learning window's series), and an agent's own field is drawn with numpy
(:func:`grl_snam.coph.timeline.risk`). That is how GRL-SNAM's Pages site runs this viewer in a web
page (pages/assemble.py ``--coph``, on libcvc's ariglx-web): the page opens on the walkthrough,
its ``?demo=crossing`` or ``?demo=hazard`` picks the demo (:data:`PAGE_DEMO`; ``{demo}`` in
``--from`` is its name), the tour runs on the page's own frames, and the camera follows the
canvas's size.

``episodes`` (:data:`EPISODES`) plays the hazard demo across episodes
(:mod:`grl_snam.coph.hazard_series`): episode 1 of its 'severe' chain beside episode 2, in which
the carrier starts from the route field its own learner fitted in episode 1. Nothing passes
between the robots in either. Its episodes come from a hazard series' ``--out`` directory
(computed there first when missing); its run file also carries what each robot carried in, which
the heat map's "Agent 1's carried field" draws.

``sites`` (:data:`SITES`) plays demo 2c with spills that recur (:mod:`grl_snam.coph.spill_sites`):
one series' episode 5 twice, on the same spills. On the left the team remembers nothing; on the
right the cleaner starts from the leak sites its own CoPH route field read wet in episodes 1-4,
which the floor rings. Its episodes come from a spill-sites ``--out`` directory, computed there
when missing from the sites the published run carried into that episode (:data:`SITES_CARRY`).

Headless (``--headless``), the run goes to its end with nothing drawn; ``--log run.npz`` writes the
cars template's log shape (``pycvc_gl.cars.CarsLog``) plus the ledger columns
(:func:`grl_snam.coph.timeline.log_arrays`). The exit code is 0, 1 when a run failed, and 3 when
fewer agents arrived than ``--min-goals``.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from grl_snam.ariadne import _host
from grl_snam.coph import feed, runfile
from grl_snam.coph.timeline import (
    CFG,
    Floor,
    Timeline,
    comparison,
    config_values,
    learning,
    log_arrays,
    use_config,
)

TITLES = {
    "crossing": "Crossing traverses: what one agent has seen saves the other's route",
    "hazard": "Hazard: a shared graded field, priced by each agent's own risk weight",
    "coverage": "Coverage with spills: two robots clean a floor; the cleaner mops spills, the "
    "avoider keeps off wet floor",
    "episodes": "Hazard across episodes: the carrier, alone, starts episode 2 from the route field "
    "its own CoPH learner fitted in episode 1",
    "sites": "Spills that recur: episode 5 of a series, with and without the leak sites the "
    "cleaner learned in episodes 1-4",
}
#: What the reference establishes (roadmap §1 and §8), with its own seed counts: CoPH-Sense's
#: CROSSING_DEMO.md and HAZARD_DEMO.md, reproduced here on 2026-11-09 to 0.1.
REFERENCE = {
    "crossing": "Established by the reference (CoPH-Sense c1f1ff3, its own runs: 2 seeds x 4 arms, "
    "16/16 goals, no wall hit): sharing what each agent senses saves the team 27.1 m of detour, "
    "on both seeds (28.0 m predicted in advance). The agents are points to each other, so their "
    "robots may overlap.",
    "hazard": "Established by the reference (CoPH-Sense c1f1ff3, its own runs: 1 seed x 4 scenes x "
    "8 arms, 64/64 goals): with the scout's field shared, the carrier's worst-case excess cost is "
    "4.6, against 68.1 with no communication ('severe': 0.0 against 68.1).",
    "coverage": "",  # the reference has no coverage demo: MEASURED says what is measured here
    "episodes": "",  # the reference starts every episode fresh: MEASURED says what is measured
    "sites": "",  # nor has it a coverage demo: MEASURED says what is measured here
}
#: Demo 2c is GRL-SNAM's own: what its paired seeds measured (coverage_demo, `grl-snam coph
#: coverage`), in place of a reference result.
#: 10 paired seeds x 6 arms, 2026-12-08, with the robots avoiding each other and a patrol goal
#: reached when its block is swept (docs/coph-guide.md, "What it measured").
MEASURED = {
    "coverage": "Measured here (GRL-SNAM's own, 10 paired seeds, all 60 episodes done in 300 s, "
    "no contact): above CoPH the task took 150 s with communication off, 114 s with shared "
    "coverage (covered 60 s sooner) and 118 s with CoPH's spill field too (spills found 12 s "
    "sooner, the task no sooner); with coverage in V_task, 152, 117 and 107 s.",
    # grl_snam.coph.hazard_series' full run, 2026-12-19 (docs/coph-hazard-series/)
    "episodes": "Measured here (GRL-SNAM's hazard_series, 2026-12-19; the reference starts every "
    "episode fresh, and the demo is deterministic): the robots share nothing, and on 'severe' "
    "the carrier's cost falls from 151.9 in episode 1 to 82.8 in episodes 2 and 3, "
    "the level the scout's shared field gives it within one episode (83.8); on 'moderate', 108.3 "
    "to 82.0. With no hazard it keeps the direct route (54.0). What is carried is every cell "
    "its learner fitted: CoPH's own 256-cell memory forgets the hazard on the detour, and "
    "carried as it is leaves the carrier at 151.9.",
    # grl_snam.coph.spill_sites' open-floor run, 2026-12-21 (docs/coph-spill-sites/open/)
    "sites": "Measured here (GRL-SNAM's spill_sites, 24 series of 5 episodes on the open floor, "
    "2026-12-21; the reference starts every episode fresh): from episode 2 on, a team whose "
    "cleaner starts from the sites it learned finishes 7.7 ± 5.3 s sooner than one that remembers "
    "nothing, and by episode 4 as fast as one told the true sites. Given another series' sites it "
    "shows no gain (0.0 ± 4.3 s), and none with CoPH's learning frozen, when it remembers no site "
    "(-0.5 ± 7.9 s). In episode 5 alone it was "
    "sooner in 12 series, within 0.5 s in 9 and slower in 3 (by 9-58 s). This series, 23, is one "
    "of the clearest: 46.1 s sooner, the second most of the 24.",
}
#: Demo 2c's gate, over its 60 episodes: it rejects some updates, unlike demo 2a's.
COVERAGE_GATE = "its 60 measured episodes rejected 1-4 % of updates an arm, demo 2a's none"
#: What the reference has not established (roadmap §1, "Not established"), and how each piece runs
#: here. Adaptive-rate sharing is in the vendored code (cooperative.rate_probability) but neither
#: demo calls it: staggered_demo exports on each sender's fixed 8-step (0.96 s) cadence.
UNESTABLISHED = {
    "crossing": "Not established by the reference: any gain from replay (it runs in both arms "
    "here), from the receiver's field fitting (it runs in the CoPH arm), or from adaptive-rate "
    "sharing (not exercised: the arms export every 0.96 s).",
    "hazard": "Not established by the reference: any gain from replay (it runs in both arms "
    "here), from the receiver's field fitting (it runs in the CoPH arm, and the arm without it "
    "ties the shared field at 4.6, as raw readings do at more bytes), or from adaptive-rate "
    "sharing (not exercised: the arms export every 0.96 s).",
    "coverage": "Not from the reference: CoPH-Sense has no coverage or spill demo. The coverage "
    "planner, the claims and the spill registry are GRL-SNAM's, above CoPH (or, in the V_task "
    "arms, CoPH's goal re-set each step); CoPH's learner, router, packets and gate are the "
    "vendored ones. As in demo 2a, no gain from replay, from the receiver's field fitting or from "
    "adaptive-rate sharing (the arms send every 0.96 s) is established here either.",
}
UNESTABLISHED["episodes"] = UNESTABLISHED["hazard"]  # the same reference claims, unestablished
UNESTABLISHED["sites"] = (
    UNESTABLISHED["coverage"] + " The sites are read off each robot's CoPH route field, but "
    "remembering them and acting on them is GRL-SNAM's coverage layer: CoPH itself starts every "
    "episode fresh."
)
#: The validation gate over the reference's own 40 episodes (CoPH-Sense's results/*_reproduction,
#: 2 crossing seeds x 4 arms and 4 hazard scenes x 8 arms, counted 2026-11-23): every update was
#: kept, 3,112 of the 5,212 with a worse held-out field loss (by at most 0.0022), and the median
#: held-out field loss was 2.8e-5, about a hundredth of the slack.
GATE_REFERENCE = "the reference's 40 episodes kept all 5,212 updates"
ROLES = {"crossing": ("0 west", "1 east"), "hazard": ("scout .25", "carrier 6"),
         "coverage": ("cleaner .25", "avoider 6"),
         "episodes": ("scout .25", "carrier 6"),
         "sites": ("cleaner .25", "avoider 6")}  # fmt: skip
#: The hazard demo across episodes (:mod:`grl_snam.coph.hazard_series`), a demo of the viewer's
#: own: episode 1 of one chain beside episode 2, learners on, every fitted cell carried.
EPISODES = "episodes"
EPISODE_ARMS = ("episode_1", "episode_2")
EPISODE_CHAIN = ("severe", "full", "episode")  # the chain, the learner, the memory
#: Demo 2c with spills that recur (:mod:`grl_snam.coph.spill_sites`), a demo of the viewer's own:
#: one series' episode of the published open-floor run (docs/coph-spill-sites/open, 2026-12-21)
#: twice, on the same spills: remembering nothing, and from the sites learned in the ones before.
SITES = "sites"
SITES_ARMS = ("sites_fresh", "sites_remembered")
SITES_SERIES, SITES_EPISODE = 23, 5
SITES_SEED = 84000 + 100 * SITES_SERIES + SITES_EPISODE  # spill_sites.plan's seed for it
#: What the published run's ``sites`` arm carried into that episode (its episode 4's carry, as
#: much as the sites kind reads): per robot, its sites as [x, y, spills seen there, when last
#: seen (s)] and how many spills it expects. The cleaner's four are each within 0.7 m of one of
#: the series' four leak sites, (5, 1), (2, 1), (1, 4) and (4, 4).
SITES_CARRY = {
    "floor": "open",
    "robots": [
        {"sites": [[5.240169520872881, 1.3899477700674507, 3.0, 69.12],
                   [1.0417625813034008, 4.004711492689534, 4.0, 48.0],
                   [3.732861160961021, 3.879999686517658, 2.0, 38.4],
                   [2.24877436769615, 1.6249064617848314, 2.0, 37.44]],
         "expected": 3},
        {"sites": [[0.8776040178795023, 3.7124659772921262, 3.0, 24.0],
                   [4.924719148755982, 0.7606597902227721, 1.0, 55.68],
                   [4.119891414298755, 3.253040775896278, 1.0, 61.44],
                   [1.7149859834946288, 1.0699923937444844, 1.0, 38.4],
                   [5.112473462604027, 1.763837911258721, 1.0, 58.56],
                   [0.11798524901124317, 6.011810545917756, 1.0, 26.88]],
         "expected": 3},
    ],
}  # fmt: skip
DEMO_NAMES = (*feed.DEMOS, EPISODES, SITES)


def base(demo):
    """The demo whose episodes ``demo`` plays: :data:`EPISODES` plays the hazard demo's,
    :data:`SITES` demo 2c's."""
    return {EPISODES: "hazard", SITES: "coverage"}.get(demo, demo)


def default_seed(demo):
    """The seed ``demo`` plays unless told another."""
    return SITES_SEED if demo == SITES else feed.DEFAULT_SEEDS[base(demo)]


ARM_LABELS = {
    "disabled": "comms off",
    "none": "comms off",
    "reciprocal_fixed": "CoPH both ways",
    "one_way_01": "CoPH 0 to 1",
    "one_way_10": "CoPH 1 to 0",
    "field": "shared field",
    "raw": "raw readings",
    "no_learning": "no rx fitting",
    "decision": "shared decision",
    "off": "comms off",
    "coverage": "shared coverage",
    "coverage_field": "coverage + spill field",
    "vtask_off": "V_task, comms off",
    "vtask_coverage": "V_task, shared coverage",
    "vtask_coverage_field": "V_task, coverage + field",
    "episode_1": "episode 1",
    "episode_2": "episode 2",
    "sites_fresh": "remembering nothing",
    "sites_remembered": "remembering the sites",
}
#: The arms' names in the Learning charts' legends and markers, and in the Agents table.
ARM_SHORT = {"disabled": "off", "none": "off", "reciprocal_fixed": "CoPH",
             "one_way_01": "CoPH 0>1", "one_way_10": "CoPH 1>0", "field": "field",
             "raw": "raw", "no_learning": "no rx fit", "decision": "decision",
             "off": "off", "coverage": "cov", "coverage_field": "cov+field",
             "vtask_off": "Vt off", "vtask_coverage": "Vt cov",
             "vtask_coverage_field": "Vt cov+field", "episode_1": "ep 1",
             "episode_2": "ep 2", "sites_fresh": "fresh",
             "sites_remembered": "sites"}  # fmt: skip
#: Each floor's nameplate.
PLATES = {"disabled": "Communication off", "none": "Communication off",
          "reciprocal_fixed": "CoPH: each agent shares what it senses",
          "one_way_01": "CoPH: agent 0 shares with agent 1",
          "one_way_10": "CoPH: agent 1 shares with agent 0",
          "field": "CoPH: the scout shares its graded field",
          "raw": "CoPH: the scout shares raw readings",
          "no_learning": "CoPH: shared field, no receiver fitting",
          "decision": "CoPH: the scout shares its decision",
          "off": "Communication off",
          "coverage": "Shared coverage: where each robot has been",
          "coverage_field": "Shared coverage and CoPH's spill field",
          "vtask_off": "Coverage in V_task: communication off",
          "vtask_coverage": "Coverage in V_task: shared coverage",
          "vtask_coverage_field": "Coverage in V_task: coverage and field",
          "episode_1": "Episode 1: the carrier starts from nothing",
          "episode_2": "Episode 2: it starts from episode 1's field",
          "sites_fresh": "Episode 5, remembering nothing",
          "sites_remembered": "Episode 5, from the sites the cleaner learned"}  # fmt: skip
COLORS = ((0.93, 0.45, 0.13), (0.16, 0.47, 0.85))  # agent 0, agent 1
ACCEPT, REJECT = (0.15, 0.75, 0.25), (0.86, 0.16, 0.16)
GAP = 3.0  # metres between the two arms' floors
PLATE = 1.6  # metres of nameplate north of each floor
ARC_SECONDS = 2.5  # how long a delivered packet's arc stays up (simulated time)
ARCS = 12  # arc nodes per arm
ARC_BUILDS = 1  # arc nodes made a frame at most (a later frame makes the rest)
#: An arc from (0, 0, 0) to (1, 0, 0), rising to 1 halfway: each arc node draws it, placed by its
#: transform (:func:`_arc_pose`), so a delivery moves a node instead of making a new one.
UNIT_ARC = [(n / 16, 0.0, 4 * (n / 16) * (1 - n / 16)) for n in range(17)]
COVERAGE_ARC = (0.20, 0.82, 0.92)  # demo 2c: a coverage message's arc
ROBOT = (0.30, 0.14)  # every demo's agent: a round omnidirectional robot's radius, height (m)
RING = (0.09, 0.015)  # an agent's sensor ring, a mesh of its own: its width, its height (m)
SPILL_RING, CLEANED_RING = (0.10, 0.55, 0.95), (0.20, 0.78, 0.30)  # demo 2c: out, cleaned
SITE_RING, SITE_RADIUS = (0.85, 0.15, 0.65), 0.35  # SITES: a site the cleaner remembered (m)
COVERAGE_ARMS = 3  # demo 2c shows its three arms side by side

#: The docked panels as fractions of the work area, as coph.ari places them: the right column
#: (the CoPH window above Learning) and, left of it, Headline above and Agents below. The camera
#: frames the floors in what is left (:meth:`View.region`).
RIGHT, TOP, BOTTOM = 0.27, 0.28, 0.22
MENU_PX = 24  # the menu bar's height
DEFAULT_SIZE = (1600, 900)
VFOV = 30.0  # the camera's vertical field of view (degrees)
FPS = 30  # frames per simulated second in a tour or a recording
#: The world clock's quantum and the most world time a frame makes up after a slow one (seconds),
#: pycvc_gl.cars' defaults (pycvc.SIM_QUANTUM, SIM_CATCHUP where libcvc sets them): :class:`WorldTime`.
QUANTUM = 1.0 / 120.0
CATCHUP = 0.25


def _args(p):
    p.add_argument("demo", choices=(*DEMO_NAMES, "walkthrough"),
                   help="which demo (crossing and hazard are the reference's, coverage is demo "
                   "2c, episodes the hazard demo's episode 1 beside its episode 2, sites demo "
                   "2c's episode 5 with and without the spill sites learned before it), or the "
                   "walkthrough of crossing and hazard")  # fmt: skip
    p.add_argument("--scene", default="severe", choices=feed.HAZARD_SCENES, help="hazard's scene")
    p.add_argument(
        "--arms",
        default=None,
        help="the arms, comma-separated, left to right: two (coverage: two or three; default: "
        "communication off, then crossing's reciprocal_fixed or hazard's field; coverage's off, "
        "coverage and coverage_field, or its vtask_ arms)",
    )
    p.add_argument("--seed", type=int, default=None,
                   help="default 76000 (crossing), 79000 (hazard), 81000 (coverage)")  # fmt: skip
    p.add_argument(
        "--steps", type=int, default=None, help="the horizon (default the demo's: 2500, 1800)"
    )
    p.add_argument(
        "--from",
        dest="source",
        default=None,
        help="replay the episodes of a `grl-snam coph` run's --out directory instead, or play a "
        f"run file (*{runfile.SUFFIX}); {{demo}} in it is the demo's name",
    )
    p.add_argument(
        "--bake",
        default=None,
        metavar="FILE",
        help=f"write the run file FILE (*{runfile.SUFFIX}) from the episodes under --from "
        "(computed there first when missing) and exit: what a web page plays back",
    )
    p.add_argument(
        "--out", default=None, help="keep a live run's episodes here, in grl-snam coph's layout"
    )
    p.add_argument("--log", default=None, help="write the run's .npz log when it ends")
    p.add_argument("--at", type=float, default=0.0, help="start the play head here (s)")
    p.add_argument(
        "--heat",
        default="truth",
        choices=("truth", "agent0", "agent1", "carried1"),
        help="the floor's heat map to start with: the true risk field, an agent's own r, or "
        "(episodes) the route field agent 1 carried in",
    )
    p.add_argument("--min-goals", type=int, default=0, help="exit 3 below this many arrivals")
    p.add_argument("--tour", action="store_true", help="play the scripted walkthrough")
    p.add_argument("--shots", default=None, help="write a PNG here at the end of each tour step")
    p.add_argument("--record", default=None, help="write every frame to this mp4 (ffmpeg)")
    p.add_argument("--ffmpeg", default=None, help="the ffmpeg to record with (default: PATH's)")
    p.add_argument("--record-to", default=None, help=argparse.SUPPRESS)  # walkthrough's pipe


def label(arm):
    return ARM_LABELS.get(arm, arm)


# ── where the episodes come from ───────────────────────────────────────────────────────────────


class Source:
    """The two arms' timelines: filled by worker processes as a live run goes, from a finished
    run's episode files, or from a run file (:mod:`grl_snam.coph.runfile`), which also carries
    each arm's floor, nameplate and learning series (``floors``, ``plates``, ``learning``; None
    otherwise, when the viewer makes them itself)."""

    def __init__(self, demo, timelines, *, queue=None, procs=(), origin="", where=None):
        self.demo, self.timelines, self.queue, self.procs = demo, timelines, queue, list(procs)
        self.origin, self.where = origin, where
        self.done = {tl.arm for tl in timelines} if queue is None else set()
        self.error = None
        self.floors = self.plates = self.learning = None
        self.carried = None  # per arm and agent, the route-field cells it started with

    @classmethod
    def from_runfile(cls, path, demo, arms=None, seed=None, scene=None):
        """Play back the run file at ``path``. ``arms``, ``seed`` and ``scene`` (None: the
        file's) must be the file's; ``ValueError`` if not, or if it is another demo's."""
        run = runfile.read(path)
        theirs = tuple(a.arm for a in run.arms)
        if run.demo != base(demo):
            raise ValueError(f"{path} is a {run.demo} run, not {base(demo)}")
        if demo == EPISODES and theirs != EPISODE_ARMS:
            raise ValueError(f"{path} is not a run of the hazard demo's episodes 1 and 2")
        if demo == SITES and theirs != SITES_ARMS:
            raise ValueError(f"{path} is not a run of the spill-sites replay ({SITES})")
        if arms is not None and tuple(arms) != theirs:
            raise ValueError(f"{path} holds the arms {', '.join(theirs)}, not {', '.join(arms)}")
        if seed is not None and seed != run.seed:
            raise ValueError(f"{path} is seed {run.seed}, not {seed}")
        if base(demo) == "hazard" and scene is not None and scene != run.scene:
            raise ValueError(f"{path} is scene {run.scene!r}, not {scene!r}")
        use_config(run.config)
        src = cls(demo, run.timelines(), origin="run file", where=str(path))
        src.floors, src.plates = run.floors(), [a.plate for a in run.arms]
        src.learning = [a.learning for a in run.arms]
        src.carried = [a.carried for a in run.arms]
        src.run = run
        return src

    @classmethod
    def series(cls, root):
        """Episodes 1 and 2 of the hazard series' chain (:data:`EPISODE_CHAIN`) under ``root``, a
        ``grl_snam.coph.hazard_series`` ``--out`` directory."""
        from grl_snam.coph.evaluation import load

        timelines = []
        for k, arm in enumerate(EPISODE_ARMS):
            path = series_path(root, k)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: run `python -m grl_snam.coph."
                                        f"hazard_series --out {root}` first")  # fmt: skip
            record = load(path)  # its arm is the demo's (disabled): name it by its episode
            timelines.append(Timeline("hazard", record["spec"], arm, label=label(arm))
                             .ingest(feed.messages(record)))  # fmt: skip
        src = cls(EPISODES, timelines, origin="replay", where=str(Path(root)))
        src.carried = [series_carried(root, k) for k in range(len(EPISODE_ARMS))]
        return src

    @classmethod
    def sites(cls, root):
        """:data:`SITES`' two episodes under ``root``, a ``grl_snam.coph.spill_sites`` ``--out``
        directory (:func:`sites_paths`)."""
        from grl_snam.coph.evaluation import load

        timelines = []
        for arm, path in zip(SITES_ARMS, sites_paths(root)):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: drop --from to compute it, or run "
                                        f"`grl-snam coph spill-sites --out {root}`")  # fmt: skip
            record = load(path)  # its arm is spill_sites' (fresh, sites): name it by the demo's
            timelines.append(Timeline("coverage", record["spec"], arm, label=label(arm))
                             .ingest(feed.messages(record)))  # fmt: skip
        src = cls(SITES, timelines, origin="replay", where=str(Path(root)))
        src.carried = sites_carried(root)
        return src

    @staticmethod
    def episode(demo, arm, seed, scene, root):
        return feed.run_dir(demo, root, scene) / "episodes" / f"{seed}_{arm}.json.gz"

    @classmethod
    def replay(cls, demo, arms, seed, scene, root):
        from grl_snam.coph.evaluation import load

        timelines = []
        for arm in arms:
            path = cls.episode(demo, arm, seed, scene, root)
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing: run `grl-snam coph {demo} --out {root}` first (it runs "
                    "every arm), or drop --from to run these two live"
                )
            timelines.append(Timeline.from_episode(demo, load(path), label=label(arm)))
        where = feed.run_dir(demo, root, scene) / "episodes"
        return cls(demo, timelines, origin="replay", where=str(where))

    @classmethod
    def live(cls, demo, arms, seed, steps, scene, out=None):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        timelines, procs = [], []
        for arm in arms:
            spec = feed.job(demo, arm, seed, steps, scene)[0]
            timelines.append(Timeline(demo, spec, arm, label=label(arm)))
            where = str(feed.run_dir(demo, out, scene)) if out else None
            p = ctx.Process(
                target=feed.serve,
                args=(queue, demo, arm, seed, steps, scene, where),
                daemon=True,
            )
            p.start()
            procs.append(p)
        return cls(demo, timelines, queue=queue, procs=procs, origin=f"live, {steps} steps",
                   where=str(feed.run_dir(demo, out, scene)) if out else None)  # fmt: skip

    @property
    def live_running(self):
        return self.queue is not None and len(self.done) < len(self.timelines)

    @property
    def finished(self):
        return all(tl.finished for tl in self.timelines)

    def poll(self, budget=400):
        """Take in what the workers sent since the last frame (at most ``budget`` batches);
        the number taken."""
        if self.queue is None:
            return 0
        import queue as queue_

        by_arm = {tl.arm: tl for tl in self.timelines}
        n = 0
        for n in range(1, budget + 1):
            try:
                kind, arm, payload = self.queue.get_nowait()
            except queue_.Empty:
                return n - 1
            if kind == "batch":
                by_arm[arm].ingest(payload)
            elif kind == "done":
                self.done.add(arm)
            else:
                self.error = f"the {arm} arm failed:\n{payload}"
                self.done.add(arm)
        return n

    def head(self):
        """The newest time both arms have reached while a live run goes; the end once done."""
        running = [tl.duration for tl in self.timelines if not tl.finished]
        if running and self.live_running:
            return min(running)
        return max(tl.duration for tl in self.timelines)

    def close(self):
        for p in self.procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)


def _compute(job):
    demo, arm, seed, steps, scene, out = job
    feed.run(demo, arm, seed, steps, scene=scene, out=out)
    return arm


def ensure_episodes(demo, arms, seed, steps, scene, root):
    """Compute, headless, the episodes of ``arms`` that ``root`` lacks (one process per arm),
    in ``grl-snam coph``'s layout, so that a tour can replay them."""
    missing = [a for a in arms if not Source.episode(demo, a, seed, scene, root).exists()]
    if not missing:
        return
    import multiprocessing as mp

    where = str(feed.run_dir(demo, root, scene))
    print(f"grl_snam coph: computing {demo}'s {', '.join(missing)} into {where} first (a crossing "
          "arm takes about 20 minutes, a hazard arm about 6) ...", flush=True)  # fmt: skip
    with mp.get_context("spawn").Pool(len(missing)) as pool:
        for arm in pool.imap_unordered(
            _compute, [(demo, a, seed, steps, scene, where) for a in missing]
        ):
            print(f"grl_snam coph: {demo} {arm} done", flush=True)


def series_path(root, k):
    """Episode ``k`` (from 0) of the hazard series' chain :data:`EPISODE_CHAIN` under ``root``."""
    from grl_snam.coph import hazard_series as HS

    chain, learner, memory = EPISODE_CHAIN
    return HS.episode_path(root, chain, learner, memory, k, chain)


def series_carried(root, k):
    """Per agent, the route-field cells episode ``k`` (from 0) of the chain started with, as
    (n, 3) x, y and value: the episode before's carry. Episode 1 starts with none."""
    import json

    import numpy as np

    from grl_snam.coph import hazard_series as HS

    if k == 0:
        return [np.zeros((0, 3)), np.zeros((0, 3))]
    cells = json.loads(HS._side(series_path(root, k - 1), "carry").read_text(encoding="utf-8"))
    # a carried cell is [kx, ky, age, x, y, value, gx, gy] (RouteMemory.carry_out)
    return [np.asarray([c[3:6] for c in robot], float).reshape(-1, 3) for robot in cells]


def ensure_series(root, steps):
    """Compute, headless, the first two episodes of the hazard series' chain
    :data:`EPISODE_CHAIN` under ``root`` when they are missing (one after another, the second
    from the first's carry; about as long as two hazard arms)."""
    from grl_snam.coph import hazard_series as HS

    if HS._side(series_path(root, 1), "metrics").exists():
        return
    chain, learner, memory = EPISODE_CHAIN
    print(f"grl_snam coph: computing the hazard series' {chain} chain ({learner} learners, "
          f"{memory} memory) into {root} first ...", flush=True)  # fmt: skip
    HS.chain(root, chain, learner, memory, steps, episodes=len(EPISODE_ARMS))


def _sites_plan():
    from grl_snam.coph import spill_sites as SS

    return SS.plan(SITES_SERIES + 1, SITES_EPISODE)[SITES_SERIES]


def sites_paths(root):
    """:data:`SITES`' two episodes under ``root``, in spill_sites' layout: ``fresh``'s episode
    :data:`SITES_EPISODE` of series :data:`SITES_SERIES`, then ``sites``'."""
    from grl_snam.coph import spill_sites as SS

    k, seed = SITES_EPISODE - 1, _sites_plan()["seeds"][SITES_EPISODE - 1]
    return [SS.episode_path(root, "recurring", SITES_SERIES, arm, k, seed)
            for arm in ("fresh", "sites")]  # fmt: skip


def sites_state(root):
    """What ``sites`` starts :data:`SITES`' episode from: the carry of the episode before under
    ``root`` when it holds one (a whole spill-sites run), else :data:`SITES_CARRY`."""
    import json

    from grl_snam.coph import coverage_series as CS
    from grl_snam.coph import spill_sites as SS

    k = SITES_EPISODE - 2
    before = SS.episode_path(root, "recurring", SITES_SERIES, "sites", k, _sites_plan()["seeds"][k])
    carry = CS._side(before, "carry")
    return json.loads(carry.read_text(encoding="utf-8")) if carry.exists() else SITES_CARRY


def sites_carried(root):
    """Per arm and robot, the sites it started :data:`SITES`' episode with, (n, 3) x, y and the
    spills seen there: none remembering nothing, :func:`sites_state`'s remembering the sites."""
    import numpy as np

    none = np.zeros((0, 3))
    state = sites_state(root)
    return [[none, none],
            [np.asarray([s[:3] for s in r["sites"]], float).reshape(-1, 3)
             for r in state["robots"]]]  # fmt: skip


def _sites_episode(job):
    from grl_snam.coph import spill_sites as SS

    root, arm, steps = job
    state = sites_state(root) if arm == "sites" else None
    SS.episode(root, "recurring", SITES_SERIES, arm, SITES_EPISODE - 1, _sites_plan(), steps, state)
    return arm


def ensure_sites(root, steps):
    """Compute, headless, :data:`SITES`' episodes that ``root`` lacks, side by side (each about
    as long as one of demo 2c's arms): ``fresh``'s from nothing, ``sites``' from
    :func:`sites_state`."""
    from grl_snam.coph import coverage_series as CS

    missing = [arm for arm, path in zip(("fresh", "sites"), sites_paths(root))
               if not CS._side(path, "metrics").exists()]  # fmt: skip
    if not missing:
        return
    import multiprocessing as mp

    print(f"grl_snam coph: computing spill sites' series {SITES_SERIES} episode {SITES_EPISODE} "
          f"({', '.join(missing)}) into {root} first ...", flush=True)  # fmt: skip
    with mp.get_context("spawn").Pool(len(missing)) as pool:
        for arm in pool.imap_unordered(_sites_episode, [(str(root), a, steps) for a in missing]):
            print(f"grl_snam coph: sites {arm} done", flush=True)


def _baked_arm(demo, arm, record, px, carried=()):
    """One arm of a run file from its episode's ``record`` (:func:`bake`)."""
    messages = feed.messages(record)
    spec = record["spec"]
    tl = Timeline(demo, spec, arm, label=label(arm)).ingest(messages)
    world = feed.world(demo, spec)
    floor, coarse = Floor(spec, world, px_per_m=px), Floor(spec, world, px_per_m=4)
    plate = plate_image(PLATES.get(arm, label(arm)), floor.x1 - floor.x0, PLATE)
    if plate is None:
        print(f"grl_snam coph: no Pillow, so {arm}'s nameplate is left out", file=sys.stderr)
    return runfile.Arm(arm=arm, label=tl.label, spec=spec, messages=messages, truth=floor.truth,
                       corridor=floor.corridor, plate=plate,
                       learning=[learning(tl, i, coarse) for i in range(2)],
                       carried=list(carried))  # fmt: skip


def bake(path, demo, arms, seed, steps, scene, root):
    """Write the run file ``path`` (:mod:`grl_snam.coph.runfile`) of ``arms`` from the episodes
    under ``root`` (computed there first when missing, as a tour does): what a page without torch
    plays back. This needs torch (each arm's world) and, for the nameplates, Pillow.
    :data:`EPISODES` bakes the hazard series' episodes 1 and 2 (:func:`bake_episodes`)."""
    from grl_snam import __version__
    from grl_snam.coph import UPSTREAM
    from grl_snam.coph.evaluation import load

    if demo == EPISODES:
        return bake_episodes(path, steps, root)
    if demo == SITES:
        return bake_sites(path, steps, root)
    ensure_episodes(demo, arms, seed, steps, scene, root)
    px = 32
    out = [_baked_arm(demo, arm, load(Source.episode(demo, arm, seed, scene, root)), px)
           for arm in arms]  # fmt: skip
    run = runfile.Run(demo=demo, seed=seed, scene=scene if demo == "hazard" else None,
                      steps=steps, px_per_m=px, config=config_values(), arms=out,
                      meta=dict(grl_snam=__version__, upstream=UPSTREAM["commit"]))  # fmt: skip
    return runfile.write(path, run)


def bake_episodes(path, steps, root):
    """Write the run file ``path`` of the hazard series' episodes 1 and 2 under ``root``
    (computed there first when missing), each with the route-field cells its robots started
    with: a hazard run whose arms are :data:`EPISODE_ARMS`."""
    from grl_snam import __version__
    from grl_snam.coph import UPSTREAM
    from grl_snam.coph.evaluation import load

    ensure_series(root, steps)
    px = 32
    out = [_baked_arm("hazard", arm, load(series_path(root, k)), px, series_carried(root, k))
           for k, arm in enumerate(EPISODE_ARMS)]  # fmt: skip
    run = runfile.Run(demo="hazard", seed=int(out[0].spec.get("seed", feed.DEFAULT_SEEDS["hazard"])),
                      scene=EPISODE_CHAIN[0], steps=steps, px_per_m=px, config=config_values(),
                      arms=out, meta=dict(grl_snam=__version__, upstream=UPSTREAM["commit"],
                                          series=list(EPISODE_CHAIN)))  # fmt: skip
    return runfile.write(path, run)


def bake_sites(path, steps, root):
    """Write the run file ``path`` of :data:`SITES`' two episodes under ``root`` (computed there
    first when missing), each with the sites its robots started with: a coverage run whose arms
    are :data:`SITES_ARMS`."""
    from grl_snam import __version__
    from grl_snam.coph import UPSTREAM
    from grl_snam.coph.evaluation import load

    ensure_sites(root, steps)
    px = 32
    out = [_baked_arm("coverage", arm, load(p), px, carried)
           for arm, p, carried in zip(SITES_ARMS, sites_paths(root), sites_carried(root))]  # fmt: skip
    run = runfile.Run(demo="coverage", seed=SITES_SEED, scene=None, steps=steps, px_per_m=px,
                      config=config_values(), arms=out,
                      meta=dict(grl_snam=__version__, upstream=UPSTREAM["commit"],
                                series=[SITES_SERIES, SITES_EPISODE]))  # fmt: skip
    return runfile.write(path, run)


# ── the transport ──────────────────────────────────────────────────────────────────────────────


class Transport:
    """The play head over a run whose end may still be growing (a live run): with ``play.live``
    on, it sits on the newest boundary; otherwise it plays at ``play.speed``, and dragging the
    position slider scrubs (and leaves Live)."""

    def __init__(self, host, title):
        self.host, self.t, self._pos = host, 0.0, 0.0
        self.dragged = False
        host.set("play.title", title)

    def restart(self):
        self.t = 0.0
        self.host.set("play.playing", True)
        self.host.set("play.live", False)

    def seek(self, t, leave_live=True):
        """Put the play head at ``t``: a click on a learning chart leaves Live; a walkthrough,
        which plays the run itself, does not (``leave_live=False``)."""
        self.t = max(float(t), 0.0)
        if leave_live:
            self.host.set("play.live", False)

    def tick(self, dt, head, live, driven=False):
        """Advance the play head ``dt`` of world time and publish it. ``driven``: a walkthrough
        moved it this frame, so Playing and Live, which stay on while it plays, move nothing."""
        host, duration = self.host, max(head, 1e-6)
        pos = host.get_float("play.pos", 0.0)
        self.dragged = abs(pos - self._pos) > 1e-6
        if self.dragged:  # dragged: the slider wins
            self.t = min(max(pos, 0.0), 1.0) * duration
            host.set("play.live", False)
        elif driven:
            pass
        elif live and host.get_bool("play.live"):
            self.t = head
        elif host.get_bool("play.playing"):
            self.t += dt * max(host.get_float("play.speed", 1.0), 0.0)
            if self.t > duration:
                if host.get_bool("play.loop") and not live:
                    self.t = 0.0
                else:
                    self.t = duration
                    if not live:
                        host.set("play.playing", False)
        self.t = min(max(self.t, 0.0), duration)
        self._pos = self.t / duration
        host.set("play.pos", round(self._pos, 6))
        self._pos = host.get_float("play.pos", self._pos)  # as the state text reads it back
        host.set("play.time", f"{self.t:6.1f} / {head:.1f} s" + ("  (live)" if live else ""))
        return self.t


class WorldTime:
    """How much world time a frame plays, kept as the One World demos keep theirs (pycvc_gl.cars'
    ``HostCars``): libcvc's world clock (``pycvc.world_clock``) at the simulation quantum,
    advanced by each frame's wall-clock time.

    A frame plays the world time that passed: the quanta the clock ran plus the part of the next
    one it banked, so the run keeps to the wall clock. A slow frame is made up on the next, at
    most :data:`CATCHUP` seconds of it; a stall past that (a hidden tab, the first frame's setup)
    is dropped, not played as one jump. A fixed ``dt`` (a window, a recording) comes back
    unchanged. (It replaces a running average of the frames' times, which kept the run behind
    the wall clock through a slow frame and played it faster for the next twenty.)"""

    def __init__(self):
        try:
            import pycvc

            quantum = float(getattr(pycvc, "SIM_QUANTUM", QUANTUM))
            catchup = float(getattr(pycvc, "SIM_CATCHUP", CATCHUP))
            self.clock = pycvc.world_clock(quantum, 1.0, int(round(catchup / quantum)), 1, True)
        except (ImportError, AttributeError):  # no libcvc: the same rule, by hand
            self.clock, quantum, catchup = None, QUANTUM, CATCHUP
        self.quantum, self.catchup, self.at = quantum, catchup, 0.0

    def __call__(self, dt):
        dt = max(float(dt), 0.0)
        if self.clock is None:
            return min(dt, self.catchup)
        r = self.clock.advance(dt)
        now = (self.clock.tick() + r.alpha) * self.quantum
        played, self.at = now - self.at, now
        return max(played, 0.0)


# ── the readouts ───────────────────────────────────────────────────────────────────────────────


def status(state):
    if not state.active:
        return "waiting"
    if state.outcome is not None:
        o = state.outcome
        return "arrived" if o["success"] else ("hit a wall" if o["collision"] else "timed out")
    return "driving"


def rows(demo, timelines, t):
    """The Agents table's rows at time ``t``: one per agent per arm, its learner, its packet
    payload bytes and its energy ledger."""
    out = []
    for tl in timelines:
        for i in range(2):
            s = tl.state(i, t)
            g = s.ledger
            out.append(
                dict(
                    arm=ARM_SHORT.get(tl.arm, tl.label),
                    agent=ROLES[demo][i],
                    status=status(s),
                    version=str(s.version),
                    pi_risk=f"{s.policy[0]:.3f}",
                    pi_barrier=f"{s.policy[1]:.3f}",
                    damping=f"{s.damping:.3f}",
                    decisions=f"{s.accepts}/{s.rejects}",
                    reason=s.last_reason or "-",
                    sent=str(s.bytes_sent),
                    received=str(s.bytes_received),
                    work=f"{g['work']:.3f}",
                    heat=f"{g['heat']:.3f}",
                    dke=f"{g['kinetic_change']:.3f}",
                    shaping=f"{g['shaping']:.3f}",
                    residual=f"{g['residual']:.1e}",
                )
            )
    return out


def result_line(demo, timelines, seed, scene):
    """This run's own number once both arms finish (remade only when new messages arrive)."""
    key = (demo, seed, scene, tuple((tl, tl.messages) for tl in timelines))  # tl by identity
    if _result_cache.get("key") != key:
        _result_cache.update(key=key, line=_result_line(demo, timelines, seed, scene))
    return _result_cache["line"]


_result_cache: dict = {}


def _result_line(demo, timelines, seed, scene):
    if demo == SITES:
        return sites_result(timelines, seed)
    if demo == "coverage":
        return coverage_result(timelines, seed)
    c = comparison(base(demo), *timelines)
    if c is None:
        return "This run: its own number appears once both arms finish."
    left, right = (tl.label for tl in timelines)
    if demo == "crossing":
        s = c["saving"]
        return (
            f"This run (seed {seed}): {right} saves agent 0 {s[0]:.1f} m and agent 1 "
            f"{s[1]:.1f} m against {left} (team {s[0] + s[1]:.1f} m)."
        )
    a, b = c["carrier_cost"]
    if demo == EPISODES:
        return (
            f"This run ('{scene}', seed {seed}): the carrier's cost (time + risk) is {a:.1f} in "
            f"episode 1 and {b:.1f} in episode 2."
        )
    return (
        f"This run ('{scene}', seed {seed}): the carrier's cost (time + risk) is {a:.1f} with "
        f"{left} and {b:.1f} with {right}."
    )


def goals(timelines):
    return sum(bool(a.outcome and a.outcome["success"]) for tl in timelines for a in tl.agents)


def collisions(timelines):
    """Wall hits: an agent's step that ended in geometry (2a) or left the lanes (2c), which ends
    its run. Not contacts between the agents: see :func:`contacts`."""
    return sum(bool(a.outcome and a.outcome["collision"]) for tl in timelines for a in tl.agents)


def contacts(timelines):
    """The agents' drawn bodies overlapping, over every arm: (contacts, closest centres' distance
    or None). Demo 2a's agents are points to each other; demo 2c's robots avoid each other, and a
    contact ends the episode."""
    found = [tl.encounters() for tl in timelines]
    near = [e["closest"] for e in found if e["closest"] is not None]
    return sum(len(e["contacts"]) for e in found), (min(near) if near else None)


def contact_text(timelines):
    n, closest = contacts(timelines)
    near = f", closest {closest:.2f} m" if closest is not None else ""
    return f"{n} contact{'' if n == 1 else 's'} between agents{near}"


def gate_counts(timelines, t=math.inf):
    """The validation gate's decisions up to ``t`` over both arms' agents: (kept, rejected, kept
    with a worse held-out field loss, the largest rise in that loss)."""
    kept = rejected = worse = 0
    rise = 0.0
    for tl in timelines:
        for a in tl.agents:
            for u in a.updates:
                if u[0] > t + 1e-9:
                    continue
                if u[2]:
                    kept += 1
                    stats = u[7] if len(u) > 7 else {}
                    before, after = stats.get("field_before"), stats.get("field_after")
                    if before is not None and after is not None and after > before:
                        worse += 1
                        rise = max(rise, after - before)
                else:
                    rejected += 1
    return kept, rejected, worse, rise


def gate_line(timelines, t=math.inf):
    kept, rejected, worse, rise = gate_counts(timelines, t)
    return (
        f"The validation gate can't reject: its slack ({slack():g}) is about 100x the typical "
        f"held-out field loss, and {GATE_REFERENCE}. This run so far: {kept} kept, {rejected} "
        f"rejected; {worse} kept with a worse held-out field loss (up to +{rise:.4f})."
    )


def coverage_gate_line(timelines, t=math.inf):
    """Demo 2c's gate line: here a spill that appears can raise the held-out field loss past the
    slack, so the gate rejects some updates."""
    kept, rejected, worse, rise = gate_counts(timelines, t)
    return (
        f"The validation gate (slack {slack():g}) rejects an update when the held-out losses rise "
        f"by more; {COVERAGE_GATE}. This run so far: {kept} kept, {rejected} rejected; {worse} "
        f"kept with a worse held-out field loss (up to +{rise:.4f})."
    )


class Said:
    """The host as :func:`publish` writes to it each frame: a readout or table it has already
    been given is not given again. Handing the host a value costs about as much as working out
    every readout (and several times more in a page), and most of them change only now and
    then."""

    def __init__(self, host):
        self.host, self.said = host, {}

    def _say(self, how, key, value):
        if self.said.get((how, key), self) != value:
            self.said[(how, key)] = value
            getattr(self.host, how)(key, value)

    def set(self, key, value):
        self._say("set", key, value)

    def set_table(self, key, rows):
        """A table the host was given with the same rows and columns gets only its changed
        cells (``key.i.column``, as ``set_table`` lays them out)."""
        old = self.said.get(("set_table", key))
        if old == rows:
            return
        if (
            old is not None
            and len(old) == len(rows)
            and all(list(o) == list(r) for o, r in zip(old, rows))
        ):
            for i, (o, r) in enumerate(zip(old, rows)):
                for column, value in r.items():
                    if o[column] != value:
                        self.host.set(f"{key}.{i}.{column}", value)
        else:
            self.host.set_table(key, rows)
        self.said[("set_table", key)] = rows

    def __getattr__(self, name):
        return getattr(self.host, name)


def publish(host, demo, source, t, seed, scene):
    if base(demo) == "coverage":
        return publish_coverage(host, source, t, seed, demo)
    host.set_table("agents", rows(demo, source.timelines, t))
    host.set_table("robots", [])
    left, right = (tl.label for tl in source.timelines)
    host.set("coph.headline", f"{TITLES[demo]}. Left: {left}; right: {right} (same seed).")
    host.set("coph.reference", REFERENCE[demo])
    host.set("coph.result", result_line(demo, source.timelines, seed, scene))
    if source.finished:
        state = (
            f"finished: {goals(source.timelines)}/4 goals, "
            f"{collisions(source.timelines)} wall hits, {contact_text(source.timelines)} "
            f"({source.origin})"
        )
    else:
        heads = ", ".join(f"{tl.label} {tl.duration:.1f} s" for tl in source.timelines)
        state = f"running: {heads} ({source.origin})"
    passing_now = overlapping(source.timelines, t)
    if passing_now:
        state += (
            f". {' and '.join(passing_now)}: the agents pass through each other; the reference "
            "models no contact between agents"
        )
    host.set("coph.status", state)
    host.set("coph.unestablished", UNESTABLISHED[demo])
    host.set("coph.gate", gate_line(source.timelines, t))


# ── demo 2c's readouts ─────────────────────────────────────────────────────────────────────────

#: Where each arm stands, by how many there are.
PLACES = {2: ("left", "right"), 3: ("left", "middle", "right")}
#: What each of demo 2c's arms shares, as the walkthrough says it.
SAYS = {
    "off": "communication off",
    "coverage": "each robot tells the other where it has been and which lane it has claimed",
    "coverage_field": "the same, and CoPH's own field packets, which carry the spill field",
    "vtask_off": "coverage in CoPH's task potential, communication off",
    "vtask_coverage": "coverage in CoPH's task potential, each robot telling the other where it "
    "has been",
    "vtask_coverage_field": "the same, and CoPH's own field packets",
}


def _doing(tl, i, t, state):
    """What robot ``i`` is doing at ``t``: its goal's mode, or how its episode ended."""
    if state.outcome is not None:
        o = state.outcome
        if o["success"]:
            return "done"
        if o["collision"]:
            return "hit a wall"
        return "touched" if tl.metrics and tl.metrics.get("contacts") else "timed out"
    g = tl.goal(i, t)
    return g[1] if g else "starting"


def robot_rows(timelines, t):
    """Demo 2c's Robots table at ``t``: one row per arm. Its floor: the share covered by either
    robot and by both (the overlap), and the spills cleaned of those out so far. Then, as
    "cleaner / avoider": what each is doing, the share of the floor it covered itself, how long it
    has patrolled with nothing left that it knew of (idle), its learner, its bytes (CoPH's field
    packets, coverage messages), its work and its energy balance's residual."""
    out = []
    for tl in timelines:
        state = tl.coverage_state(t)
        out_now, gone = tl.spills_at(t)
        s = [tl.state(i, t) for i in range(2)]

        def pair(f):
            return " / ".join(f(i) for i in range(2))

        out.append(dict(
            arm=ARM_SHORT.get(tl.arm, tl.label),
            covered=f"{100 * state['covered']:.0f}%",
            both=f"{100 * state['both']:.0f}%",
            spills=f"{len(gone)}/{len(gone) + len(out_now)}",
            doing=pair(lambda i: _doing(tl, i, t, s[i])),
            own=pair(lambda i: f"{100 * state['each'][i]:.0f}%"),
            idle=pair(lambda i: f"{tl.idle(i, t):.0f}"),
            version=pair(lambda i: str(s[i].version)),
            decisions=pair(lambda i: f"{s[i].accepts}/{s[i].rejects}"),
            field=pair(lambda i: str(s[i].bytes_sent)),
            coverage=pair(lambda i: str(tl.coverage_bytes(i, t))),
            work=pair(lambda i: f"{s[i].ledger['work']:.1f}"),
            residual=f"{max(abs(x.ledger['residual']) for x in s):.0e}",
        ))  # fmt: skip
    return out


def _metric(tl, key):
    """Arm ``tl``'s episode metric ``key`` as a float: NaN before it ends, or where the episode
    ended before the event (None in the episode file)."""
    value = (tl.metrics or {}).get(key)
    return math.nan if value is None else float(value)


def coverage_result(timelines, seed):
    """Demo 2c's own numbers for this run, once every arm has finished."""
    if not all(tl.finished and tl.metrics for tl in timelines):
        return "This run: its own numbers appear once every arm finishes."
    parts = []
    for tl in timelines:
        m = tl.metrics
        task = f"{m['end']:.1f} s" if m["success"] else "not done"
        parts.append(f"{tl.label} {task} (overlap {100 * m['overlap']:.0f}%, idle "
                     f"{m['idle'][0]:.0f}/{m['idle'][1]:.0f} s)")  # fmt: skip
    return (f"This run (seed {seed}): the task (floor covered, every spill cleaned) took "
            + "; ".join(parts) + ".")  # fmt: skip


def sites_result(timelines, seed):
    """:data:`SITES`' own numbers, once both episodes have finished."""
    if not all(tl.finished and tl.metrics for tl in timelines):
        return "This run: its own numbers appear once both episodes finish."

    def at(tl, key):
        v = _metric(tl, key)
        return f"{v:.1f} s" if math.isfinite(v) else "never"

    task = [at(tl, "end") if tl.metrics["success"] else "not done" for tl in timelines]
    return (f"This run (series {SITES_SERIES}, episode {SITES_EPISODE}, seed {seed}): the task "
            f"(floor covered, every spill cleaned) took {task[0]} remembering nothing and "
            f"{task[1]} remembering the sites. The floor was covered at "
            f"{at(timelines[0], 'time_to_cover')} and {at(timelines[1], 'time_to_cover')}, the "
            f"last spill cleaned at {at(timelines[0], 'time_to_clean')} and "
            f"{at(timelines[1], 'time_to_clean')}.")  # fmt: skip


def publish_coverage(host, source, t, seed, demo="coverage"):
    """Demo 2c's panels (and :data:`SITES`', the same demo's)."""
    timelines = source.timelines
    host.set_table("robots", robot_rows(timelines, t))
    host.set_table("agents", [])
    places = PLACES.get(len(timelines), tuple(str(k) for k in range(len(timelines))))
    arms = "; ".join(f"{p}: {tl.label}" for p, tl in zip(places, timelines))
    same = "same spills" if demo == SITES else "same seed"
    host.set("coph.headline", f"{TITLES[demo]}. {arms[0].upper()}{arms[1:]} ({same}).")
    host.set("coph.reference", REFERENCE[demo])
    host.set("coph.measured", MEASURED[demo])
    host.set("coph.result", _result_line(demo, timelines, seed, None))
    if source.finished:
        done = sum(bool(tl.metrics and tl.metrics["success"]) for tl in timelines)
        state = (f"finished: {done}/{len(timelines)} arms did the task, "
                 f"{collisions(timelines)} wall hits, {contact_text(timelines)} ({source.origin})")  # fmt: skip
    else:
        heads = ", ".join(f"{tl.label} {tl.duration:.1f} s" for tl in timelines)
        state = f"running: {heads} ({source.origin})"
    host.set("coph.status", state)
    host.set("coph.unestablished", UNESTABLISHED[demo])
    host.set("coph.gate", coverage_gate_line(timelines, t))


# ── the learning panels ────────────────────────────────────────────────────────────────────────


def slack():
    """The validation gate's slack (``records.Config().validation_slack``, or a run file's)."""
    return CFG.validation_slack


#: The Learning window's second chart (``learn.show``): its caption, whether its y is log, and
#: the series it draws from each arm's :func:`~grl_snam.coph.timeline.learning`, as (key, label
#: suffix, line style, band keys or None).
STATS = {
    "field": (
        "|r - r_true| where it sensed (10-90% band) and not",
        False,
        (("error_seen", "sensed", "solid", ("error_seen_lo", "error_seen_hi")),
         ("error_unseen", "not sensed", "dashed", None)),
    ),
    "damping": (
        "Damping: the plant fit's estimate, and the world's",
        False,
        (("damping", "estimate", "solid", None),),
    ),
    "policy": (
        "pi_risk (solid) and pi_barrier (dashed), from replay: no gain from it is established",
        False,
        (("pi_risk", "pi_risk", "solid", None), ("pi_barrier", "pi_barrier", "dashed", None)),
    ),
    "plant": (
        "Held-out plant loss after each update",
        True,
        (("plant_heldout", "held-out", "solid", None),),
    ),
    "replay": (
        "Replay cost after each update's line search: no gain from replay is established",
        False,
        (("replay", "replay", "solid", None),),
    ),
}  # fmt: skip


class Learning:
    """The Learning window: what each arm's learner for one agent (``learn.agent``) measured at
    each of its updates, on pycvc_gl's ``chart:`` (libcvc 3.7.14, ``host.set_plot``).

    - ``learn.heldout``: the held-out field loss before and after each update, which the gate
      compares on the learner's validation readings, and the gate's threshold, before + slack.
    - ``learn.stat``: the statistic ``learn.show`` picks (:data:`STATS`).

    Both mark where the agent first knew of a door and where it arrived, put a cursor at the play
    head (``learn.t``), and seek there on a click (``learn.pick``, then ``learn_seek``). Without
    ``host.set_plot`` (an older pycvc_gl) this does nothing, and the document hides the window
    (``(has? "chart")``)."""

    #: How often a growing run's charts are redrawn (wall seconds).
    REFRESH = 0.25

    def __init__(self, host, demo, timelines, transport, series=None):
        """``series``: per arm, per agent, :func:`~grl_snam.coph.timeline.learning`'s arrays
        for the whole run (a run file's), drawn as they are; without it, they are measured here
        on a coarse floor built from each arm's world."""
        self.host, self.demo, self.transport = host, demo, transport
        self.enabled = hasattr(host, "set_plot")
        self.series = series
        self.floors = (
            None
            if series is not None
            else [Floor(tl.spec, feed.world(base(demo), tl.spec), px_per_m=4) for tl in timelines]
        )
        self.key, self._at, self._t = None, -math.inf, None
        if self.enabled:
            host.on("learn_seek", self.seek)

    def seek(self):
        t = self.host.get_float("learn.pick", math.nan)
        if math.isfinite(t):
            self.transport.seek(t)

    def publish(self, timelines, t, finished=False):
        """Move the cursor to ``t``, and redraw the charts when the choice or the data changed
        (a growing run's at most every :attr:`REFRESH` seconds, until ``finished``)."""
        if not self.enabled:
            return
        host = self.host
        if self._t is None or abs(t - self._t) > 1e-3:
            host.set("learn.t", round(t, 3))
            self._t = t
        agent = min(max(host.get_int("learn.agent", 0), 0), 1)
        show = host.get("learn.show", "field")
        show = show if show in STATS else "field"
        data = tuple((len(tl.agents[agent].updates), tl.agents[agent].outcome is not None)
                     for tl in timelines)  # fmt: skip
        key, now = (agent, show, data), time.perf_counter()
        if key == self.key or not any(n for n, _ in data):
            return
        same_choice = self.key is not None and self.key[:2] == key[:2]
        if same_choice and not finished and now - self._at < self.REFRESH:
            return
        self.key, self._at = key, now
        if self.series is not None:
            series = [arm[agent] for arm in self.series]
        else:
            series = [learning(tl, agent, floor) for tl, floor in zip(timelines, self.floors)]
        markers = self.markers(timelines, agent)
        names = [ARM_SHORT.get(tl.arm, tl.label) for tl in timelines]
        heldout = []
        for k, (name, s) in enumerate(zip(names, series)):
            heldout.append(dict(x=s["t"], y=s["field_before"], label=f"{name} before",
                                style=f"c{k} points"))  # fmt: skip
            heldout.append(dict(x=s["t"], y=s["field_heldout"], label=f"{name} after",
                                style=f"c{k}"))  # fmt: skip
        last = series[-1]
        heldout.append(dict(x=last["t"], y=last["field_before"] + slack(),
                            label=f"gate ({names[-1]})", style="c7 dotted"))  # fmt: skip
        host.set_plot("learn.heldout", heldout, markers=markers)
        caption, log_y, keys = STATS[show]
        stat = []
        for k, (arm, s) in enumerate(zip(names, series)):
            for name, suffix, line, band in keys:
                d = dict(x=s["t"], y=s[name], label=f"{arm} {suffix}", style=f"c{k} {line}")
                if band:
                    d.update(lo=s[band[0]], hi=s[band[1]])
                stat.append(d)
        if show == "damping":
            truth = float(timelines[0].spec.get("damping", math.nan))
            ends = [min(s["t"][0] for s in series if len(s["t"])),
                    max(s["t"][-1] for s in series if len(s["t"]))]  # fmt: skip
            stat.append(dict(x=ends, y=[truth, truth], label="the world's", style="c7 dashed"))
        host.set_plot("learn.stat", stat, markers=markers)
        host.set("learn.log", "1" if log_y else "0")
        arms = "; ".join(f"{n}: {tl.label}" for n, tl in zip(names, timelines))
        host.set("learn.caption", f"Agent {ROLES[self.demo][agent]}. {arms}")
        host.set("learn.note", caption)

    @staticmethod
    def markers(timelines, agent):
        """Where the agent first knew of an obstacle (a door) and where it reached its goal,
        per arm."""
        out = []
        if timelines and timelines[0].demo == "coverage":
            for s in timelines[0].spills.values():  # the same spills in every arm
                if "time" in s:
                    out.append((s["time"], f"spill {s['id']}", "note"))
            for tl in timelines:
                name = ARM_SHORT.get(tl.arm, tl.label)
                cover = _metric(tl, "time_to_cover")
                if math.isfinite(cover):
                    out.append((cover, f"covered ({name})", "note"))
            return sorted(out)
        for tl in timelines:
            a = tl.agents[agent]
            a.index()
            name = ARM_SHORT.get(tl.arm, tl.label)
            if a.geometry:
                out.append((a.geometry[0][0], f"door ({name})", "note"))
            if a.outcome and a.outcome["success"]:
                out.append((a.outcome["finish_time"], f"goal ({name})", "note"))
        return sorted(out)


# ── the scene ──────────────────────────────────────────────────────────────────────────────────


def _box(length, width, height):
    return _host.humvee_box(length, width, height)


def _quad(x0, x1, y0, y1, z=0.0):
    v = [x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z]
    return v, [0, 1, 2, 0, 2, 3], [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]


def _pose(x, y, heading, z=0.0, scale=1.0):
    c, s = math.cos(heading) * scale, math.sin(heading) * scale
    return [c, -s, 0, x, s, c, 0, y, 0, 0, scale, z, 0, 0, 0, 1]


HIDDEN = _pose(0.0, 0.0, 0.0, z=-50.0, scale=1e-3)


def _most_at_once(times, window, cap):
    """The most of ``times`` (sorted) that fall in any ``window``-long span, up to ``cap``."""
    most, first = 0, 0
    for last, t in enumerate(times):
        while times[first] <= t - window:
            first += 1
        most = max(most, last - first + 1)
        if most >= cap:
            return cap
    return most


def _arc_pose(a, b, z, rise, ox=0.0):
    """The transform that lays :data:`UNIT_ARC` from ``a`` to ``b`` (shifted ``ox`` along x), at
    height ``z`` and rising ``rise`` above it halfway."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = math.hypot(dx, dy)
    c, s = (dx / span, dy / span) if span > 0 else (1.0, 0.0)
    span = max(span, 1e-6)
    return [c * span, -s, 0, a[0] + ox, s * span, c, 0, a[1], 0, 0, rise, z, 0, 0, 0, 1]


def _font(size):
    from PIL import ImageFont

    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def plate_image(text, width_m, height_m, px_per_m=80):
    """A nameplate as uint8 RGB, row 0 its north edge (as :func:`texture` hands a floor over):
    light text on a dark plate, as large as fits, or None without Pillow."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    w, h = int(round(width_m * px_per_m)), int(round(height_m * px_per_m))
    img = Image.new("RGB", (w, h), (34, 38, 44))
    draw = ImageDraw.Draw(img)
    size = int(h * 0.6)
    font = _font(size)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    if x1 - x0 > 0.94 * w:
        font = _font(max(int(size * 0.94 * w / (x1 - x0)), 8))
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    draw.text(((w - (x1 - x0)) / 2 - x0, (h - (y1 - y0)) / 2 - y0), text,
              fill=(238, 240, 242), font=font)  # fmt: skip
    return np.ascontiguousarray(np.asarray(img))


def texture(image):
    """A :class:`Floor` image (row 0 its south edge) as ``Lab.set_texture`` lays it on a quad
    from :func:`_quad`, which puts an image's row 0 at the quad's north edge."""
    import numpy as np

    return np.ascontiguousarray(image[::-1])


def project(pose, width, height, point):
    """Pixel ``(u, v)`` (v down) of the ground point ``point`` under the orbit ``pose``: the eye
    at ``distance`` from the centre, ``azimuth`` round from +x and ``elevation`` up, z up."""
    az, el = math.radians(pose["azimuth"]), math.radians(pose["elevation"])
    c = (pose["center.x"], pose["center.y"], pose["center.z"])
    d = pose["distance"]
    eye = (c[0] + d * math.cos(el) * math.cos(az), c[1] + d * math.cos(el) * math.sin(az),
           c[2] + d * math.sin(el))  # fmt: skip
    fwd = [(a - b) / d for a, b in zip(c, eye)]
    right = (fwd[1], -fwd[0], 0.0)  # fwd x z
    n = math.hypot(right[0], right[1]) or 1.0
    right = (right[0] / n, right[1] / n, 0.0)
    up = (right[1] * fwd[2], -right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
    p = (point[0] - eye[0], point[1] - eye[1], -eye[2])
    z = sum(a * b for a, b in zip(p, fwd))
    f = 0.5 * height / math.tan(math.radians(VFOV) / 2)
    return (0.5 * width + f * sum(a * b for a, b in zip(p, right)) / z,
            0.5 * height - f * sum(a * b for a, b in zip(p, up)) / z)  # fmt: skip


def fit(width, height, box, region, elevation=55.0, azimuth=-90.0, margin=0.96):
    """The orbit (``viewers.main.camera.orbit.*``) that shows the ground rectangle ``box``
    ``(x0, x1, y0, y1)`` inside ``region`` ``(u0, u1, v0, v1)``, pixels of a ``width`` x
    ``height`` view with v down, looking north at ``elevation`` degrees: a first guess at the
    orbit's centre, then a few rounds of projecting the box's corners (:func:`project`) and
    scaling and shifting until they fill ``margin`` of the region, centred."""
    x0, x1, y0, y1 = box
    u0, u1, v0, v1 = region
    e = math.radians(elevation)
    f = 0.5 * height / math.tan(math.radians(VFOV) / 2)
    s = margin * min((u1 - u0) / max(x1 - x0, 1e-6), (v1 - v0) / max((y1 - y0) * math.sin(e), 1e-6))
    pose = {"center.x": 0.5 * (x0 + x1), "center.y": 0.5 * (y0 + y1), "center.z": 0.0,
            "azimuth": azimuth, "elevation": elevation, "distance": f / s}  # fmt: skip
    for _ in range(12):
        pts = [project(pose, width, height, (x, y)) for x in (x0, x1) for y in (y0, y1)]
        us, vs = [p[0] for p in pts], [p[1] for p in pts]
        scale = margin * min((u1 - u0) / max(max(us) - min(us), 1e-6),
                             (v1 - v0) / max(max(vs) - min(vs), 1e-6))  # fmt: skip
        s = f / pose["distance"]  # pixels per metre at the centre
        du = 0.5 * (u0 + u1) - 0.5 * (min(us) + max(us))
        dv = 0.5 * (v0 + v1) - 0.5 * (min(vs) + max(vs))
        pose["center.x"] -= du / s
        pose["center.y"] += dv / (s * math.sin(e))
        pose["distance"] /= scale
        if abs(scale - 1.0) < 1e-3 and abs(du) < 0.5 and abs(dv) < 0.5:
            break
    return pose


class View:
    """Both arms' scenes: floors, nameplates, doors, robots, goals, tracks and packet arcs, and
    the camera's poses (:meth:`pose_for`)."""

    def __init__(self, host, demo, timelines, size=DEFAULT_SIZE, floors=None, plates=None,
                 carried=None):  # fmt: skip
        """``floors`` and ``plates`` (per arm, a run file's) stand in for the floors built from
        each arm's world and the nameplates drawn with Pillow. ``carried``: per arm and agent, the
        route-field cells it started with (:data:`EPISODES`), which the heat map can show."""
        from grl_snam.fog_scene import _style

        self.host, self.demo, self.timelines, self._style = host, demo, timelines, _style
        self.size = (max(int(size[0]), 64), max(int(size[1]), 64))
        self.floors = floors or [Floor(tl.spec, feed.world(base(demo), tl.spec))
                                 for tl in timelines]  # fmt: skip
        self.carried = carried
        f0 = self.floors[0]
        self.offsets = [k * (f0.x1 - f0.x0 + GAP) for k in range(len(timelines))]
        self.frame, self.risk_cache = 0, {}
        self.arc_slots = {}  # (node family, arm) -> {node index: the delivery it draws}
        self.arc_looks = {}  # arc node -> its (colour, line width)
        self.builds = ARC_BUILDS  # arc nodes this frame may still make
        self.coverage = base(demo) == "coverage"  # demo 2c: robots, moving goals, coverage
        self.bases = {}  # arm -> (the heat map's key, its floor image without overlays)
        self.shown = {}  # arm -> what its floor image on screen shows (:meth:`_floor_key`)
        self.tracks = {}  # (arm, agent) -> the track on screen, as (points, last point)
        self.pose, self.last_view = None, ("overview",)
        self.truth = {}  # demo 2c: ("truth", arm, the spills out) -> the true risk then
        if self.coverage:
            self._truth_ahead()
        self.sync_size(refit=False)
        lab = host.lab
        for k, (tl, floor, ox) in enumerate(zip(timelines, self.floors, self.offsets)):
            v, t, uv = _quad(floor.x0 + ox, floor.x1 + ox, floor.y0, floor.y1)
            lab.add_mesh(f"floor_{k}", v, t, color=(1.0, 1.0, 1.0), uvs=uv)
            lab.set_texture(f"floor_{k}", texture(floor.image(floor.truth)))
            if plates is not None:
                plate = plates[k]
            else:
                plate = plate_image(PLATES.get(tl.arm, label(tl.arm)), floor.x1 - floor.x0, PLATE)
            if plate is not None:
                v, t, uv = _quad(floor.x0 + ox, floor.x1 + ox, floor.y1 + 0.1,
                                 floor.y1 + 0.1 + PLATE, z=0.01)  # fmt: skip
                lab.add_mesh(f"plate_{k}", v, t, color=(1.0, 1.0, 1.0), uvs=uv)
                lab.set_texture(f"plate_{k}", plate)
            for name, door in tl.doors().items():
                cx, cy, r, hx, hy = door
                length = 2 * math.hypot(hx, hy) + 2 * r
                lab.add_mesh(f"door_{k}_{name}", *_box(length, 2 * r, 0.6), color=(0.55, 0.12, 0.1))
                host.scene.getGraphics(f"door_{k}_{name}").setTransform(HIDDEN)
            for i in range(2):
                colour = COLORS[i]
                lab.add_mesh(f"car_{k}_{i}", *_robot(*ROBOT), color=colour)
                lab.add_mesh(f"ring_{k}_{i}", *_annulus(feed_sensor_radius(), RING[0]),
                             color=colour)  # fmt: skip
                host.scene.getGraphics(f"ring_{k}_{i}").setTransform(HIDDEN)
                gx, gy = tl.spec["goals"][i]
                lab.add_mesh(f"goal_{k}_{i}", *_pyramid(0.35), color=colour)
                host.scene.getGraphics(f"goal_{k}_{i}").setTransform(
                    HIDDEN if self.coverage else _pose(gx + ox + (0.15 if i else -0.15), gy, 0.0,
                                                       z=0.45)  # fmt: skip
                )
            # The arc nodes the run will need at once, made now rather than as they come.
            for family, deliveries, colour in (("arc", tl.deliveries, ACCEPT),
                                               ("carc", tl.coverage, COVERAGE_ARC)):  # fmt: skip
                for j in range(_most_at_once([d[0] for d in deliveries], ARC_SECONDS, ARCS)):
                    name = f"{family}_{k}_{j}"
                    self._path(name, UNIT_ARC, colour, 1.0)
                    host.scene.getGraphics(name).setTransform(HIDDEN)
                    self.arc_looks[name] = (colour, 1.0)
        self.overview()

    # ── the camera ─────────────────────────────────────────────────────────────────────────

    def region(self):
        """Where the floors go: the window less the docked panels (pixels, v down)."""
        w, h = self.size
        work = h - MENU_PX
        return (8.0, (1.0 - RIGHT) * w - 8.0, MENU_PX + TOP * work + 8.0, h - BOTTOM * work - 8.0)

    def box(self, k=None):
        """The ground rectangle of arm ``k``'s floor and nameplate, or of both arms'."""
        f0 = self.floors[0]
        if k is None:
            return f0.x0, f0.x1 + self.offsets[-1], f0.y0, f0.y1 + 0.1 + PLATE
        ox = self.offsets[k]
        return f0.x0 + ox, f0.x1 + ox, f0.y0, f0.y1 + 0.1 + PLATE

    def pose_for(self, view):
        """The orbit for a tour's view: ``("overview",)``, ``("arm", k)`` or ``("spot", k, x, y,
        half_width)`` (in arm ``k``'s own coordinates), with an optional elevation last."""
        kind, rest = view[0], list(view[1:])
        self.last_view = tuple(view)
        if kind == "overview":
            box, elev = self.box(), (rest[0] if rest else 55.0)
        elif kind == "arm":
            box, elev = self.box(rest[0]), (rest[1] if len(rest) > 1 else 55.0)
        else:
            k, x, y, r = rest[:4]
            ox = self.offsets[k]
            box, elev = (x - r + ox, x + r + ox, y - 0.6 * r, y + 0.6 * r), (
                rest[4] if len(rest) > 4 else 60.0
            )
        return fit(*self.size, box, self.region(), elevation=elev)

    def set_pose(self, pose):
        self.pose = dict(pose)
        self.host.set_many(self.pose, prefix="viewers.main.camera.orbit")

    def sync_size(self, refit=True):
        """Follow the drawing surface's size, which a web page's canvas takes from the browser
        window (and a window from its user): when it changed, fit the last view again
        (:meth:`pose_for`) in the room the panels leave."""
        try:
            w, h = int(self.host.view.frameWidth()), int(self.host.view.frameHeight())
        except Exception:  # noqa: BLE001 - no renderer (headless) or an older pycvc_gl
            return
        if w < 64 or h < 64 or (w, h) == self.size:
            return
        self.size = (w, h)
        print(f"coph: the view is {w}x{h} pixels", file=sys.stderr, flush=True)
        if refit and self.pose is not None:
            self.set_pose(self.pose_for(self.last_view))

    def overview(self):
        """Both floors from the south at 55 degrees, in the room the docked panels leave.
        frame_bounds puts the camera in orbit mode (azimuth -60, elevation 30); the orbit's
        state keys then set the pose."""
        x0, x1, y0, y1 = self.box()
        self.host.frame_bounds((x0, y0, 0.0), (x1, y1, 1.0))
        self.set_pose(self.pose_for(("overview",)))

    # ── each frame ─────────────────────────────────────────────────────────────────────────

    def _path(self, name, points, colour, width):
        """(Re)draw the polyline ``name``."""
        scene = self.host.scene
        if scene.hasGraphics(name):
            scene.removeGraphics(name)
        self.host.lab.add_path(name, points, colour)
        self._style(scene, name, color=colour, mode="lines", line_width=width)

    def _heat(self, k, states):
        """Arm ``k``'s heat map now: ``(key, field)``, the key naming what the field is."""
        source = self.host.get("view.heat", "truth")
        floor = self.floors[k]
        if source.startswith("carried"):
            # what the agent carried in from an earlier episode; nothing when it carried none
            i = int(source[-1])
            key = ("carried", k, i)
            if key not in self.risk_cache:
                cells = self.carried[k] if self.carried else ()
                self.risk_cache[key] = floor.cells_field(cells[i] if i < len(cells) else ())
            return key, self.risk_cache[key]
        if source not in ("agent0", "agent1"):
            return ("truth",), floor.truth
        s = states[int(source[-1])]
        key = (k, s.agent, s.version, tuple(st["id"] for st in s.stages))
        if key not in self.risk_cache:
            if len(self.risk_cache) > 64:
                self.risk_cache.clear()
            self.risk_cache[key] = floor.agent_risk(s.stages)
        return key, self.risk_cache[key]

    def _base(self, k, states):
        """Arm ``k``'s floor image without overlays, remade only when its heat map changes."""
        key, field = self._heat(k, states)
        held = self.bases.get(k)
        if held is None or held[0] != key:
            held = self.bases[k] = (key, self.floors[k].base(field))
        return held[1]

    def draw(self, t, camera):
        host, lab, frame = self.host, self.host.lab, self.frame
        if frame % 15 == 0:
            self.sync_size()
        # Each frame does about the same work, so the run plays evenly: a floor's image is
        # redrawn only when what it shows changed, one arm's a frame (the arms take turns), and
        # one agent's track a frame.
        n = len(self.timelines)
        track = divmod(frame % (2 * n), 2)  # (arm, agent) whose track is redrawn this frame
        self.builds = ARC_BUILDS
        states = [[tl.state(i, t, track=(k, i) == track, smooth=True) for i in range(2)]
                  for k, tl in enumerate(self.timelines)]  # fmt: skip
        keys = [self._floor_key(k, tl, t, states[k]) for k, tl in enumerate(self.timelines)]
        stale = [k for k in range(n) if self.shown.get(k) != keys[k]]
        redraw = min(stale, key=lambda k: (k - frame) % n) if stale else None
        if redraw is not None:
            self.shown[redraw] = keys[redraw]
        for k, (tl, floor, ox) in enumerate(zip(self.timelines, self.floors, self.offsets)):
            self._rings(k, states[k], ox)
            if self.coverage:
                self._draw_coverage(k, tl, floor, ox, t, states[k], k == redraw, track)
                continue
            if k == redraw:
                overlays = []
                for s in states[k]:
                    colour = COLORS[s.agent]
                    for age, st in enumerate(sorted(s.stages, key=lambda x: -x["id"])):
                        overlays.append(
                            (floor.outline(st["bounds"]), colour, (0.9, 0.55, 0.3)[age % 3])
                        )
                image = floor.compose(self._base(k, states[k]), overlays)
                lab.set_texture(f"floor_{k}", texture(image))
            known = set().union(*(s.known for s in states[k]))
            for name, door in tl.doors().items():
                cx, cy, r, hx, hy = door
                node = host.scene.getGraphics(f"door_{k}_{name}")
                node.setTransform(
                    _pose(cx + ox, cy, math.atan2(hy, hx)) if door in known else HIDDEN
                )
            for s in states[k]:
                host.scene.getGraphics(f"car_{k}_{s.agent}").setTransform(
                    _pose(s.q[0] + ox, s.q[1], s.heading, z=0.02)
                )
                if (k, s.agent) == track:
                    self._track(k, s, ox)
            self._arcs(k, tl, t, ox)
        camera.update(self._follow_target(t))
        self.frame += 1

    def _floor_key(self, k, tl, t, states):
        """What arm ``k``'s floor image shows at ``t``: the heat map, each agent's stages (their
        outlines, and its own field's), and in demo 2c the cells covered and the spills. The
        image is redrawn only when this changes. (The agents' sensor rings are meshes of their
        own, :meth:`_rings`, so an agent moving does not change it.)"""
        heat = self.host.get("view.heat", "truth")
        stages = tuple((s.agent, s.version, tuple(st["id"] for st in s.stages)) for s in states)
        if not self.coverage:
            return heat, stages
        covered = tl.covered(t)  # each agent's covered cells only grow, so a count names them
        out, gone = tl.spills_at(t)
        return (heat, stages, int(covered[0].sum()), int(covered[1].sum()),
                tuple(s["id"] for s in out), tuple(s["id"] for s in gone))  # fmt: skip

    def _rings(self, k, states, ox):
        """Arm ``k``'s agents' sensor rings, under each agent while it is on its way."""
        for s in states:
            on = s.active and s.outcome is None
            self.host.scene.getGraphics(f"ring_{k}_{s.agent}").setTransform(
                _pose(s.q[0] + ox, s.q[1], 0.0, z=RING[1]) if on else HIDDEN
            )

    def _track(self, k, s, ox):
        """Agent ``s``'s track on arm ``k``, redrawn when it has grown or moved."""
        if len(s.track) < 2:
            return
        key = (len(s.track), tuple(s.q))
        if self.tracks.get((k, s.agent)) == key:
            return
        self.tracks[(k, s.agent)] = key
        step = max(1, len(s.track) // 400)
        pts = [(float(x) + ox, float(y), 0.05) for x, y in s.track[::step]]
        pts.append((s.q[0] + ox, s.q[1], 0.05))
        self._path(f"track_{k}_{s.agent}", pts, COLORS[s.agent], 2)

    # ── demo 2c ────────────────────────────────────────────────────────────────────────────

    def _truth_ahead(self):
        """Each arm's true risk for every set of spills out at once in its run, with its heat
        map's colours (``Floor.heat_layer``), computed before the run plays. The frame a spill
        comes or is cleaned then repaints only the floor about it; computing them then took that
        frame about 20 ms of CPython (more in a browser), and the robots stood still for it. A
        live run's later spills are computed when they come (:meth:`_coverage_heat`)."""
        for k, (tl, floor) in enumerate(zip(self.timelines, self.floors)):
            times = {0.0}
            for sp in tl.spills.values():
                times.update(
                    float(sp[key]) for key in ("time", "cleaned") if sp.get(key) is not None
                )
            last = None
            for t in sorted(times):
                field = self._coverage_heat(k, tl, t, None, source="truth")[1]
                if last is not None and last is not field:
                    floor.heat_window(last, field)  # the run's changes, in its order
                last = field

    def _coverage_heat(self, k, tl, t, states, source=None):
        """Arm ``k``'s heat map now (demo 2c): ``(key, field)``. The truth changes with the
        spills, so its key names the spills out at ``t``."""
        source = source or self.host.get("view.heat", "truth")
        floor = self.floors[k]
        if source in ("agent0", "agent1"):
            return self._heat(k, states)
        out, _ = tl.spills_at(t)
        key = ("truth", k, tuple(s["id"] for s in out))
        if key not in self.truth:
            self.truth[key] = field = tl.risk_at(floor.points, t)
            floor.heat_layer(field)
        return key, self.truth[key]

    def _draw_coverage(self, k, tl, floor, ox, t, states, redraw, track):
        """Arm ``k`` of demo 2c: its floor (who covered what, the spills) when ``redraw``,
        robots, goals, the track of ``track`` (an (arm, agent)) and both kinds of arcs."""
        host = self.host
        if redraw:
            covered = tl.covered(t)
            key, field = self._coverage_heat(k, tl, t, states)
            key = (key, int(covered[0].sum()), int(covered[1].sum()))
            held = self.bases.get(k)
            if held is None or held[0] != key:
                held = self.bases[k] = (key, floor.coverage_image(covered, field))
            overlays = []
            for s in states:
                colour = COLORS[s.agent]
                for age, st in enumerate(sorted(s.stages, key=lambda x: -x["id"])):
                    overlays.append((floor.outline(st["bounds"], 1.0), colour,
                                     (0.6, 0.35, 0.2)[age % 3]))  # fmt: skip
            out, gone = tl.spills_at(t)
            for sp in out:
                overlays.append(
                    (floor.ring((sp["x"], sp["y"]), 2 * sp["sigma"], 2.0), SPILL_RING, 0.9)
                )
            for sp in gone:
                overlays.append((floor.ring((sp["x"], sp["y"]), 0.25, 2.0), CLEANED_RING, 0.9))
            if self.demo == SITES and self.carried:  # the sites the cleaner started from
                for x, y, _ in self.carried[k][0]:
                    overlays.append((floor.ring((x, y), SITE_RADIUS, 3.0), SITE_RING, 0.9))
            host.lab.set_texture(f"floor_{k}", texture(floor.compose(held[1], overlays)))
        for s in states:
            host.scene.getGraphics(f"car_{k}_{s.agent}").setTransform(
                _pose(s.q[0] + ox, s.q[1], s.heading, z=0.02)
            )
            g = tl.goal(s.agent, t)
            node = host.scene.getGraphics(f"goal_{k}_{s.agent}")
            if g is None or s.outcome is not None:
                node.setTransform(HIDDEN)
            else:
                (gx, gy), lift = g[0], 0.45 + 0.12 * s.agent
                node.setTransform(_pose(gx + ox, gy, 0.0, z=lift))
            if (k, s.agent) == track:
                self._track(k, s, ox)
        self._arcs(k, tl, t, ox)
        self._coverage_arcs(k, tl, t, ox)

    def _coverage_arcs(self, k, tl, t, ox):
        """Demo 2c's coverage messages, as low cyan arcs from where the sender was to the
        receiver, at delivery (CoPH's field packets keep their own, higher arcs)."""

        def shape(delivery):
            when, sender, receiver, identity, nbytes, a, _ = delivery
            b = tl.state(receiver, when).q
            rise = 0.2 + 0.06 * math.dist(a, b)
            return a, b, 0.2, rise, COVERAGE_ARC, min(6.0, 1.0 + nbytes / 600.0)

        recent = tl.coverage_between(t - ARC_SECONDS, t)[-ARCS:]
        self._arc_slots("carc", k, recent, shape, ox)

    def _follow_target(self, t):
        s = self.timelines[-1].state(0, t, smooth=True)
        return (s.q[0] + self.offsets[-1], s.q[1], 0.0)

    def _arcs(self, k, tl, t, ox):
        """CoPH's field packets, as arcs from where the packet was sent to the receiver, at
        delivery: accepted ones in one colour, rejected ones in another."""

        def shape(delivery):
            when, sender, receiver, identity, nbytes, accepted, _ = delivery
            a = tl.packets[identity][2]
            b = tl.state(receiver, when).q
            rise = 0.4 + 0.12 * math.dist(a, b)
            colour = ACCEPT if accepted else REJECT
            return a, b, 0.3, rise, colour, min(8.0, 1.0 + nbytes / 4000.0)

        recent = tl.deliveries_between(t - ARC_SECONDS, t)[-ARCS:]
        self._arc_slots("arc", k, recent, shape, ox)

    def _arc_slots(self, family, k, recent, shape, ox):
        """Arm ``k``'s arcs for the ``recent`` deliveries, in the nodes ``{family}_{k}_{j}``. A
        delivery keeps the node it was first put in until it leaves ``recent``; a node, once
        made, is only moved (:data:`UNIT_ARC`, placed by its transform) and recoloured, so a new
        delivery costs a transform rather than a new path. A frame makes at most
        :data:`ARC_BUILDS` nodes (:attr:`builds`), a later frame the rest. ``shape`` gives a
        delivery's arc: its ends, base height, rise, colour and line width."""
        scene = self.host.scene
        slots = self.arc_slots.setdefault((family, k), {})  # node index -> (identity, time)
        wanted = {(d[3], d[0]): d for d in recent}
        for j, key in list(slots.items()):
            if key not in wanted:
                scene.getGraphics(f"{family}_{k}_{j}").setTransform(HIDDEN)
                del slots[j]
        drawn = set(slots.values())
        free = [j for j in range(ARCS) if j not in slots]
        for key, delivery in wanted.items():
            if key in drawn:
                continue
            if not free:
                break
            name = f"{family}_{k}_{free[0]}"
            a, b, z, rise, colour, width = shape(delivery)
            look = self.arc_looks.get(name)
            if look is None:
                if self.builds <= 0:
                    break
                self.builds -= 1
                self._path(name, UNIT_ARC, colour, width)
            elif look != (colour, width):
                self._style(scene, name, color=colour, line_width=width)
            self.arc_looks[name] = (colour, width)
            scene.getGraphics(name).setTransform(_arc_pose(a, b, z, rise, ox))
            slots[free.pop(0)] = key


def _robot(radius, height, segments=24):
    """A round omnidirectional robot: a disc ``radius`` wide and ``height`` tall, base at z = 0,
    with a small bump at its front (+X) to show which way it is going."""
    v, t = [], []
    for z in (0.0, height):
        v += [0.0, 0.0, z]
        for k in range(segments):
            a = 2 * math.pi * k / segments
            v += [radius * math.cos(a), radius * math.sin(a), z]
    top = segments + 1
    for k in range(segments):
        a, b = 1 + k, 1 + (k + 1) % segments
        t += [0, b, a, top, top + a, top + b, a, b, top + b, a, top + b, top + a]
    base = len(v) // 3  # the bump: a box at the front of the top
    bx0, bx1, hy, z0, z1 = 0.45 * radius, 0.9 * radius, 0.12 * radius, height, height + 0.04
    v += [bx0, -hy, z0, bx1, -hy, z0, bx1, hy, z0, bx0, hy, z0,
          bx0, -hy, z1, bx1, -hy, z1, bx1, hy, z1, bx0, hy, z1]  # fmt: skip
    t += [base + i for i in (4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7,
                             6, 3, 0, 4, 3, 4, 7)]  # fmt: skip
    return [float(x) for x in v], t


def _annulus(radius, width, segments=64):
    """A flat ring about the origin at z = 0, ``width`` wide, centred on ``radius``: an agent's
    sensor range, moved with the agent instead of painted into its floor's image."""
    r0, r1 = radius - width / 2, radius + width / 2
    v, t = [], []
    for k in range(segments):
        a = 2 * math.pi * k / segments
        v += [r0 * math.cos(a), r0 * math.sin(a), 0.0, r1 * math.cos(a), r1 * math.sin(a), 0.0]
    for k in range(segments):
        i, o, i2, o2 = 2 * k, 2 * k + 1, 2 * ((k + 1) % segments), 2 * ((k + 1) % segments) + 1
        t += [i, o, o2, i, o2, i2]
    return [float(x) for x in v], t


def _pyramid(size):
    s = size
    v = [
        0.0,
        0.0,
        -s,
        -s / 2,
        -s / 2,
        0.0,
        s / 2,
        -s / 2,
        0.0,
        s / 2,
        s / 2,
        0.0,
        -s / 2,
        s / 2,
        0.0,
    ]
    return v, [0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4, 1, 2, 3, 1, 3, 4]


def feed_sensor_radius():
    from grl_snam.coph.timeline import CFG

    return CFG.sensor_radius


# ── the walkthrough ────────────────────────────────────────────────────────────────────────────


@dataclass
class Step:
    """One step of a tour: show ``caption``, move the camera to ``view`` (:meth:`View.pose_for`)
    over ``move`` seconds, set the heat map and what the Learning window shows (``learn`` =
    (agent, show), or None to leave it), play to ``until`` (simulated seconds) at ``speed``, then
    hold ``hold``
    seconds. The run never stops: during the camera move and the hold it plays on at ``idle``
    (a frozen picture reads as a hang); at the episode's end the camera drifts instead.

    A step plays in real time (``speed`` 1, on the world clock as every demo does) or slower, for
    a moment worth watching; never faster, so what the presenter shows is how fast the robots
    are."""

    caption: str
    view: tuple = ("overview",)
    until: float | None = None
    speed: float = 1.0
    hold: float = 3.0
    heat: str = "truth"
    learn: tuple | None = None
    move: float = 1.5
    idle: float = 0.5


#: How far apart (m) two agents of an arm count as passing through each other.
OVERLAP = 0.3


def passing(timeline):
    """When the two agents of an arm pass closest while both drive, if they come within
    :data:`OVERLAP` (the reference models no contact between agents, so they pass through each
    other), else None."""
    a, b = timeline.agents
    a.index()
    best = (math.inf, None)
    for t, x, *_ in a.poses:
        sa, sb = timeline.state(0, t), timeline.state(1, t)
        if not (sa.active and sb.active) or sa.outcome or sb.outcome:
            continue
        d = math.dist(sa.q, sb.q)
        if d < best[0]:
            best = (d, t)
    return best[1] if best[0] < OVERLAP else None


def overlapping(timelines, t):
    """The labels of the arms whose two driving agents are within :data:`OVERLAP` at ``t``."""
    out = []
    for tl in timelines:
        s = [tl.state(i, t) for i in range(2)]
        if all(x.active and x.outcome is None for x in s) and math.dist(s[0].q, s[1].q) < OVERLAP:
            out.append(tl.label)
    return out


def _first(agent, kind=None, obstacle=None):
    """When ``agent`` first knew of an obstacle (of ``kind``, or ``obstacle``), else None."""
    agent.index()
    for t, k, o in agent.geometry:
        if (kind is None or k == kind) and (obstacle is None or tuple(o) == tuple(obstacle)):
            return t
    return None


def _finish(agent):
    o = agent.outcome
    return o["finish_time"] if o and o["success"] else None


def _turn_back(agent, start):
    """When ``agent`` first turned back west after driving east from ``start`` (s), else None."""
    agent.index()
    best = None
    for t, x, *_ in agent.poses:
        if t < start:
            continue
        if best is None or x[0] >= best[1]:
            best = (t, x[0])
        elif best[1] - x[0] > 0.3:
            return best[0]
    return None


def tour_steps(demo, timelines, seed, scene):
    """The walkthrough of the default arms (communication off on the left, CoPH on the right),
    with its times read from the episodes. A step never plays back to before the last one's end
    (an episode cut short by ``--steps`` lacks the later events)."""
    steps, end = _tour_steps(demo, timelines, seed, scene), 0.0
    for s in steps:
        if s.until is not None:
            s.until = end = max(s.until, end)
    return steps


def _known(tl, agent, spill):
    """When robot ``agent`` of arm ``tl`` first believed the floor wet within 1 m of ``spill``
    after it appeared, and from where ("sensed" or "told"); (None, None) if it never did."""
    for t, xy, kind, source in tl.knowledge[agent]:
        if (
            kind == "wet"
            and t >= spill["time"] - 1e-9
            and math.dist(xy, (spill["x"], spill["y"])) <= 1.0
        ):
            return t, source
    return None, None


def _coverage_tour(timelines, seed):
    """Demo 2c's walkthrough, its times read from the episodes (three arms, or two)."""
    places = PLACES.get(len(timelines), tuple(str(k) for k in range(len(timelines))))
    first = timelines[0]
    spills = sorted((s for s in first.spills.values() if "time" in s), key=lambda s: s["time"])
    ends = [tl.duration if not tl.metrics else _metric(tl, "end") for tl in timelines]
    covers = [_metric(tl, "time_to_cover") for tl in timelines]
    right = len(timelines) - 1
    steps = [
        Step(
            "Demo 2c. Two robots clean a floor of 8 x 6 one-metre blocks while spills appear. "
            "The cleaner (orange, risk weight 0.25) mops spills; the avoider (blue, risk weight 6) "
            "vacuums and keeps off wet floor. Each prices the spill field at its own weight, as "
            "the hazard demo's scout and carrier do. "
            + " ".join(f"{p.capitalize()}: {SAYS.get(tl.arm, tl.label)}."
                       for p, tl in zip(places, timelines))  # fmt: skip
            + " The floor shows who covered what: orange, blue, and purple where both did.",
            hold=7.0,
            idle=0.25,
        ),
        Step(
            f"{places[0].capitalize()}, with no communication, each robot sets out to cover the "
            "whole floor itself. Where they share coverage, each tells the other every 0.96 s "
            "where it has been and which lane it has claimed (the cyan arcs), and they split the "
            "floor between them.",
            until=14.0,
            hold=3.0,
        ),
    ]
    if spills:
        s0 = spills[0]
        when = ", ".join(f"{s['time']:.1f}" for s in spills)
        steps.append(Step(
            f"{s0['time']:.1f} s: a spill appears (red, ringed in blue) at ({s0['x']:.1f}, "
            f"{s0['y']:.1f}), the same in every arm. This seed has {len(spills)}, at {when} s. Only "
            "the cleaner can clean one, by driving onto it.",
            until=s0["time"] + 1.0,
            hold=3.0,
        ))  # fmt: skip
        known = [_known(tl, 0, s0) for tl in timelines]
        said = []
        for p, (t, source) in zip(places, known):
            if t is None:
                said.append(f"{p}, it never learns of it")
            else:
                how = "told by the avoider's field packet" if source == "told" else "by sensing it"
                said.append(f"{p}, at {t:.1f} s, {how}")
        latest = max([t for t, _ in known if t is not None] or [s0["time"] + 5.0])
        steps.append(Step(
            "The cleaner learns of the spill: " + "; ".join(said) + ". It turns to it at once.",
            view=("arm", right),
            until=min(latest + 1.5, max(ends)),
            hold=3.5,
        ))  # fmt: skip
        cleaned = [tl.spills.get(s0["id"], {}).get("cleaned") for tl in timelines]
        done = [c for c in cleaned if c is not None]
        steps.append(Step(
            "Spill cleaned: " + "; ".join(
                f"{p} at {c:.1f} s ({c - s0['time']:.1f} s after it appeared)" if c is not None
                else f"{p} not yet" for p, c in zip(places, cleaned)) + ".",
            until=max(done) + 1.0 if done else s0["time"] + 20.0,
            hold=3.0,
        ))  # fmt: skip
    wet = [_metric(tl, "avoider_wet_seconds") for tl in timelines]
    steps.append(Step(
        "The avoider keeps off wet floor: its router prices the spill field at its weight, 6, and "
        "its planner leaves wet blocks to the cleaner. Its time on wet floor in this run: "
        + ", ".join(f"{p} {w:.1f} s" for p, w in zip(places, wet)) + ".",
        until=min(c for c in covers + [max(ends)] if math.isfinite(c)),
        hold=3.0,
    ))  # fmt: skip
    cover = ", ".join(f"{p} {c:.1f} s" if math.isfinite(c) else f"{p} not covered"
                      for p, c in zip(places, covers))  # fmt: skip
    overlap = ", ".join(
        f"{p} {100 * _metric(tl, 'overlap'):.0f}%" for p, tl in zip(places, timelines)
    )
    steps.append(Step(
        f"The floor is covered: {cover}. Overlap, the floor both robots covered (purple): "
        f"{overlap}.",
        until=max(ends),
        hold=3.0,
    ))  # fmt: skip
    steps.append(Step(
        coverage_result(timelines, seed) + " The headline's measured line gives the paired seeds. "
        "Learning, right: the cleaner's held-out field loss at each update; the spills come and "
        "go, so its field against the truth moves with them.",
        learn=(0, "field"),
        hold=10.0,
    ))  # fmt: skip
    return steps


def _episodes_tour(timelines, seed, scene):
    """The walkthrough of :data:`EPISODES`: episode 1 on the left, episode 2 on the right."""
    first, second = timelines
    c = comparison("hazard", first, second)
    start = second.start(1)
    t_back = _turn_back(first.agents[1], first.start(1)) or 43.0
    done = [_finish(tl.agents[1]) or tl.duration for tl in timelines]
    scout = _finish(first.agents[0]) or 36.0
    cost = c["carrier_cost"] if c else (math.nan, math.nan)
    return [
        Step(
            f"Hazard ('{scene}') across episodes: the same crossing twice, and nothing passes "
            "between the robots in either. Left: episode 1, the carrier (blue, risk weight 6) "
            "starts from nothing. Right: episode 2, it starts from the route field its own CoPH "
            "learner fitted in episode 1. The floors show that carried field: none on the left; "
            "on the right, the hazard where the carrier met it (red).",
            heat="carried1",
            hold=7.0,
            idle=0.25,
        ),
        Step(
            f"The scout (orange, risk weight 0.25) drives straight through the hazard in both "
            f"episodes and arrives at {scout:.1f} s. It shares nothing with the carrier.",
            heat="truth",
            until=start - 2.0,
            hold=2.5,
        ),
        Step(
            f"{start:.0f} s: the carrier leaves. Right, in episode 2, its router prices the "
            "hazard it carried in at its own risk weight, 6, and it takes the north corridor "
            "from the start.",
            view=("arm", 1),
            heat="carried1",
            until=start + 10.0,
            hold=3.0,
        ),
        Step(
            "Left, in episode 1, the carrier knows nothing of the hazard. Its own field r (now "
            f"on the floors) picks the hazard up only once it drives in, and it turns back at "
            f"{t_back:.1f} s. That is the field episode 2 starts from.",
            view=("arm", 0),
            heat="agent1",
            until=t_back + 3.0,
            hold=3.0,
        ),
        Step(
            f"Right: in episode 2 the carrier arrives at {done[1]:.1f} s.",
            until=done[1] + 0.5,
            hold=2.0,
        ),
        Step(
            f"Left: in episode 1 it arrives at {done[0]:.1f} s, after the way back.",
            until=done[0],
            hold=2.0,
        ),
        Step(
            f"The carrier's cost (time + risk) is {cost[0]:.1f} in episode 1 and {cost[1]:.1f} "
            "in episode 2, and episode 3 repeats episode 2. Within one episode, the scout's "
            "shared field gives the carrier 83.8 (the hazard demo); here it gets there from "
            "its own memory, with nothing shared. Learning, right: the carrier's held-out field "
            "loss at each update.",
            learn=(1, "field"),
            hold=10.0,
        ),
    ]


def _sites_events(timelines, sites):
    """:data:`SITES`' events in time order, as (time, caption): each spill appearing, each arm
    cleaning it (together when they did so within 0.5 s of each other) and the floor covered."""
    places = ("left", "right")
    spills = sorted((s for s in timelines[0].spills.values() if "time" in s),
                    key=lambda s: s["time"])  # fmt: skip
    events = []
    for n, sp in enumerate(spills, 1):
        near = min((math.dist((sp["x"], sp["y"]), s) for s in sites), default=math.inf)
        where = "within 1 m of a site the cleaner remembered" if near <= 1.0 else "away from them"
        events.append((sp["time"], f"{sp['time']:.1f} s: spill {n} of {len(spills)} appears at "
                                   f"({sp['x']:.1f}, {sp['y']:.1f}), {where}."))  # fmt: skip
        cleaned = [tl.spills.get(sp["id"], {}).get("cleaned") for tl in timelines]
        if None not in cleaned and abs(cleaned[0] - cleaned[1]) <= 0.5:
            c = max(cleaned)
            events.append((c, f"{c:.1f} s: spill {n} cleaned on both, {c - sp['time']:.1f} s "
                              "after it appeared."))  # fmt: skip
            continue
        for k, c in enumerate(cleaned):
            if c is None:
                continue
            other = cleaned[1 - k]
            still = (f" On the {places[1 - k]} it is still out." if other is None or other > c
                     else "")  # fmt: skip
            events.append((c, f"{c:.1f} s: spill {n} cleaned on the {places[k]}, "
                              f"{c - sp['time']:.1f} s after it appeared.{still}"))  # fmt: skip
    covers = [_metric(tl, "time_to_cover") for tl in timelines]
    if all(math.isfinite(c) for c in covers):
        c = max(covers)
        out = [n for n, sp in enumerate(spills, 1)
               if any((tl.spills.get(sp["id"], {}).get("cleaned") or math.inf) > c
                      for tl in timelines)]  # fmt: skip
        both = (f"{covers[0]:.1f} s: both floors are covered" if abs(covers[0] - covers[1]) <= 0.5
                else f"The floors are covered, left at {covers[0]:.1f} s and right at "
                f"{covers[1]:.1f} s")  # fmt: skip
        if out:
            which = ", ".join(str(n) for n in out)
            more = (f", with spill {which} still out. Now the cleaner on the right looks at the "
                    "sites it remembered, longest unseen first, where the one on the left patrols "
                    "the floor.")  # fmt: skip
        else:
            more = "."
        same = all(
            math.dist(timelines[0].state(0, t).q[:2], timelines[1].state(0, t).q[:2]) < 0.05
            for t in range(int(min(covers)))
        )
        if same:
            more += " Until now both cleaners drove the same route."
        events.append((c, both + more))
    return sorted(events, key=lambda e: e[0])


def _sites_tour(timelines, seed):
    """The walkthrough of :data:`SITES`: remembering nothing on the left, the sites on the right;
    its times and places read from the two episodes (:func:`_sites_events`)."""
    sites = [s[:2] for s in SITES_CARRY["robots"][0]["sites"]]
    ends = [tl.duration if not tl.metrics else _metric(tl, "end") for tl in timelines]
    places = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in sites)
    steps = [
        Step(
            "Spills that recur. Each series has four leak sites, and each episode's three spills "
            f"come at three of them, at new times. This is series {SITES_SERIES}'s episode "
            f"{SITES_EPISODE}, twice, on the same spills, with coverage messages on in both. Left: "
            "the team remembers nothing. Right: the cleaner (orange) starts from the places its "
            f"own CoPH route field read wet in episodes 1-4, {len(sites)} sites (magenta rings): "
            f"{places}.",
            hold=8.0,
            idle=0.25,
        ),
        Step(
            "On the right the cleaner has two rules for the sites. Until it has found as many "
            "spills as last time, it starts each coverage run toward the remembered site it has "
            "gone longest without seeing; and once its floor is covered, it looks at the sites "
            "instead of patrolling. The avoider (blue) covers as it would in both.",
            until=10.0,
            hold=3.0,
        ),
    ]
    for t, caption in _sites_events(timelines, sites):
        steps.append(Step(caption, until=min(t + 1.0, max(ends)), hold=3.0))
    steps.append(Step(
        sites_result(timelines, seed) + " Over the published run's 24 series, from episode 2 on, "
        "remembering the sites made the team 7.7 ± 5.3 s faster; this series is one of the "
        "clearest (the headline's measured line has the rest).",
        hold=12.0,
    ))  # fmt: skip
    return steps


def _tour_steps(demo, timelines, seed, scene):
    if demo == EPISODES:
        return _episodes_tour(timelines, seed, scene)
    if demo == SITES:
        return _sites_tour(timelines, seed)
    if demo == "coverage":
        return _coverage_tour(timelines, seed)
    off, on = timelines
    c = comparison(demo, off, on)
    if demo == "crossing":
        doors = {name: tuple(d) for name, d in on.doors().items()}
        middle, north = doors["middle"], doors["north"]
        t_sense = _first(on.agents[1], obstacle=middle) or 4.0
        t_told = _first(on.agents[0], "received_geometry", middle) or t_sense
        t_north = _first(on.agents[0], obstacle=north) or 21.0
        t_north_told = _first(on.agents[1], "received_geometry", north) or t_north
        t_off_middle = _first(off.agents[0], obstacle=middle) or 25.0
        t_off_north1 = _first(off.agents[1], obstacle=north) or 41.0
        t_off_north0 = _first(off.agents[0], obstacle=north) or 62.0
        on_done = [_finish(a) or on.duration for a in on.agents]
        off_done = [_finish(a) or off.duration for a in off.agents]
        s = c["saving"] if c else (math.nan, math.nan)
        t_pass, t_pass_off = passing(on), passing(off)
        steps = [
            Step(
                "Crossing. Agent 0 (orange) starts in the west and agent 1 (blue) in the east, "
                "each bound for the other's start. Two doors in the corridor maze are shut, and "
                "neither agent knows where. Left: communication off. Right: CoPH, each agent "
                "sending what it senses to the other. Same seed, same code.",
                hold=6.0,
                idle=0.25,
            ),
            Step(
                f"{t_sense:.1f} s: agent 1 senses the middle door beside its start, in both arms. "
                f"On the right its packet (the green arc) reaches agent 0 at {t_told:.1f} s, and "
                "agent 0 turns north before it has seen the door.",
                view=("arm", 1),
                until=t_told + 1.2,
                speed=0.5,
                hold=3.0,
            ),
            Step(
                f"Right: agent 0 meets the north door at {t_north:.1f} s and says so; agent 1, "
                f"told at {t_north_told:.1f} s, turns back before reaching it. Both now take the "
                "south corridor.",
                view=("arm", 1),
                until=t_north_told + 0.6,
                hold=3.0,
            ),
            Step(
                f"Left, with no communication: agent 0 finds the middle door itself at "
                f"{t_off_middle:.1f} s and turns back, while agent 1 heads for the north door "
                "that agent 0 on the right has already reported.",
                view=("arm", 0),
                until=t_off_middle + 3.0,
                hold=3.0,
            ),
            Step(
                f"Left: agent 1 finds the north door at {t_off_north1:.1f} s, and agent 0 finds "
                f"it too at {t_off_north0:.1f} s. Each pays for every dead end itself.",
                until=t_off_north0 + 0.5,
                hold=1.0,
            ),
        ]
        if t_pass is not None:
            q = on.state(0, t_pass).q
            steps.append(
                Step(
                    f"Right, at {t_pass:.1f} s: the two agents pass through each other on the "
                    "south corridor. CoPH-Stagewise models no contact between agents: each senses "
                    "only the walls, the doors and the risk, so neither sees the other.",
                    view=("spot", 1, q[0], q[1], 3.0),
                    until=t_pass + 1.5,
                    speed=0.5,
                    hold=2.5,
                    move=1.0,
                )
            )
        left = (
            f"its agents pass through each other at {t_pass_off:.1f} s too, and "
            if t_pass_off is not None
            else ""
        )
        steps += [
            Step(
                f"Right: both arrive, at {on_done[0]:.1f} and {on_done[1]:.1f} s. Left: "
                f"{left}they arrive at {off_done[0]:.1f} and {off_done[1]:.1f} s.",
                until=max(off_done),
                hold=2.5,
            ),
            Step(
                f"This seed ({seed}): sharing saves agent 0 {s[0]:.1f} m and agent 1 {s[1]:.1f} m "
                f"(team {s[0] + s[1]:.1f} m). The reference's own result, over 2 seeds x 4 arms "
                "with 16/16 goals, is the 27.1 m in the headline. Learning, right: agent 0's "
                "held-out field loss at each update and the gate's threshold, which no update "
                "comes near.",
                learn=(0, "field"),
                hold=10.0,
            ),
        ]
        return steps
    t_rx = min((d[0] for d in on.deliveries if d[2] == 1), default=26.0)
    start = on.start(1)
    t_back = _turn_back(off.agents[1], start) or 41.0
    on_done, off_done = _finish(on.agents[1]) or on.duration, _finish(off.agents[1]) or off.duration
    scout = _finish(on.agents[0]) or 36.0
    cost = c["carrier_cost"] if c else (math.nan, math.nan)
    return [
        Step(
            f"Hazard ('{scene}'). A graded hazard (red) lies across the middle corridor. The "
            "scout (orange, risk weight 0.25) crosses first; the carrier (blue, risk weight 6) "
            f"leaves the same start {start:.0f} s later for the same goal. Left: communication "
            "off. Right: the scout shares its graded field.",
            hold=6.0,
            idle=0.25,
        ),
        Step(
            "The scout drives straight through: at its risk weight the hazard costs it little. "
            "The floors now show the scout's own fitted field r, which picks the hazard up as "
            "the scout passes. On the right, the scout sends what it has fitted to the carrier.",
            heat="agent0",
            until=start - 2.0,
            hold=2.5,
        ),
        Step(
            f"Right: the scout's packets reach the carrier at {t_rx:.1f} s, before the carrier "
            "has sensed anything. Its router prices the scout's field at the carrier's own risk "
            "weight, 6, and it takes the north corridor.",
            view=("arm", 1),
            until=t_rx + 6.0,
            hold=3.0,
        ),
        Step(
            "Left, with no communication: the carrier knows nothing of the hazard. Its own "
            "field r (now on the floors) picks the hazard up only once it drives in, and it "
            f"turns back at {t_back:.1f} s.",
            view=("arm", 0),
            heat="agent1",
            until=t_back + 3.0,
            hold=3.0,
        ),
        Step(
            f"The scout arrived at {scout:.1f} s in both arms. Right: the carrier arrives at "
            f"{on_done:.1f} s.",
            until=on_done + 0.5,
            hold=2.0,
        ),
        Step(
            f"Left: the carrier arrives at {off_done:.1f} s, after the way back.",
            until=off_done,
            hold=2.0,
        ),
        Step(
            f"This run: the carrier's cost (time + risk) is {cost[0]:.1f} with communication off "
            f"and {cost[1]:.1f} with the shared field. The reference's result over 4 scenes x 8 "
            "arms is the worst case in the headline, 4.6 against 68.1. Its arm without receiver "
            "fitting ties at 4.6: the carrier routes on the scout's field either way, so what its "
            "own fit of that field adds is not established.",
            learn=(1, "field"),
            hold=10.0,
        ),
    ]


def _lerp_pose(a, b, f):
    out = {}
    for k in b:
        x, y = a.get(k, b[k]), b[k]
        if k == "azimuth":
            y = x + ((y - x + 180.0) % 360.0 - 180.0)
        if k == "distance":  # zoom evenly
            out[k] = math.exp(math.log(max(x, 1e-6)) * (1 - f) + math.log(max(y, 1e-6)) * f)
        else:
            out[k] = x + (y - x) * f
    return out


class Tour:
    """Plays :func:`tour_steps` over the transport: ``view.tour`` on, it owns the play head, the
    camera, the heat map and what the Learning window shows; Next, Back and Restart
    (``tour_next``, ``tour_back``, ``tour_restart``) move between steps. Playing and Live stay on
    while it plays the run (a page opens playing, as every demo does): Playing off pauses it and
    Playing on resumes it. Walkthrough off, or a drag of the position slider, hands the run back.
    The Learning window stays open throughout; a step that names an agent picks what it shows.

    The heat map is the presenter's once they change it (:data:`CHOICES`): later steps leave it
    as the presenter set it, until Restart."""

    #: The view choices a step makes, which the presenter can take over.
    CHOICES = ("view.heat",)

    def __init__(self, host, view, transport, steps, *, demo, shots=None, close_at_end=False):
        self.host, self.view, self.transport, self.steps = host, view, transport, steps
        self.demo, self.shots, self.close_at_end = demo, shots, close_at_end
        self.want_shot = None
        self.chosen, self.taken = {}, set()  # what the tour last set; what the presenter took
        self.starts, t = [], 0.0
        for s in steps:
            self.starts.append(t)
            t = s.until if s.until is not None else t
        self.index, self.phase, self.phase_t, self.cam_from = -1, "done", 0.0, None
        host.on("tour_next", self.next)
        host.on("tour_back", self.back)
        host.on("tour_restart", self.restart)
        host.set("view.tour", "1")
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
        self.begin(0)

    def _notice(self):
        """Take note of a choice the presenter changed since the tour made it."""
        for key, value in self.chosen.items():
            if key not in self.taken and self.host.get(key) != value:
                self.taken.add(key)

    def _choose(self, key, value):
        """Make a step's choice, unless the presenter has taken it over."""
        if key in self.taken:
            return
        self.host.set(key, value)
        self.chosen[key] = self.host.get(key)

    def begin(self, i, seek=False):
        host, step = self.host, self.steps[i]
        self._notice()
        self.index, self.phase, self.phase_t = i, "move", 0.0
        if seek:
            self.transport.seek(self.starts[i], leave_live=False)
        host.set("view.tour", "1")
        host.set("play.playing", True)
        host.set("view.camera", "overview")
        self._choose("view.heat", step.heat)
        if step.learn:
            host.set("learn.agent", str(step.learn[0]))
            host.set("learn.show", step.learn[1])
        host.set("tour.step", f"Step {i + 1} of {len(self.steps)}")
        host.set("tour.caption", step.caption)
        self.cam_from = dict(self.view.pose or self.view.pose_for(("overview",)))
        self.cam_to = self.view.pose_for(step.view)

    def next(self):
        if self.index < 0:
            return
        step = self.steps[self.index]
        if step.until is not None:
            self.transport.seek(max(step.until, self.transport.t), leave_live=False)
        if self.index + 1 < len(self.steps):
            self.view.set_pose(self.cam_to)
            self.begin(self.index + 1)
        else:
            self._end()

    def back(self):
        if self.index >= 0:
            self.begin(max(self.index - 1, 0), seek=True)

    def restart(self):
        """Step 1 again, with the step's own choices back (the presenter's are dropped)."""
        self.chosen, self.taken = {}, set()
        self.begin(0, seek=True)

    def _end(self):
        self.phase = "done"
        self.host.set("tour.step", "End of the walkthrough")
        if self.close_at_end:
            self.host.request_close()

    @property
    def active(self):
        return self.phase != "done" and self.host.get_bool("view.tour")

    def frame(self, dt, head, live=False):
        """Before the transport's tick: advance the step; False when the tour is off (the
        transport plays the run itself). Playing off holds the step where it is. While a live run
        is short of a step's end the step waits for it; a finished run ends where it ends."""
        host = self.host
        if self.phase == "done":
            return False
        if not host.get_bool("view.tour"):
            return False
        self._notice()
        if self.transport.dragged:
            host.set("view.tour", "0")  # the presenter took the run back
            host.set("tour.step", "Walkthrough off: Restart or Next to resume")
            return False
        if not host.get_bool("play.playing"):
            return True  # paused: the run, the camera and the step all hold
        step = self.steps[self.index]
        self.phase_t += dt
        if self.phase == "move":
            self._idle(dt, step, head)
            f = min(self.phase_t / max(step.move, 1e-6), 1.0)
            self.view.set_pose(_lerp_pose(self.cam_from, self.cam_to, f * f * (3 - 2 * f)))
            if f >= 1.0:
                self.phase, self.phase_t = ("play" if step.until is not None else "hold"), 0.0
                if self.phase == "hold":
                    self._shot()
        elif self.phase == "play":
            until = step.until if live else min(step.until, head)
            t = self.transport.t
            if t >= until - 1e-9:  # reached, perhaps while idling: never seek back
                self.phase, self.phase_t = "hold", 0.0
                self._shot()
            else:
                self.transport.seek(min(until, t + dt * step.speed, head), leave_live=False)
        elif self.phase == "hold":
            if not self._idle(dt, step, head) and self.view.pose:
                pose = dict(self.view.pose)  # the episode is over: the camera drifts
                pose["azimuth"] = pose.get("azimuth", -90.0) + self.DRIFT * dt
                self.view.set_pose(pose)
            if self.phase_t >= step.hold:
                if self.index + 1 < len(self.steps):
                    self.begin(self.index + 1)
                else:
                    self._end()
        return True

    #: How fast the camera drifts round once the episode is over (degrees a second).
    DRIFT = 1.5

    def _idle(self, dt, step, head):
        """Play on at the step's ``idle`` during a camera move or a hold; False when the run
        cannot go further (its end, or a live run's newest boundary)."""
        t = self.transport.t
        if step.idle <= 0 or t >= head - 1e-9:
            return False
        self.transport.seek(min(t + dt * step.idle, head), leave_live=False)
        return True

    def _shot(self):
        if self.shots:
            self.want_shot = str(Path(self.shots) / f"{self.demo}_{self.index + 1:02d}.png")


class Recorder:
    """Every frame into an H.264 mp4, through ffmpeg's stdin."""

    def __init__(self, path, fps=FPS, ffmpeg=None):
        exe = ffmpeg or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
        if not exe:
            raise FileNotFoundError("--record needs ffmpeg: on PATH, in $FFMPEG, or --ffmpeg")
        self.path, self.fps, self.exe, self.proc, self.frames = str(path), fps, exe, None, 0
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)

    def write(self, rgb):
        rgb = rgb[: rgb.shape[0] // 2 * 2, : rgb.shape[1] // 2 * 2]  # yuv420p wants even sizes
        if self.proc is None:
            h, w = rgb.shape[:2]
            self.proc = subprocess.Popen(
                [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "pipe:0",
                 "-c:v", "libx264", "-preset", "medium",
                 "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        try:
            self.proc.stdin.write(rgb.tobytes())
        except (BrokenPipeError, OSError):
            raise RuntimeError(
                f"ffmpeg ({self.exe}) stopped reading frames for {self.path}: its message is above"
            ) from None
        self.frames += 1

    def close(self):
        if self.proc is None:
            return 0
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        code = self.proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg exited {code} writing {self.path}")
        return self.frames


#: The environment variable that hands ``walkthrough``'s pipe key to its tours.
RECORD_KEY = "GRL_SNAM_COPH_RECORD_KEY"
#: In a web page, the demo to show in place of the argument: the page's ``?demo=crossing`` or
#: ``?demo=hazard`` sets it (the page config's ``url_env``).
PAGE_DEMO = "GRL_SNAM_COPH_DEMO"


class PipeRecorder:
    """A tour's frames sent to the ``walkthrough`` process that started it (``--record-to``),
    whose single :class:`Recorder` makes one video of both tours: ffmpeg is then needed only
    to encode, not to join (cvcpkg's minimal build can't)."""

    def __init__(self, address):
        from multiprocessing.connection import Client

        self.conn = Client(address, authkey=bytes.fromhex(os.environ[RECORD_KEY]))
        self.path, self.frames = "the walkthrough's video", 0

    def write(self, rgb):
        import numpy as np

        rgb = np.ascontiguousarray(rgb[: rgb.shape[0] // 2 * 2, : rgb.shape[1] // 2 * 2])
        self.conn.send_bytes(np.asarray(rgb.shape[:2], np.int32).tobytes() + rgb.tobytes())
        self.frames += 1

    def close(self):
        self.conn.send_bytes(b"")
        self.conn.close()
        return self.frames


def relay(listener, recorder, proc):
    """Pass one tour's frames from its process ``proc`` (``PipeRecorder``) to ``recorder``,
    until it says it is done; ``proc``'s exit code. A tour that exits before it connects (a
    failure) ends the wait rather than hanging it."""
    import threading

    import numpy as np

    got = {}
    t = threading.Thread(target=lambda: got.setdefault("conn", listener.accept()), daemon=True)
    t.start()
    while t.is_alive() and proc.poll() is None:
        t.join(0.2)
    t.join(0.5)
    conn = got.get("conn")
    if conn is None:
        return proc.wait() or 1
    with conn:
        while True:
            try:
                msg = conn.recv_bytes()
            except EOFError:
                break
            if not msg:
                break
            h, w = (int(v) for v in np.frombuffer(msg[:8], np.int32))
            recorder.write(np.frombuffer(msg[8:], np.uint8).reshape(h, w, 3))
    return proc.wait()


def run_frames(host, args, tour=None, recorder=None, fps=FPS):
    """``_host.finish`` with a tour's shots and a recording: each frame steps ``1/fps`` of
    simulated time; a window is paced to it unless it records."""
    dt, pace, n = 1.0 / fps, host.mode == "window" and recorder is None, 0
    try:
        while not host.should_close():
            if args.frames and n >= args.frames:
                break
            t0 = time.perf_counter()
            try:
                host.step(dt)
            except KeyboardInterrupt:
                host.request_close()
                break
            if tour is not None and tour.want_shot:
                host.snapshot(tour.want_shot)
                tour.want_shot = None
            if recorder is not None:
                recorder.write(host.frame_rgb())
            n += 1
            if pace:
                rest = dt - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)
        if args.png and host.mode != "headless":
            host.snapshot(args.png)
        code = host.exit_code()
    finally:
        host.close()
        if recorder is not None:
            frames = recorder.close()
            print(f"grl_snam coph: {frames} frames ({frames / fps:.1f} s) in {recorder.path}",
                  flush=True)  # fmt: skip
    return code


# ── the port ───────────────────────────────────────────────────────────────────────────────────


def walkthrough(argv, args) -> int:
    """The crossing tour, then the hazard tour ('severe'), each in a process of its own, over
    the episodes under ``--from`` (``crossing/``, ``hazard/``); with ``--record``, one mp4."""
    root = Path(args.source or "runs/coph")
    passthrough, skip = [], {"walkthrough"}
    it = iter(argv)
    for a in it:  # drop the demo, --from and --record; pass the rest (window flags, --shots)
        if a in skip:
            continue
        if a in ("--from", "--record", "--scene"):
            next(it, None)
            continue
        if a.split("=")[0] in ("--from", "--record", "--scene"):
            continue
        passthrough.append(a)
    recorder = listener = None
    env = dict(os.environ)
    if args.record:  # one encoder here; each tour sends its frames (PipeRecorder)
        from multiprocessing.connection import Listener

        try:
            recorder = Recorder(args.record, ffmpeg=args.ffmpeg)
        except FileNotFoundError as e:
            print(f"grl_snam coph: {e}", file=sys.stderr)
            return 2
        key = os.urandom(32)
        listener = Listener(authkey=key)
        env[RECORD_KEY] = key.hex()
    code = 0
    try:
        for demo in ("crossing", "hazard"):
            cmd = [sys.executable, "-m", "grl_snam.ariadne", "coph", demo, "--tour",
                   "--from", str(root / demo), *passthrough]  # fmt: skip
            if demo == "hazard":
                cmd += ["--scene", "severe"]
            if listener is None:
                code = subprocess.call(cmd)
            else:
                proc = subprocess.Popen([*cmd, "--record-to", str(listener.address)], env=env)
                code = relay(listener, recorder, proc)
            if code:
                return code
    finally:
        if listener is not None:
            listener.close()
            frames = recorder.close()
            if not code:
                print(f"grl_snam coph: the walkthrough is in {args.record} ({frames} frames, "
                      f"{frames / FPS:.1f} s)", flush=True)  # fmt: skip
    return code


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _host.parse(argv, _args)
    sized = any(a.split("=")[0] in ("--width", "--height") for a in argv)
    if not sized:
        args.width, args.height = DEFAULT_SIZE
    if args.demo == "walkthrough":
        return walkthrough(argv, args)
    if args.mode != "window" and not any(a.split("=")[0] == "--frames" for a in argv):
        args.frames = 0  # headless and offscreen run to the end, not the host's default 30
    demo = args.demo
    if _host.BROWSER and os.environ.get(PAGE_DEMO) in DEMO_NAMES:
        demo = os.environ[PAGE_DEMO]  # the page's ?demo= (its config's url_env)
    if args.source:
        args.source = args.source.replace("{demo}", demo)
    played = bool(args.source) and args.source.endswith(runfile.SUFFIX)
    picked = tuple(a.strip() for a in args.arms.split(",")) if args.arms else None
    defaults = {EPISODES: EPISODE_ARMS, SITES: SITES_ARMS}.get(demo) or feed.DEFAULT_ARMS[demo]
    arms = picked or defaults
    if demo == EPISODES:
        args.scene = EPISODE_CHAIN[0]
    counts = (2, COVERAGE_ARMS) if demo == "coverage" else (2,)
    if len(arms) not in counts or len(set(arms)) != len(arms):
        words = " or ".join({2: "two", 3: "three"}[n] for n in counts)
        print(f"grl_snam coph: --arms takes {words} different arms", file=sys.stderr)
        return 2
    seed = args.seed if args.seed is not None else default_seed(demo)
    steps = args.steps or feed.DEFAULT_STEPS[base(demo)]
    if args.bake and played:
        print("grl_snam coph: --bake writes a run file from a run's episodes: --from a "
              "directory, not a run file", file=sys.stderr)  # fmt: skip
        return 2
    try:
        if played:
            scene_given = any(a.split("=")[0] == "--scene" for a in argv)
            source = Source.from_runfile(args.source, demo, picked, args.seed,
                                         args.scene if scene_given else None)  # fmt: skip
            arms = tuple(tl.arm for tl in source.timelines)
            seed, steps = source.run.seed, source.run.steps
            args.scene = source.run.scene or args.scene
        elif demo == SITES:
            if arms != SITES_ARMS or seed != SITES_SEED:
                raise ValueError(f"sites plays spill sites' {', '.join(SITES_ARMS)} on seed "
                                 f"{SITES_SEED}")  # fmt: skip
        elif demo == EPISODES:
            if arms != EPISODE_ARMS or seed != feed.DEFAULT_SEEDS["hazard"]:
                raise ValueError(f"episodes plays the hazard series' {', '.join(EPISODE_ARMS)} "
                                 f"on seed {feed.DEFAULT_SEEDS['hazard']}")  # fmt: skip
        else:
            for arm in arms:
                feed.job(demo, arm, seed, steps, args.scene)
    except (ValueError, FileNotFoundError) as e:
        print(f"grl_snam coph: {e}", file=sys.stderr)
        return 2
    if args.bake:
        root = args.source or args.out or str(Path("runs/coph") / demo)
        path = bake(args.bake, demo, arms, seed, steps, args.scene, root)
        print(f"grl_snam coph: wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return 0
    if args.tour and (arms != defaults or seed != default_seed(demo)):
        print("grl_snam coph: --tour follows the default arms and seed", file=sys.stderr)
        return 2
    if args.tour and args.mode == "headless":
        print("grl_snam coph: --tour draws: drop --headless", file=sys.stderr)
        return 2
    try:
        if not played and demo == EPISODES:  # the hazard series' episodes: never live
            root = args.source or args.out or str(Path("runs/coph") / demo)
            ensure_series(root, steps)
            source = Source.series(root)
        elif not played and demo == SITES:  # spill sites' episodes: never live either
            root = args.source or args.out or str(Path("runs/coph") / demo)
            ensure_sites(root, steps)
            source = Source.sites(root)
        elif not played:  # a run file's Source is read above
            if args.tour:
                root = args.source or args.out or str(Path("runs/coph") / demo)
                ensure_episodes(demo, arms, seed, steps, args.scene, root)
                source = Source.replay(demo, arms, seed, args.scene, root)
            elif args.source:
                source = Source.replay(demo, arms, seed, args.scene, args.source)
            else:
                source = Source.live(demo, arms, seed, steps, args.scene, args.out)
        if args.record_to:
            recorder = PipeRecorder(args.record_to)
        else:
            recorder = Recorder(args.record, ffmpeg=args.ffmpeg) if args.record else None
    except (ValueError, FileNotFoundError) as e:
        print(f"grl_snam coph: {e}", file=sys.stderr)
        return 2
    title = TITLES[demo] + (f" ('{args.scene}')" if base(demo) == "hazard" else "")
    print(f"coph: {demo}, {' beside '.join(arms)}, seed {seed} ({source.origin})",
          file=sys.stderr, flush=True)  # fmt: skip
    try:
        host = _host.open_host("coph.ari", "coph", args)
        drawn = host.mode != "headless"
        view = (
            View(host, demo, source.timelines, (args.width, args.height), source.floors,
                 source.plates, source.carried)  # fmt: skip
            if drawn
            else None
        )
        camera = _host.CameraSwitch(host, view.overview) if drawn else None
        if drawn:
            _host.track_camera(host, length=2.0)
        transport = Transport(host, title)
        host.set("coph.demo", "coverage" if demo == SITES else demo)  # SITES: demo 2c's panels
        host.set("coph.measured", MEASURED.get(demo, ""))
        panels = Learning(host, demo, source.timelines, transport, source.learning)
        host.set("view.heat", args.heat)
        if args.at > 0:
            transport.t = args.at
            host.set("play.live", False)
        tour = None
        if args.tour:
            tour = Tour(
                host,
                view,
                transport,
                tour_steps(demo, source.timelines, seed, args.scene),
                demo=demo,
                shots=args.shots,
                close_at_end=bool(
                    args.record
                    or args.record_to
                    or args.shots
                    or host.mode not in ("window", "embedded")  # a page stays open
                ),
            )
        else:
            host.set("view.tour", "0")

        def _restart():  # the menu's Restart: the walkthrough's step 1 while one plays
            if tour is not None and tour.active:
                tour.restart()
            else:
                transport.restart()

        host.on("restart", _restart)
        world, said = WorldTime(), Said(host)

        @host.on_frame
        def _frame(dt):
            dt = world(dt)
            if not source.poll() and not drawn and source.live_running:
                time.sleep(0.02)  # headless frames are not paced: wait for the workers
            if source.error:
                print(f"grl_snam coph: {source.error}", file=sys.stderr, flush=True)
                host.request_close()
                return
            head = source.head()
            driven = tour is not None and tour.frame(dt, head, source.live_running)
            t = transport.tick(dt, head, source.live_running, driven=driven)
            publish(said, demo, source, t, seed, args.scene)
            panels.publish(source.timelines, t, source.finished and not source.live_running)
            if view is not None:
                view.draw(t, camera)
            if not drawn and source.finished and not source.live_running:
                host.request_close()

        if (tour is not None or recorder is not None) and not _host.BROWSER:
            code = run_frames(host, args, tour, recorder)
        else:  # a page runs the frames itself, a tour's included (it steps in _frame)
            code = _host.finish(host, args)
    finally:
        source.close()
    if args.log:
        meta = dict(demo=demo, arms=list(arms), seed=seed, steps=steps, origin=source.origin,
                    episodes=source.where,
                    scene=args.scene if base(demo) == "hazard" else None,
                    reference=REFERENCE[demo],
                    result=result_line(demo, source.timelines, seed, args.scene))  # fmt: skip
        _save(args.log, log_arrays(source.timelines, meta))
    arrived = goals(source.timelines)
    print(
        f"grl_snam coph: {demo} {', '.join(arms)}, seed {seed}: goals {arrived}/"
        f"{2 * len(arms)}, wall hits {collisions(source.timelines)}, "
        f"{contact_text(source.timelines)}; "
        f"{result_line(demo, source.timelines, seed, args.scene)}",
        flush=True,
    )
    if source.error:
        return 1
    if code:
        return code
    return 3 if arrived < args.min_goals else 0


def _save(path, arrays):
    import numpy as np

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    sys.exit(main())
