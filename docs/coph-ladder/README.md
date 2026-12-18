# Demo 2c's topology ladder: the results

The [CoPH guide](../coph-guide.md#the-topology-ladder) explains the floors, the references, the arms
and the measures. This page gives the ladder's results after demo 2c's give-way, avoidance and
spill-sensing fixes, and what they show.

- [LADDER.md](LADDER.md): the tables, with every arm on every floor.
- [ladder.json](ladder.json): the same numbers, with each measure's mean, interval, count and range.
- [references.json](references.json): the greedy and shortest routes on each floor, with their
  coverage curves.
- [floors/](floors/): a drawing of each floor, with its blocks, lanes, walls and the two starts.
- Earlier runs, kept as they were:
  - [router-fix/](router-fix/README.md): the run with the vendored router's waypoint fix, whose
    commonest failure was the robots holding each other up.
  - [first-run/](first-run/README.md): the first full run, with the analysis that found the
    router's defect.

| open | island | islands | rooms | aisles |
|---|---|---|---|---|
| ![open](floors/open.svg) | ![island](floors/island.svg) | ![islands](floors/islands.svg) | ![rooms](floors/rooms.svg) | ![aisles](floors/aisles.svg) |

## How it ran

The ladder covers five floors, four arms (`off`, `coverage`, `coverage_field` and
`coverage_frozen`) and ten seeds (81000-81009): 200 episodes of 2500 steps (300 s) each. All 200 ran
in one run on Windows, on 2026-12-18 from 12:29Z to 16:41Z, from a snapshot (`git archive`) of
commit b6ee54b. It used cvcpkg's Python 3.11.13, numpy 2.4.6 and torch 2.8.0 (CPU), with 18 workers
at below-normal priority.

```bash
python -m grl_snam.coph.coverage_ladder --out runs/ladder --workers 18
```

Each floor's `manifest.json` records the specs, the arm definitions, the configuration and a hash
of every source file. `LADDER.md` is rendered from `ladder.json`.

## What it shows

Ten seeds per arm. Intervals are 95 % t intervals: on the mean for each arm, and on the paired
difference for each comparison.

**No collisions.** In 200 episodes the robots never touched and never hit a wall. No robot's centre
came nearer a wall than 0.17 m, the router's clearance.

**199 of 200 episodes finished**: every block covered and every spill cleaned within 300 s. The
walled floors finished 159 of 160, against 131 in the router fix's run and 97 in the first run. With
coverage messages (`coverage`), episodes done out of 10:

| | open | island | islands | rooms | aisles |
|---|---|---|---|---|---|
| first run | 10 | 10 | 9 | 5 | 1 |
| router fix | 10 | 10 | 9 | 9 | 4 |
| now | 10 | 10 | 10 | 10 | 10 |

With coverage messages the robots took 1.17 to 1.36 times as long as the shortest routes on the open,
island, islands and aisles floors, and 1.50 times in the rooms. By 60 s they had covered:
- 79-81 % of the open, island and islands floors, against the shortest routes' 79-86 %;
- 64 % of the rooms, against 79 %;
- 62 % of the aisles, against 65 %.

**Sharing coverage is what helps.** Coverage messages against none, paired by seed:
- They cut the time to full coverage by 60 ± 17 s on the open floor, 51 ± 11 s on the island,
  51 ± 21 s on the islands, 55 ± 19 s in the rooms and 73 ± 27 s on the aisles (the 9 seeds where
  both arms covered it).
- They raised the share covered by 60 s on every floor, by 7 to 21 points.
- They cost 55-83 kB per episode.

Without them (`off`) the robots still tell each other their goals when one holds the other up, so
one can give way: 5 to 77 bytes per episode on average.

Adding field packets (`coverage_field`) cost 3.9-5.2 MB per episode, 63-73 times as much. It
measurably sped full coverage on no floor, and slowed it on the open floor by 11 ± 6 s and on the
island by 18 ± 8 s. On the aisles it shortened the task (covered and cleaned) by 25 ± 25 s, an
interval that only just excludes zero.

**Learning within an episode: the avoider keeps off wet floor; coverage is unchanged.** `coverage`
against `coverage_frozen` (CoPH's learners frozen), paired by seed:

| floor | time to full coverage (s) | covered by 60 s (points) | avoider on wet floor (s) |
|---|---|---|---|
| open | -3.5 ± 8.1 | +2 ± 4 | -3.2 ± 1.8 |
| island | +3.6 ± 8.6 | -3 ± 4 | -2.7 ± 3.0 |
| islands | -1.2 ± 8.1 | +1 ± 4 | -3.6 ± 3.5 |
| rooms | -14.6 ± 15.5 | 0 ± 3 | +0.6 ± 1.8 |
| aisles | +0.5 ± 6.9 | 0 ± 2 | -2.6 ± 4.0 |

Positive times mean learning was slower. Of the 45 paired intervals between the two arms (nine
measures on five floors; every episode of both arms finished, so the share done can't differ), four
exclude zero. About two would by chance.
- Two are the avoider's time on wet floor, on the open floor and the islands. On the open floor and
  the island, no avoider whose learner fitted CoPH's risk field (`off`, `coverage`,
  `coverage_field`) ever stood on wet floor: 0 s in all 60 episodes. With the learners frozen it did
  for 3.2 ± 1.8 s and 2.7 ± 3.0 s an episode.
- The other two are one measure, the distance to full coverage in the rooms, in metres and as a
  multiple of the shortest routes': 4.3 ± 4.1 m shorter with learning.

Yi Wang's answer (2026-12-09) put "progressively" on the time scale of episodes, which a single
episode doesn't test. Carrying the learners from one episode to the next is step 2
(CVC-Lab/GRL-SNAM#251).

**Against the router fix's run.** Paired by seed, counting a floor left uncovered as 300 s:
- On the aisles, full coverage came 60 ± 24 s sooner without coverage messages, 76 ± 54 s sooner
  with them, and 71 ± 52 s sooner with the learners frozen. With field packets it came 36 ± 44 s
  sooner, an interval that includes zero.
- In the rooms it came 5 to 36 s sooner on average in every arm, with intervals that include zero.
- On the island and the islands every arm was within 4 s of that run.
- On the open floor the three arms with coverage messages were within 3 s of that run. Without
  them (`off`) full coverage came 16 ± 16 s later.
  - Without messages the avoider doesn't learn that a spill was cleaned, and it leaves wet floor
    to the cleaner. It now believes a node it read wet is dry only when it sees clean floor near
    where it read wet, so it skips those blocks until it passes close by. Before, a faint reading a
    metre or more away dried the node, often while the spill was still there.
  - After a spill was cleaned, the avoider went on believing nodes wet for 321 node-seconds an
    episode, against 109 before. The slowdown follows that only loosely (correlation 0.42 over the
    ten seeds), since the cleaner, which covers the floor as if alone, covers those blocks too.
  - With coverage messages the cleaner tells the avoider which nodes it has dried, so those arms
    are unchanged.

## What changed

Every fix since the router fix's run is in GRL-SNAM's coordination, sensing and safety code, or in
the vendored router and step guard. None is in CoPH's learning. CVC-Lab/GRL-SNAM#250 traces each
stalled episode to its cause.
- **Giving way.** The avoider gave way to the neighbouring node farthest from a stretch of the
  cleaner's line, which in a 1 m aisle could lie behind the cleaner. Now the robot giving way
  searches the lanes for the nearest node clear of the other's route to its goal, never by a lane
  that passes it. At an aisle's closed end the cleaner backs out instead. A robot that can't reach
  its node within 20 s gives up, and the next time the cleaner is asked first. A robot backing out
  for one with no way out keeps going when it loses sight of it.
- **Avoidance.** Two robots with a wall between them no longer move over to pass, which had pressed
  both against the wall.
- **The step guard** (VENDORED.md's local change 12, `guard_brake_path`). A robot pushed to a wall's
  0.17 m clearance braked until the horizon, since the guard wanted the step's end a stopping
  distance beyond the clearance in every direction. Now a wall must clear the swept step and the
  braking path after it, so the robot can slide along the wall.
- **The router** (local change 13, `route_rejoin`). A robot pushed past the corridor's edge, more
  than 0.65 m from the lane network, linked to no node and found no route. Now it gets a second pass
  that lets it head back in.
- **Spill sensing.** The sensor's coarse grid moves with the robot, so a node at a spill's edge
  read wet from one spot and dry from the next, and robots turned to it and away for the rest of
  the episode. Now a robot believes a node it thinks wet is dry only from within 0.5 m of it, or
  from clean floor (the background plus 0.015) within 0.54 m of where it read wet. That distance
  comes from the spill's shape: a wet reading has a spill's centre within 0.82 m, and a clean one
  has none within 1.37 m.
- **Spills across a wall.** A spill just past a wall read wet at the node across it. The cleaner
  went there, found it still wet, and tried it again at every step. Now a group of spill nodes the
  cleaner has tried in full waits while another has a node to try.

`FloorLearner` sets the three navigation keys (`route_snap_fallback`, `guard_brake_path` and
`route_rejoin`). Every other demo, the goldens and libcvc's parity cases are unchanged with them
unset.

## What still fails

- **One timeout**: the aisles, seed 81000, without coverage messages. The robots left 2 blocks
  uncovered, with no stall: each covers the floor as if alone, and on the aisles that took longer
  than 300 s. This seed also timed out without coverage messages in both earlier runs.
- **One stall of 10 s or more**: in the rooms, seed 81002 with the learners frozen, the cleaner was
  held by the avoider for 10.7 s. The episode finished.
- **Spills the cleaner never knew of**: 0 to 3 per arm and floor (`spills unseen`: the cleaner
  never believed a node within 1 m of the spill wet). In all but the one timeout, every spill was
  cleaned, so the cleaner's brush passed over these while it was on other work.
