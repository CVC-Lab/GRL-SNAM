# Demo 2c's topology ladder: the router fix's results

The [CoPH guide](../../coph-guide.md#the-topology-ladder) explains the floors, the references, the arms
and the measures. This page gives the ladder's results with the vendored router's waypoint fix, and
what they show.

> **Superseded.** This run's commonest failure was the robots holding each other up. Demo 2c's
> give-way, avoidance and spill sensing were then fixed, and all 200 episodes were run again. The
> [current results](../README.md) are that run. This page and its tables are kept as they were, for
> the router analysis and for comparison.

- [LADDER.md](LADDER.md): the tables, with every arm on every floor.
- [ladder.json](ladder.json): the same numbers, with each measure's mean, interval, count and range.
- [references.json](../references.json): the greedy and shortest routes on each floor, with their
  coverage curves.
- [floors/](../floors/): a drawing of each floor, with its blocks, lanes, walls and the two starts.
- [first-run/](../first-run/README.md): the first full run, before the router fix, with the analysis
  that found the router's defect.

| open | island | islands | rooms | aisles |
|---|---|---|---|---|
| ![open](../floors/open.svg) | ![island](../floors/island.svg) | ![islands](../floors/islands.svg) | ![rooms](../floors/rooms.svg) | ![aisles](../floors/aisles.svg) |

## How it ran

The ladder covers five floors, four arms (`off`, `coverage`, `coverage_field` and
`coverage_frozen`) and ten seeds (81000-81009): 200 episodes of 2500 steps (300 s) each. They come
from two runs on Windows. Both used cvcpkg's Python 3.11.13, numpy 2.4.6 and torch 2.8.0 (CPU), with
ten workers at below-normal priority.
- **The walled floors** (island, islands, rooms and aisles): 160 episodes from a snapshot
  (`git archive`) of commit 7aa85f9, which adds the router's waypoint fix. 154 of them ran on
  2026-12-12 from 10:13Z to 14:21Z. The other six were the fix's pilot, run earlier that day from
  the same snapshot: `coverage` in the rooms and on the aisles, seeds 81001, 81004 and 81005.
- **The open floor**: the first run's 40 episodes (2026-12-11, a snapshot of bc77c0e). The fix
  changes only a step where the router has found no way on, and no step in those 40 episodes had
  one. With the fix, seed 81000's four arms ran again and gave the same trajectories, events and
  messages. Only wall-clock timings differed, and the learners' saved navigation context, which
  gained the fix's key.

```bash
python -m grl_snam.coph.coverage_ladder --out runs/ladder --workers 10
```

Each floor's `manifest.json` records the specs, the arm definitions, the configuration and a hash
of every source file. This page's `ladder.json` joins the two runs' summaries: the open floor from
the first run and the walled floors from the second. `LADDER.md` is rendered from it.

## What it shows

Ten seeds per arm. Intervals are 95 % t intervals: on the mean for each arm, and on the paired
difference for each comparison.

**No collisions.** In 200 episodes the robots never touched and never hit a wall. Every failure
was the 300 s horizon running out with work left. No robot's centre came nearer a wall than
0.17 m, the router's clearance.

**The fix more than halves the walled floors' timeouts.** Across all four arms, 131 of the 160
walled-floor episodes finished, against 97 before the fix, and the timeouts fell from 63 to 29. No
stall began with the router finding no way on. With coverage messages (`coverage`), episodes done
out of 10:

| | open | island | islands | rooms | aisles |
|---|---|---|---|---|---|
| before the fix | 10 | 10 | 9 | 5 | 1 |
| with the fix | 10 | 10 | 9 | 9 | 4 |

The open floor's episodes are the same in both rows. The floors still get harder in the order the
ladder expected. Where the robots covered the floor, they took 1.20 to 1.45 times as long as the
shortest routes on the first four floors, and 1.73 times on the aisles (7 covered). By 60 s they
had covered:
- 79-81 % of the open, island and islands floors, against the shortest routes' 79-86 %;
- 64 % of the rooms, against 79 %;
- 60 % of the aisles, against 65 %.

**Sharing coverage is what helps.** Coverage messages against none, paired by seed:
- They cut the time to full coverage by 42 ± 14 s on the open floor, 48 ± 15 s on the island,
  54 ± 18 s on the islands and 50 ± 32 s in the rooms (the 7 seeds where both arms covered it).
- On the aisles, without them the robots covered the floor in 2 of 10 episodes and finished none.
  With them they covered it in 7 and finished 4, and covered 21 ± 10 points more of it by 120 s.
- They raised the share covered by 60 s on every floor, by 7 to 20 points.
- They cost 62-116 kB per episode.

Adding field packets (`coverage_field`) cost 3.8-6.7 MB per episode, 58-70 times as much. It
measurably sped coverage on no floor. On the island and in the rooms it slowed full coverage, by
16 ± 11 s and 16 ± 10 s. On the aisles it finished 8 of 10 episodes, against 4 with coverage messages alone. Paired
by seed, the share done differs by 40 ± 50 points, so ten seeds can't say whether that is real.

**Learning makes no measurable difference within an episode.** `coverage` against
`coverage_frozen` (CoPH's learners frozen), paired by seed:

| floor | time to full coverage (s) | covered by 60 s (points) |
|---|---|---|
| open | +1.7 ± 9.0 | +1 ± 4 |
| island | +8.3 ± 9.3 | -4 ± 4 |
| islands | -3.1 ± 11.8 | +1 ± 3 |
| rooms | -23.2 ± 31.0 (8 seeds) | +1 ± 3 |
| aisles | +4.9 ± 23.5 (5 seeds) | 0 ± 1 |

Positive times mean learning was slower. Of the 50 paired intervals between the two arms (ten
measures on five floors), one excludes zero, and only just: on the aisles, learning covered
3.2 points less by 120 s (interval -6.3 to -0.1). About one in twenty would by chance. Each robot's
learner updates about once a second, and CoPH's validation gate rejected 3.3 % or less of the
updates it judged. Yi Wang's answer (2026-12-09) put "progressively" on the time scale of episodes,
and this run doesn't test that. Whether anything should carry from one episode to the next is
step 2, and Aditya's call.

**What still fails.** 29 timeouts remain: 23 on the aisles, 5 in the rooms and 1 on the islands. In
the 160 walled-floor episodes the router never found no way on, at any step.
- In 16 a robot stalled for 10 s or more. Where its longest stall began:
  - 10 with the other robot within sensor range and the safety layer holding the robot back: 9 on
    the aisles and 1 in the rooms. Demo 2c's give-way rule did not clear these standoffs. That rule
    and the avoidance it backs are GRL-SNAM's, not CoPH's.
  - 4 with the router finding no route to the goal (`maze_no_route`). All were on the aisles, in
    `off` or `coverage_frozen`.
  - 2 with other causes, on the aisles.
- 5 covered the floor but left a spill: 4 on the aisles and 1 on the islands. In each, the cleaner
  never learned of at least one spill.
- 8 left floor uncovered with no robot stalled that long: 4 on the aisles and 4 in the rooms, all in
  `off` or `coverage_frozen`.

So the walled floors' commonest failure is now the robots holding each other up, mostly on the
aisles.

## The router fix

In the first run, 48 of the 63 timeouts came from one step of the vendored router
(`maze_learning.maze_route`). [first-run/](../first-run/README.md#what-it-shows) has the full
analysis.
- The router picks a waypoint up to 0.65 m along its route, then snaps it to a 0.1 m grid and
  checks the straight line from the robot again.
- Beside a wall's end, the line to the snapped waypoint can pass inside the router's 0.17 m
  clearance when the waypoint itself was clear. The router then reports no way on, and the
  controller brakes. A robot that has stopped gets the same answer at every step, until its goal
  changes.
- Replaying the router at the start of all 62 such stalls showed this every time, with the robot at
  least 0.20 m from any wall.

The fix is local change 11 in [VENDORED.md](../../../grl_snam/coph/VENDORED.md). When the line to the
snapped waypoint fails the check, the router tries the four corners of the waypoint's 0.1 m grid
cell, nearest first, and then the waypoint itself. It takes the first that passes, and reports no
way on only if none does. A navigation-context key (`route_snap_fallback`) turns the fix on, and
only demo 2c sets it. Every other demo, and the parity cases against libcvc's C++ port, route as
vendored. The C++ port (`coph_learner.cpp`) snaps the same way, so it has the same defect.

| floor | timeouts before | with the fix | episodes with a no-way-on stall, before | with the fix |
|---|---|---|---|---|
| island | 2 | 0 | 2 | 0 |
| islands | 6 | 1 | 8 | 0 |
| rooms | 23 | 5 | 25 | 0 |
| aisles | 32 | 23 | 22 | 0 |
