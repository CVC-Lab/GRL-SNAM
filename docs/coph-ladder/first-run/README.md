# Demo 2c's topology ladder: the first full run

The [CoPH guide](../../coph-guide.md#the-topology-ladder) explains the floors, the references, the arms
and the measures. This page is the first full run and what it shows.

> **Superseded on the walled floors.** This run found that one step of the vendored router caused
> most of its failures (the last section below). The router now has a fix for it (local change 11
> in [VENDORED.md](../../../grl_snam/coph/VENDORED.md)), and the four walled floors were run again
> with it. The [router fix's results](../router-fix/README.md) take the open floor from this run,
> since the fix changes nothing there, and the walled floors from the re-run. The
> [current results](../README.md) are a later run of all 200 episodes. This page and its tables are
> kept as they were, for the router analysis and for comparison.

- [LADDER.md](LADDER.md): the tables, with every arm on every floor.
- [ladder.json](ladder.json): the same numbers, with each measure's mean, interval, count and range.
- [references.json](../references.json): the greedy and shortest routes on each floor, with their
  coverage curves.
- [floors/](../floors/): a drawing of each floor, with its blocks, lanes, walls and the two starts.

| open | island | islands | rooms | aisles |
|---|---|---|---|---|
| ![open](../floors/open.svg) | ![island](../floors/island.svg) | ![islands](../floors/islands.svg) | ![rooms](../floors/rooms.svg) | ![aisles](../floors/aisles.svg) |

## How it ran

The run covered five floors, four arms (`off`, `coverage`, `coverage_field` and `coverage_frozen`)
and ten seeds (81000-81009): 200 episodes of 2500 steps (300 s) each. It ran on Windows from
2026-12-11 08:46Z to 20:41Z, from a snapshot (`git archive`) of commit bc77c0e on
`feat/coph-2c-topology-ladder`. It used cvcpkg's Python 3.11.13, numpy 2.4.6 and torch 2.8.0 (CPU),
with ten workers at below-normal priority.

```bash
python -m grl_snam.coph.coverage_ladder --out runs/ladder --workers 10
```

Each floor's `manifest.json` records the specs, the arm definitions, the configuration and a hash
of every source file. This page's `LADDER.md` was rendered from `ladder.json` by the commit that
added it. That commit changes only how the report is laid out: it adds the covered and
both-covered counts.

## What it shows

Ten seeds per arm. Intervals are 95 % t intervals: on the mean for each arm, and on the paired
difference for each comparison.

**No collisions.** In 200 episodes the robots never touched and never hit a wall. Every failure
was the 300 s horizon running out with work left.

**The floors get harder in the order the ladder expected.** With coverage messages (`coverage`),
episodes done:

| open | island | islands | rooms | aisles |
|---|---|---|---|---|
| 10 of 10 | 10 of 10 | 9 of 10 | 5 of 10 | 1 of 10 |

Where the robots covered the floor, they took 1.20 to 1.62 times as long as the shortest routes
on the first four floors, and 1.87 times in the aisles' one covered episode.
By 60 s they had covered:
- 79-81 % of the open, island and islands floors, against the shortest routes' 79-86 %;
- 63 % of the rooms, against 79 %;
- 59 % of the aisles, against 65 %.

**Sharing coverage is what helps.** Coverage messages against none, paired by seed:
- They cut the time to full coverage by 42 ± 14 s on the open floor, 48 ± 15 s on the island and
  48 ± 25 s on the islands.
- They raised the share covered by 60 s on every floor, by 7 to 20 points.
- They cost 62-136 kB per episode.

Adding field packets (`coverage_field`) cost 3.8-7.7 MB per episode, 53-81 times as much. It did
not speed coverage on any floor where both arms finished enough seeds to compare. On the aisles it
finished 5 of 10 episodes, against 1 of 10 with coverage messages alone. Ten seeds can't say
whether that difference is real.

**Learning makes no measurable difference within an episode.** `coverage` against
`coverage_frozen` (CoPH's learners frozen), paired by seed:

| floor | time to full coverage (s) | covered by 60 s (points) |
|---|---|---|
| open | +1.7 ± 9.0 | +1 ± 4 |
| island | +8.3 ± 9.3 | -4 ± 4 |
| islands | -33.9 ± 63.7 (9 seeds) | 0 ± 4 |
| rooms | +29.1 ± 116.6 (3 seeds) | +1 ± 4 |
| aisles | -39.7 (1 seed) | 0 ± 1 |

Every interval includes zero. Positive times mean learning was slower. Each robot's learner updates
about once a second, and with coverage messages CoPH's validation gate rejected 2 % or less of the
updates it judged. Yi Wang's answer (2026-12-09) put "progressively" on the time scale of episodes,
and this run doesn't test that. Whether anything should carry from one episode to the next is
step 2, and Aditya's call.

**Most failures on the walled floors are one step of the vendored router.**
- **How often.** 48 of the 63 timeouts had a robot whose longest stall began with its router
  reporting no way on (`unsafe_connector`). Nine episodes that finished had one too: 62 stalls in
  57 episodes.

  | floor | timeouts with such a stall |
  |---|---|
  | island | 2 of 2 |
  | islands | 5 of 6 |
  | rooms | 20 of 23 |
  | aisles | 21 of 32 |
- **Where.** 51 of the 62 stalls began beside a wall's end or corner (at a doorway, an aisle's
  mouth or an island), 0.20-0.29 m from the wall's surface. The other 11 began 0.62-0.66 m from the
  nearest wall. All were outside the router's 0.17 m clearance and the controller's guard.
- **Why.** Replaying the router (`maze_learning.maze_route`) at the start of each of the 62 stalls
  shows the same four steps:
  1. The router picks a waypoint up to 0.65 m along its route. That waypoint was clear in every
     case.
  2. It then snaps the waypoint to a 0.1 m grid, and checks the straight line from the robot again.
  3. In every case the line to the snapped waypoint passed 0.13-0.17 m from a wall, within the
     clearance. The check of the lanes passed every time.
  4. So the router reports no way on and the controller brakes. A robot that has stopped gets the
     same answer at every step, until its goal changes.
- **What it means.** At each stall's start the robot was outside every clearance: the stop is in
  the router, not in where the robot was. So the rooms' and aisles' completion rates mostly measure this step, not coverage
  strategy. The other 15 timeouts, 11 of them on the aisles, had other causes, which this run
  doesn't separate.
- **The fix is outside step 1.** It is a change to CoPH-Stagewise's router: for example, keeping the
  unsnapped waypoint when the snapped one fails the check. Step 1 changes nothing in the method, so
  this run measures the router as vendored.
