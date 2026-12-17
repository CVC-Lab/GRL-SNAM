# Demo 2c across episodes: the results

The [CoPH guide](../coph-guide.md#learning-across-episodes) explains what a series is, what each arm
carries from one episode to the next, and why those three. This page gives the results of the two
runs, and what they show.

- [rooms/](rooms/SERIES.md): 8 series of 6 episodes on the rooms floor, with all four arms.
- [ladder/](ladder/SERIES.md): 8 series that walk the topology ladder, one episode per floor (open,
  island, islands, rooms, aisles), with `fresh`, `controller` and `prior`. A field is a set of
  places on one floor, so it does not carry between floors, and the walk leaves `field` out.
- Each folder has the tables (`SERIES.md`), the same numbers with each measure's mean, interval,
  count and range (`series.json`), the shortest routes it measures against (`references.json`), and
  a learning curve for each measure (`curves/*.svg`).

| time to cover, rooms | time to cover, ladder walk |
|---|---|
| ![rooms](rooms/curves/time_to_cover.svg) | ![ladder](ladder/curves/time_to_cover.svg) |

## How it ran

Every episode is demo 2c's `coverage` arm, 2500 steps (300 s), with spills drawn afresh from its
seed. Episode k of series s draws from seed 82000 + 100 s + k on the rooms floor and 83000 + 100 s +
k on the walk: none of the ladder's seeds (81000-81009). A series' first episode carries nothing, so
the arms share it.

- **rooms**: 8 shared first episodes, then 5 more for each of the 4 arms: 168 episodes.
- **ladder walk**: 8 shared first episodes, then 4 more for each of 3 arms: 104 episodes.

```bash
python -m grl_snam.coph.coverage_series --out runs/rooms --floors rooms --episodes 6 --series 8 --workers 10
python -m grl_snam.coph.coverage_series --out runs/ladder --floors open island islands rooms aisles \
    --series 8 --first-seed 83000 --arms controller prior --workers 8
```

Both ran on Windows from one snapshot (`git archive`) of this branch's first commit, with cvcpkg's
Python 3.11.13, numpy 2.4.6 and torch 2.8.0 (CPU), at below-normal priority. The snapshot's
`grl_snam/coph/` is the same code as the branch's, less a fix to how the runner writes files (below),
and main's viewer changes that the branch was rebased onto. Each run's `sources.zip` (not copied
here) holds the sources it ran.

- They started on 2026-12-13 at 22:36Z (rooms) and 23:36Z (the walk). For most of their first hours
  a cvcpkg build held the machine, so they ran slowly.
- The machine restarted on 2026-12-14 at 07:31Z, with 74 rooms and 56 walk episodes done.
  - Three episodes were part-written: their metrics and carry were on disk, but not their whole
    record. The runner counts an episode done by its metrics, so it would have skipped them. They
    were deleted and run again.
  - The runner now writes an episode's metrics last, so this can't recur. Its test checks that every
    episode counted done is whole.
- Both resumed on 2026-12-17 at 19:05Z. The walk finished at 22:30Z and the rooms at 23:17Z.

## What it shows

Each arm's difference from `fresh`: per series, the mean over its episodes 2 on, then the mean and
95 % t interval over the 8 series. Negative times are faster.

| | rooms: time to cover (s) | rooms: done (%) | ladder walk: time to cover (s) | ladder walk: done (%) |
|---|---|---|---|---|
| `controller` - `fresh` | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 |
| `field` - `fresh` | 0.5 ± 3.4 | 0 ± 0 | not run | not run |
| `prior` - `fresh` | 6.4 ± 10.7 | -8 ± 9 | 13.3 ± 13.4 | -6 ± 19 |

Timeouts in episodes 2 on (every failure in both runs was the 300 s horizon; the robots never
touched and never hit a wall):

| | `fresh` | `controller` | `field` | `prior` |
|---|---|---|---|---|
| rooms (40 each) | 0 | 0 | 0 | 3 |
| ladder walk (32 each) | 2 | 2 | - | 4 |

**Nothing carried makes the team better from one episode to the next.** No arm's learning curve
falls below `fresh`'s. `fresh` itself moves from episode to episode, 104-131 s to cover the rooms
floor, because each episode draws its own spills. The arms move with it.

**The controller carries over, and changes nothing.** In 72 paired episodes, `controller` matched
`fresh` to 0.12 s in time to cover and 3.5 cm in either robot's path, and had the same outcome
every time.
- The two numbers it carries settle within the first seconds of any episode anyway.
- Damping refits from the learner's starting 0.6 to the plant's 0.85 within two updates, and every
  episode, fresh or not, ends at 0.850.
- The policy hardly moves. Over six carried episodes on the rooms floor its risk weight went from
  1.000 to 1.012 on average, and its barrier weight stayed at 2.000.

**A carried field is gone within the first 20 s or so.**
- Each robot's route field holds at most 256 cells, and both robots arrive with a full one.
- The robot's own evidence displaces carried cells first, and it fills the field fast. At the end of
  a `fresh` rooms episode the median robot's oldest cell was 23 s old (range 15-266 s).
- So the carried field prices only an episode's opening moves, and over the series it made no
  measurable difference (0.5 ± 3.4 s).
- It is the last episode's hazards, too: spills are drawn afresh, so there is nothing in it for the
  new episode to find.

**The division of labour costs time and episodes, and most on the floors it was not drawn on.**
- On the rooms floor, `prior` took 6.4 ± 10.7 s longer to cover and timed out 3 times in 40, where
  `fresh` never did.
- On the walk, it took 13.3 ± 13.4 s longer. On the aisles, the last floor, it took 44.2 ± 49.2 s
  longer, and the robot that drove further drove 64 m on average against 48 m fresh. Its share was
  drawn on the rooms floor, which has none of the aisles' walls.
- It did not cut the floor both robots covered either: +1 ± 4 points on the rooms floor and -2 ± 9
  on the walk.
- The coverage layer already splits the floor as it goes: a robot claims the blocks it heads for,
  and coverage messages tell the other.
  - A share fixed from a past episode overrides that split. A robot leaves the other's share alone
    until its own runs out, and getting to its own takes it past the other robot.
  - 3 of `prior`'s 7 timeouts ended with a robot held up by the other for good, demo 2c's give-way
    standoff. A fourth gave way 25 times.

**What it means for CoPH.** CoPH's learned state is local and short-lived by design (its exports
expire, and its field is a window about the robot). Carrying it from one episode to the next, as
this does, leaves the robots where a fresh learner gets in seconds. What a team could carry with
profit is something the online split does not already know, for example spill sites that recur from
one episode to the next. Demo 2c draws its spills afresh, so these series can't test that.

## What it does not show

- **8 series.** That is enough to call the controller inert and the field null at this size. It is
  not enough to give `prior`'s cost on any one floor a tight interval.
- **One episode arm.** Every episode runs demo 2c's `coverage` arm. The walk takes each floor once,
  in one order.
- **The give-way standoff is unchanged.** These runs use demo 2c's give-way rule as it was. A fix
  for the standoff would change `prior`'s timeouts, and likely `fresh`'s on the aisles.
- **Fresh spills only.** No series has spills that recur where they were before.
