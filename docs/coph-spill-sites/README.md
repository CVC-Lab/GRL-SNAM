# Demo 2c with spills that recur: the results

Demo 2c's series ([`coph-series/`](../coph-series/README.md)) found that nothing a team carries into
the next episode makes it better, because the spills are drawn afresh each episode. Here spills come
back at the same leak sites, episode after episode. The question: do the robots learn where the
spills come, and does knowing make the team faster, on the same floor and on floors it has not seen?

- **On one floor, what the cleaner learned makes the team faster.** Over 24 series on the open
  floor, from episode 2 on, a team using the sites its cleaner read off its own CoPH field finishes
  **7.7 ± 5.3 s sooner** than one that remembers nothing. By episodes 4 and 5 it is as fast as a
  team told the true sites. That is demo 2c's first learning curve.
- **Across floors, the sites carry and still help, unevenly.** On a floor ladder (one episode on
  each of open, island, islands, rooms and aisles), the sites learned on one floor carry to the
  next, and the team finishes **7.5 ± 5.9 s sooner** than `fresh` on floors 2–5. That is about two
  thirds of what the true sites give (11.4 ± 5.9 s), and 16 of the 24 series are faster.
- **The memory comes from what CoPH learned.** With CoPH's learners frozen, the cleaner remembers no
  site in any episode and no gain shows: −0.5 ± 7.9 s against `fresh`, and `sites` finishes 7.2 ±
  6.1 s sooner than the frozen team.
- **Knowing the right places is what pays.** Given another series' sites instead, as many places with
  as many spills to expect, the team gains nothing: 0.0 ± 4.3 s against `fresh`. With its own it
  finishes 7.6 ± 6.5 s sooner than with those.
- **Remembering costs nothing measurable when the spills don't come back**: 3.8 ± 5.4 s sooner, with
  spills anywhere.
- **Failure modes.** On the ladder, a stand-off by a doorway and a give-way loop in an aisle ran
  episodes out of time; both are fixed in demo 2c's give-way, and those episodes re-run. One aisles
  episode in 24 still times out in every arm, `fresh` included: the cleaner checks nodes it read
  wet across an aisle wall before it goes round to the spill. That is not fixed.

[`open/SITES.md`](open/SITES.md) and [`ladder/SITES.md`](ladder/SITES.md) have every table, with 95
% intervals; `sites.json` beside each has every number. [`first/`](first/SITES.md) is the first run
(2026-12-19, an older rule, 8 series), which found no measurable gain. The [CoPH
guide](../coph-guide.md#demo-2c-with-spills-that-recur) explains the setup.

| task time, open floor | spill wait, open floor |
|---|---|
| ![task time, open floor](open/curves/recurring_task_time.svg) | ![spill wait, open floor](open/curves/recurring_spill_wait.svg) |

| task time, floor ladder | spill wait, floor ladder |
|---|---|
| ![task time, floor ladder](ladder/curves/recurring_task_time.svg) | ![spill wait, floor ladder](ladder/curves/recurring_spill_wait.svg) |

## How it ran

Demo 2c: a cleaner and an avoider, coverage messages on, CoPH's learners on. The open floor is 8 × 6
m. Episodes are up to 300 s.

- **The spills.** Each series has 4 leak sites, at least 2.5 m apart. Each episode's 3 spills come
  at 3 of them, at new times between 8 and 60 s.
- **What a robot remembers.** After each learner update, the runner notes which cells of the robot's
  CoPH route field read wet (0.3 or more). One place is kept per spill. A spill still counts after
  the cleaner has cleaned it. The places, how many spills the robot found and when, carry into its
  next episode. CoPH itself (router, controller, learner) starts fresh every episode.
- **What it does with them** (rule `pull`). Until it has found as many spills as last time:
  - the cleaner, while it still has floor of its own to cover, starts each coverage run toward the
    remembered site most overdue a look. It covers floor near the sites while spills come, without
    driving out to look. A site is due if the cleaner hasn't seen it dry for 20 s or, past the time
    spills came last episode, not since then;
  - once its floor is covered, it looks at a due site instead of patrolling;
  - the avoider covers as it would.
- **The arms.** `fresh` remembers nothing. `sites` remembers what its own field saw. `oracle` is
  told the true sites from the first episode. `frozen` is `sites` with CoPH's learners frozen.
  `decoy` starts each episode from what the next series' `sites` remembered by then, so its places
  are another series' leak sites. Every arm runs the same episode seeds; `sites` and `decoy` reuse
  `fresh`'s episode 1, since there is nothing to remember yet.
- **The control scene.** Demo 2c's own spills, drawn anywhere each episode, at the same times as the
  recurring ones. It runs `fresh` and `sites`.
- **The floor ladder.** Episode k runs on the k-th floor of open, island, islands, rooms, aisles.
  The leak sites are drawn from the lattice nodes every one of those floors has, so the spills come
  at the same places on each floor while the walls around them change. The places a robot remembers
  are points on that shared lattice, so they carry from floor to floor.

Two runs, each 24 series × 5 episodes, 3 arms, 336 episodes:

```bash
grl-snam coph spill-sites --out runs/open --series 24 --scenes recurring --arms fresh,sites,oracle
grl-snam coph spill-sites --out runs/ladder --series 24 --scenes recurring --arms fresh,sites,oracle \
    --floors open,island,islands,rooms,aisles
```

They ran on Windows from a snapshot of this branch's commit 873f60c, with cvcpkg's Python 3.11.13,
numpy 2.4.6 and torch 2.8.0 (CPU), 14 workers at below-normal priority: about 5 hours for the open
floor and 10 for the ladder. The open floor's `fresh` episodes of series 0–7 are the first run's,
which `fresh` reproduces exactly on this code. On the ladder, series 6's `sites` and `oracle`
episode 4 were re-run on the stand-off backstop, and series 9's and 11's episode 5 (every arm) and
series 17's `fresh` episode 4 on the firm give-way (both below); neither fix changes any other
episode of either run.

The open floor's `frozen` arm and control scene were added on 2026-12-31 (`--scenes recurring,fresh
--arms fresh,sites,frozen,oracle` on the same `--out`): 336 more episodes, from main 66bd7eb, which
has both fixes, with 10 workers. The `decoy` arm followed on 2027-01-01 (`decoy` added to `--arms`):
96 episodes in about 2 hours, from commit 7e19c01. No episode they are measured against changed.

## On one floor: a learning curve

All 336 episodes finished: no timeouts, no touches, no wall hits.

**The cleaner learns the sites.** It carried 2.8 sites into episode 2, 3.8 into episode 3 and all 4
from episode 4 (means over the 24 series).

**Knowing them makes the team faster.** Each arm against `fresh`, over episodes 2 to 5 (per series,
then the mean ± 95 % t interval over the 24 series; negative is better):

| arm | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) | distance (m) |
|---|---|---|---|---|---|
| `sites` | **−7.7 ± 5.3** | **−3.7 ± 1.9** | **−3.7 ± 1.9** | 0.6 ± 1.9 | **−4.5 ± 2.9** |
| `oracle` | **−9.9 ± 5.7** | **−4.4 ± 2.0** | **−4.5 ± 2.0** | 0.6 ± 1.9 | **−5.7 ± 3.2** |

Task time by episode (means over the series):

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `fresh` | 112.3 | 104.6 | 111.9 | 120.4 | 107.2 |
| `sites` | 112.3 | 107.0 | 105.2 | 101.2 | 99.9 |
| `oracle` | 98.4 | 102.2 | 101.7 | 100.6 | 99.8 |

- `sites` falls episode by episode as its memory fills, and meets `oracle` by episodes 4 and 5. Over
  episodes 2–5 it is 2.2 ± 1.7 s behind `oracle`: what it learns gets it about four fifths of what
  the true sites give.
- The gain is in the spills: each is found, and cleaned, about 4 s sooner, and the robots drive 4.5
  m less. Coverage takes as long as before.
- `sites` was faster than `fresh` in 17 of the 24 series (median −7.1 s per series).
- `fresh` wanders over the same seeds (104.6–120.4 s); its episode 4 is slow (120.4 ± 15.8 s), which
  makes `sites`' episode 4 difference the largest (−19.2 ± 15.0 s). The pooled difference above does
  not rest on it: leaving out each series' best and worst gives −7.5 ± 4.7 s.

## Where the gain comes from

**From CoPH's learning.** `frozen` runs the same rule, but a frozen CoPH learner never fits a spill
into its route field, and that field is where the cleaner's memory is read from. Over episodes 2 to
5 (per series, then the mean ± 95 % t interval over the 24 series; negative is better):

| | task time (s) | spill wait (s) | spill found after (s) | avoider on wet floor (s) |
|---|---|---|---|---|
| `frozen` − `fresh` | −0.5 ± 7.9 | −0.9 ± 3.8 | −0.5 ± 3.8 | **2.3 ± 0.9** |
| `sites` − `frozen` | **−7.2 ± 6.1** | −2.7 ± 3.0 | **−3.2 ± 3.0** | **−2.3 ± 0.9** |

- It carried no site into any of its 96 later episodes, and its task time doesn't fall: 113.5,
  105.6, 115.8, 115.3 and 105.3 s, as `fresh`'s doesn't.
- All 120 episodes finished, so what freezing costs is the memory and the avoider's 2 s on wet floor
  an episode, not the task.
- This shows the memory rests on CoPH's fitted field as the layer is built. It doesn't show that
  only CoPH's field could supply it: a memory read off the cleaner's own sensor might do as well,
  which hasn't been tried.

**From knowing the right places.** `decoy` has as many places to look at as `sites`, and as many
spills to expect by the same sort of time, but the places are another series'. A new spill comes
within 1 m of one of them 21 % of the time, against 90 % for the team's own.

| | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) | distance (m) |
|---|---|---|---|---|---|
| `decoy` − `fresh` | 0.0 ± 4.3 | −0.4 ± 1.6 | −0.4 ± 1.6 | 0.7 ± 1.7 | 0.1 ± 2.6 |
| `sites` − `decoy` | **−7.6 ± 6.5** | **−3.3 ± 2.1** | **−3.3 ± 2.1** | −0.1 ± 2.0 | **−4.6 ± 3.6** |

- So having places to look at, and a number of spills to look for, shows no gain by itself.
- `sites` finds the spills sooner than `decoy` in 21 of the 24 series and finishes sooner in 15
  (median −4.1 s per series). Two series (10 and 21) have much the largest task-time differences;
  leaving out each end's most extreme series gives −7.0 ± 4.7 s.
- The gap is widest early and isn't resolved in any one episode: 12.6 ± 15.1, 10.9 ± 11.3, 4.6 ± 7.8
  and 2.3 ± 7.5 s in episodes 2 to 5. Against `fresh`, the wrong places cost 15.1 ± 13.4 s in
  episode 2 and save 14.5 ± 13.4 s in episode 4, where `fresh` is slow; over the four they cancel.

**When the spills don't come back.** In the control scene the cleaner remembers places where spills
came once, 3 into episode 2 and 8.4 into episode 5. A new spill comes within 1 m of one 38 % of the
time.

| `sites` − `fresh` | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) |
|---|---|---|---|---|
| spills recur | **−7.7 ± 5.3** | **−3.7 ± 1.9** | **−3.7 ± 1.9** | 0.6 ± 1.9 |
| spills anywhere | −3.8 ± 5.4 | **−2.1 ± 2.1** | **−2.4 ± 2.1** | 0.5 ± 1.0 |
| recur less anywhere | −3.9 ± 6.5 | −1.5 ± 2.5 | −1.3 ± 2.5 | 0.1 ± 1.9 |

- Remembering places that don't come back costs no measurable time, on the task or on coverage.
- It still finds spills about 2 s sooner, which `decoy` does not. It may be that its places pile up
  until some are near the next spill; that hasn't been tested.
- The gain when spills recur is about twice as large, but this comparison alone doesn't resolve the
  difference. `decoy`, on the same spills as `sites`, does.

## Across floors: the sites carry

The ladder's floors get harder: `fresh` takes 106 s on the open floor and 190 s on the aisles.

**The sites carry.** The cleaner carried 2.9 sites onto the island, 3.8 onto the islands, 4.0 onto
the rooms and 4.1 onto the aisles. The extra 0.1 is a one-off place now and then, as on the first
run's control scene.

**They help on every floor, unevenly.** Each arm against `fresh` over floors 2–5:

| arm | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) | distance (m) |
|---|---|---|---|---|---|
| `sites` | **−7.5 ± 5.9** | **−4.0 ± 2.7** | **−3.6 ± 2.5** | 0.3 ± 3.9 | **−4.1 ± 3.2** |
| `oracle` | **−11.4 ± 5.9** | **−5.5 ± 2.6** | **−5.0 ± 2.4** | 0.0 ± 3.8 | **−6.3 ± 3.2** |

Task time by floor:

| arm | open | island | islands | rooms | aisles |
|---|---|---|---|---|---|
| `fresh` | 106.3 | 108.4 | 115.0 | 140.5 | 189.6 |
| `sites` | 106.3 | 103.5 | 108.6 | 132.5 | 178.3 |
| `oracle` | 98.6 | 98.3 | 102.3 | 132.3 | 174.2 |

- `sites` is faster than `fresh` on each floor (5.0, 6.4, 8.0 and 10.8 s, the aisles counting
  series 11's timeout at 300 s), but no single floor's difference is outside its own interval: the
  24 series resolve the floors together, not apart.
- `sites` is 3.9 ± 3.7 s behind `oracle`, more than on the open floor: on a new floor the remembered
  places are right, but the cleaner has fewer episodes to fill them in.
- 16 of the 24 series are faster (median −4.4 s per series): the mean gain is clear, but it is not
  in every series.
- Task time counts finished episodes. One aisles episode (series 11) timed out in all three arms,
  so its pairs are left out. Counting it at 300 s gives the same: −7.5 ± 5.9 s for `sites` and
  −11.4 ± 5.9 s for `oracle`.

## Failure modes

- **A stand-off by a doorway (fixed).** On the rooms floor (series 6, seed 84604), the cleaner,
  bound for a spill, and the avoider, bound for its next run, met face to face beside a doorway at
  90 s and held each other there until 270 s: both `sites` and `oracle` timed out at 300 s with 92 %
  of the floor covered, where `fresh` finished at 181.2 s. Each robot moved at most 1.7 cm in any 8
  steps, but one step in a few was faster than 0.05 m/s, so demo 2c's held-up test (8 steps in a row
  under 0.05 m/s) never fired, and nobody gave way. The fix
  ([`coverage_demo.held_up`](../../grl_snam/coph/coverage_demo.py), `STANDOFF`): a robot that has
  moved less than that on average over 8 steps, the other in sight and shaping it, for 10 s in a
  row, gets the give-way turn too. The old test is unchanged. Re-run on it, both finished at 160.8
  s. In the 672 episodes of the two runs no other stand-off reached 10 s (the next longest was 7.7
  s), so no other episode changes; `fresh`'s episode 4 and `sites`' episode 5 of series 6, re-run,
  came out identical.
- **A give-way loop in an aisle (fixed).** Series 9 and 11 (seeds 84905 and 85105) timed out on the
  aisles in all three arms, `fresh` included, with 57 % and 92 % of the floor covered. It does not
  come from the sites. The cleaner, bound for a node it had read wet across the wall from a spill
  in the next aisle, met the avoider in the 1 m aisle.
  - The avoider gave way to the node past the cleaner's goal, but stopped 0.39 m short of it: a
    robot standing still moves its controller's target to the right of the line to the other
    robot, and here that was into the aisle's wall. The cleaner stopped 0.28 m short of its own
    node, and neither moved until the avoider gave up, 20 s on.
  - Asked first after that, the cleaner gave way toward the hall, but only until it lost sight of
    the avoider following it out, 6 s on. It turned back, met the avoider still in the aisle, and
    the avoider gave way deeper again: every 39 s to the horizon.
  - The fix ([`coverage_demo.give_way_turn`](../../grl_snam/coph/coverage_demo.py)): a cleaner
    giving way after the avoider gave up keeps on to its node, as it already did when the avoider
    had no way out. A scan of every recorded demo 2c episode found 7 it reaches: these 6, and series
    17's `fresh` episode 4 (rooms), which ends at the same 170.3 s with the cleaner driving 5 mm
    further. No other run of demo 2c changes: not the page's seed 81000, the topology ladder or the
    guide's runs.
  - Re-run on it, series 9 finished at 216.8 s in all three arms.
- **A spill read across an aisle wall (open).** Series 11 still times out on the aisles in all
  three arms, now with 97 % of the floor covered and its last spill not cleaned. The loop breaks at
  236 s, but the cleaner then checks, one by one, the nodes of aisle 4 it read wet across the
  wall from a spill in aisle 5, before it goes round to the spill's own node, and the episode
  runs out on the way there. It finishes (295.6 s) only if a give-way held up short of its node for
  2 s also ends then, which changes 6 topology-ladder episodes and one of the guide's runs too, so
  that is not in.
- No touches and no wall hits in either run.

## The first run (2026-12-19)

[`first/`](first/SITES.md): 8 series × 5 episodes, 224 episodes, with the older rule `after`: the
cleaner looked at remembered sites only once its own floor was covered, at about 95 s, after most
spills had been found, and the avoider started its runs at them. It had a `frozen` arm (CoPH's
learners frozen) and a control scene with spills anywhere.

- The robots learned where the spills come: each cleaner remembered all 4 sites after two episodes,
  each within 0.9 m of the true site.
- Knowing them did not make the team measurably faster: `sites` −9.7 ± 11.4 s and `oracle` −12.0 ±
  17.0 s against `fresh`, both intervals including zero. Told the true sites, the team was no
  better, so the limit was the rule, which is why `pull` replaced it. In a pilot with the true sites
  (8 series), `pull` with the avoider covering as it would made the task 13.2 ± 8.7 s faster than
  `fresh`, against 10.7 ± 13.1 s for `after`.
- With spills anywhere, remembering cost nothing (−0.1 ± 18.5 s), but the memory kept one-off places
  (8.4 by episode 5).
- Frozen learners left the avoider on wet floor 1.6 ± 0.9 s longer an episode.
- The stand-off backstop changes one of its episodes: control scene, series 3, `sites` episode 5, an
  81 s stand-off, 234.7 s recorded and 163.8 s re-run. The tables in `first/` are as recorded.

## What would test it further

- **More series on the ladder.** Each floor's difference is about 5–11 s against intervals of 9–16
  s. Telling the floors apart would take about three times the series.
- **A spill read across an aisle wall.** One aisles episode in 24 (series 11) still times out in
  every arm: the cleaner checks the nodes it read wet across the wall before it goes round to the
  spill.
- **A memory without CoPH's learning.** Reading the places straight off the cleaner's sensor would
  show whether CoPH's fitted field is needed for it, or is only where it is read from here.
- **Sites that move.** Here the leak sites stay put across floors. A ladder where some sites move
  would show whether the memory lets go of a place that stopped leaking.
