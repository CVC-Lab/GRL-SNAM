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
  next, and the team finishes **7.6 ± 5.9 s sooner** than `fresh` on floors 2–5. That is about two
  thirds of what the true sites give (11.6 ± 5.9 s), and 16 of the 24 series are faster.
- **Two failure modes.** On the ladder, a stand-off by a doorway ran one episode out of time; it is
  fixed (a give-way backstop), and that episode re-run. A give-way loop in an aisle times out 2 of
  24 aisles episodes in every arm, `fresh` included; it is not fixed.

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
  told the true sites from the first episode. Every arm runs the same episode seeds; `sites` reuses
  `fresh`'s episode 1, since it has nothing to remember yet.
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
episode 4 were re-run on the stand-off backstop (below); the backstop changes no other episode of
either run.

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

## Across floors: the sites carry

The ladder's floors get harder: `fresh` takes 106 s on the open floor and 188 s on the aisles.

**The sites carry.** The cleaner carried 2.9 sites onto the island, 3.8 onto the islands, 4.0 onto
the rooms and 4.1 onto the aisles. The extra 0.1 is a one-off place now and then, as on the first
run's control scene.

**They help on every floor, unevenly.** Each arm against `fresh` over floors 2–5:

| arm | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) | distance (m) |
|---|---|---|---|---|---|
| `sites` | **−7.6 ± 5.9** | **−4.0 ± 2.7** | **−3.6 ± 2.5** | 0.4 ± 3.9 | **−4.1 ± 3.2** |
| `oracle` | **−11.6 ± 5.9** | **−5.5 ± 2.6** | **−5.0 ± 2.4** | 0.0 ± 3.9 | **−6.3 ± 3.2** |

Task time by floor:

| arm | open | island | islands | rooms | aisles |
|---|---|---|---|---|---|
| `fresh` | 106.3 | 108.4 | 115.0 | 140.5 | 188.4 |
| `sites` | 106.3 | 103.5 | 108.6 | 132.5 | 176.6 |
| `oracle` | 98.6 | 98.3 | 102.3 | 132.3 | 172.2 |

- `sites` is faster than `fresh` on each floor (5.0, 6.4, 8.0 and 10.8 s, the aisles counting its
  timeouts at 300 s), but no single floor's difference is outside its own interval: the 24 series
  resolve the floors together, not apart.
- `sites` is 3.9 ± 3.7 s behind `oracle`, more than on the open floor: on a new floor the remembered
  places are right, but the cleaner has fewer episodes to fill them in.
- 16 of the 24 series are faster (median −4.4 s per series): the mean gain is clear, but it is not
  in every series.
- Task time counts finished episodes. Two aisles episodes (series 9 and 11) timed out in all three
  arms, so their pairs are left out. Counting them at 300 s gives the same: −7.5 ± 5.8 s for `sites`
  and −11.4 ± 5.8 s for `oracle`.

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
- **A give-way loop in an aisle (open).** Series 9 and 11 time out on the aisles in all three arms,
  `fresh` included: the cleaner, bound for a spill in an aisle, and the avoider take turns giving
  way every 10–40 s for the rest of the episode, and neither gets past (57 % and 92 % covered). It
  does not come from the sites.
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

- **The control scene and `frozen` on the `pull` rule.** These runs had neither. With spills
  anywhere, `pull` steers the cleaner toward one-off places; whether that costs time is not yet
  measured.
- **More series on the ladder.** Each floor's difference is about 5–11 s against intervals of 9–16
  s. Telling the floors apart would take about three times the series.
- **The aisle give-way loop.** Two aisles episodes in 24 time out in every arm.
- **Sites that move.** Here the leak sites stay put across floors. A ladder where some sites move
  would show whether the memory lets go of a place that stopped leaking.
