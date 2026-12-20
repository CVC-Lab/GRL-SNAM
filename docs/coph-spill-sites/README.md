# Demo 2c with spills that recur: the results

Demo 2c's series ([`coph-series/`](../coph-series/README.md)) found that nothing a team carries into
the next episode makes it better, because the spills are drawn afresh each episode. Here spills come
back at the same leak sites, episode after episode. The question: do the robots learn where the
spills come, and does knowing make the team faster?

The [CoPH guide](../coph-guide.md#demo-2c-with-spills-that-recur) explains the setup.
[`SITES.md`](SITES.md) has every table, with 95 % intervals, and [`sites.json`](sites.json) has
every episode's numbers.

| task time, spills that recur | spill wait, spills that recur |
|---|---|
| ![task time](curves/recurring_task_time.svg) | ![spill wait](curves/recurring_spill_wait.svg) |
| ![task time, fresh spills](curves/fresh_task_time.svg) | ![avoider on wet floor](curves/recurring_wet.svg) |

## How it ran

Demo 2c on the open floor (8 × 6 m): a cleaner and an avoider, coverage messages on, CoPH's learners
on unless frozen. Episodes are up to 300 s.

- **The scenes.** In `recurring`, each series has 4 leak sites, at least 2.5 m apart. Each
  episode's 3 spills come at 3 of them, at new times between 8 and 60 s. `fresh` is demo 2c's own
  spills, anywhere: the control.
- **What a robot remembers.** After each learner update, the runner notes which cells of the
  robot's CoPH route field read wet (0.3 or more). One place is kept per spill. A spill still counts
  after the cleaner has cleaned it. The places, how many spills the robot found and when, carry
  into its next episode. CoPH itself (router, controller, learner) starts fresh every episode.
- **What it does with them.** Until it has found as many spills as last time:
  - the cleaner, once it has no floor of its own left to cover, looks at a remembered site instead
    of patrolling. A site is due if it hasn't been seen dry for 20 s or, past the time spills came
    last episode, if it hasn't been seen dry since then;
  - the avoider, until that time, starts its coverage runs at remembered sites.
- **The arms.** `fresh` remembers nothing. `sites` remembers what its own field saw. `frozen` is
  the same with CoPH's learners frozen: its field never reads wet, so it has nothing to remember.
  `oracle` is told the true sites from the first episode. Every arm runs the same 5 episode seeds;
  `sites` reuses `fresh`'s episode 1, since it has nothing to remember yet.

8 series × 5 episodes: 4 arms on `recurring`, 2 on `fresh`, 224 episodes in all.

```bash
grl-snam coph spill-sites --out runs/spill-sites --workers 10
```

It ran on Windows from a snapshot of this branch's commit abda676, with cvcpkg's Python 3.11.13,
numpy 2.4.6 and torch 2.8.0 (CPU), at below-normal priority: about 5 hours.

## What it shows

Every robot finished its work in all 224 episodes: no timeouts, no touches, no wall hits.

**The robots learn where the spills come.** From its own route field, each series' cleaner
remembered 3 sites after episode 1 and all 4 after episode 2, in all 8 series. Every remembered site
was within 0.9 m of the true leak site (0.2–0.9 m, the furthest per series). Nothing is shared or
told: each robot reads its own CoPH field.

**Knowing them does not make the team measurably faster.** Each arm against `fresh`, over episodes
2 to 5 (per series, then the mean ± 95 % t interval over the 8 series; negative is better):

| arm | task time (s) | spill wait (s) | spill found after (s) | time to cover (s) | avoider on wet floor (s) | distance (m) |
|---|---|---|---|---|---|---|
| `sites` | −9.7 ± 11.4 | −3.4 ± 5.3 | −3.7 ± 5.4 | −0.6 ± 2.6 | −0.1 ± 0.5 | −5.7 ± 6.6 |
| `oracle` | −12.0 ± 17.0 | −4.8 ± 6.4 | −4.6 ± 6.7 | −0.3 ± 5.3 | 0.0 ± 0.5 | −7.2 ± 9.6 |
| `frozen` | −10.7 ± 15.3 | −5.8 ± 6.1 | −4.8 ± 6.6 | −4.1 ± 3.9 | **1.6 ± 0.9** | −3.5 ± 8.8 |

- Every interval for `sites` and `oracle` includes zero. Told the true sites from the start, the
  team is no better than with what it learned, so the limit is how the planner uses the sites, not
  what the robots learn.
- A spill waits 25–42 s to be cleaned in every arm (episode means), and is found 20–37 s after it
  appears, as the cleaner's coverage runs reach it. The cleaner looks at remembered sites only once
  its own floor is covered, at about 95 s, after most spills have been found: about 1 look an
  episode.
  Looking earlier was worse: in the pilot, a cleaner told the true sites that looked while it still
  had floor to cover drove 32 m against 24 m, and the team covered the floor 8–26 s later.
- `sites`' task time falls from 113.4 s in episode 2 to 95.1 s in episode 5. `fresh` wanders over
  the same seeds (115.5, 116.9, 121.2, 106.0 s), and no episode's paired difference excludes zero.
  That is not a learning curve.
- With spills anywhere (`fresh` scene), remembering costs nothing (task time −0.1 ± 18.5 s). But the
  memory grows to 8.4 places by episode 5: it cannot yet tell a leak site from a one-off spill.
- The one difference outside the noise is the frozen learners: the avoider stands on wet floor
  1.6 ± 0.9 s longer an episode, as on the topology ladder. CoPH's learner, within the episode, is
  what keeps the avoider off wet floor.

## What would test it further

- **More series.** The `sites` and `oracle` differences in task time are about 10 s, against
  intervals of 11–17 s. Tripling the series (24) would narrow the intervals by about 1.7 times.
- **A planner that uses the sites when it matters.** The sites pay only if the cleaner reaches a
  spill before coverage does. That means looking at a site around the times spills came there
  before, and weighing sites by how often they were wet, so one-off places fade out. The oracle arm
  is the test: until it is faster than `fresh`, learning the sites cannot be.
