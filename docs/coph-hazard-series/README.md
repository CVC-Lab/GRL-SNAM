# The hazard demo across episodes: the results

Demo 2c's series ([`coph-series/`](../coph-series/README.md)) found that nothing a team carries from
one episode to the next makes it better. Its spills are drawn afresh each episode, though, so a
carried field holds hazards that are no longer there. This series asks the same question on
CoPH-Sense's own hazard demo, where the hazard stays put. Nothing passes between the robots, so
whatever the carrier does better in a later episode, it learned itself.

The [CoPH guide](../coph-guide.md#the-hazard-demo-across-episodes) explains the setup.
[`REPORT.md`](REPORT.md) has every episode's cost, time and exposure, and
[`results.json`](results.json) has the same numbers per robot.

| severe, three times | the ladder: mild, moderate, severe |
|---|---|
| ![severe](curves/severe.svg) | ![ladder](curves/ladder.svg) |
| ![clear](curves/clear.svg) | ![moderate](curves/moderate.svg) |

## How it ran

The hazard demo: a scout (risk weight 0.25) and a carrier (weight 6) cross from (0, 4) to (12, 4)
past a Gaussian hazard at x = 7. The carrier starts 25 s after the scout. The four scenes are mild
(peak 0.15), moderate (0.5), severe (1.5), and double_mild (two patches of 0.2). `clear` is the same
crossing with no hazard. The demo is deterministic: 5 seeds gave identical episodes, so each cell
below is one episode, seed 79000, up to 1800 steps (216 s).

- **Chains.** Each scene runs three times in a row. `ladder` runs mild, moderate, then severe.
- **Runs.** Each chain runs four ways. Nothing is shared between the robots in any of them (the
  runner's `disabled` channel):
  - `full-fresh`: the learners on, and nothing carried;
  - `full-recent`: the learners on, carrying CoPH's own route memory as the episode ended (the 256
    newest cells, which the next episode's own evidence evicts first);
  - `full-episode`: the learners on, carrying every cell fitted in the episode, and keeping carried
    cells out of the 256-cell eviction;
  - `frozen-episode`: the same carry with the learners frozen (no field fit, damping fit or
    replay).
- **The reference.** One episode per scene with the scout's field shared, the learners on: the
  hazard demo's `field` arm, what sharing gains within an episode.

That is 6 chains × 4 runs × 3 episodes, plus 5 references: 77 episodes, run in about 25 minutes.

```bash
grl-snam coph hazard-series --out runs/hazard-series --workers 8
```

It ran on Windows from a snapshot of this branch's first commit (0c64d57), with cvcpkg's Python
3.11.13, numpy 2.4.6 and torch 2.8.0 (CPU), at below-normal priority.

## What it shows

The carrier's cost (time + 4 × 6 × exposure) per episode. Every robot reached its goal in all 77
episodes, and the scout's cost never changed with what was carried.

| scene | fresh, every episode | `full-recent` | `full-episode` | `frozen-episode` | shared, one episode |
|---|---|---|---|---|---|
| clear | 54.0 | 54.0, 54.0, 54.0 | 54.0, 54.0, 54.0 | 52.4, **79.4, 83.1** | 54.0 |
| mild | 70.4 | 70.4, 70.4, 70.4 | 70.4, 70.4, 70.4 | 68.3, **79.5, 83.1** | 70.4 |
| moderate | 108.3 | 108.3, 81.9, 108.3 | 108.3, **81.9, 81.9** | 105.4, 79.7, 83.2 | 83.0 |
| double_mild | 97.8 | 97.8, 81.9, 97.8 | 97.8, **81.9, 81.9** | 94.9, 79.6, 83.2 | 87.5 |
| severe | 151.9 | 151.9, 151.9, 151.9 | 151.9, **82.8, 82.8** | 211.3, 80.3, 83.3 | 83.8 |
| ladder | 70.4, 108.3, 151.9 | 70.4, 108.3, **82.8** | 70.4, 108.3, **82.8** | 68.3, 79.7, 83.3 | 70.4, 83.0, 83.8 |

- **A carrier alone learns the hazard from its own past episode.** Carrying the route field it fitted,
  it takes the north corridor from its second episode on:
  - severe: 151.9 to 82.8, where with nothing carried it drives into the hazard and back every time;
  - moderate: 108.3 to 81.9;
  - two mild patches: 97.8 to 81.9.

  Each matches or beats what the scout's shared field gains within one episode (83.8, 83.0 and
  87.5). One episode is enough, because the carrier senses the whole hazard the first time it meets
  it.
- **It detours only where detouring pays.** On `clear`, and on mild, where crossing the patch is
  cheaper than going round, it keeps the direct route: 54.0 and 70.4 in every episode. On `clear`
  its carried cells read 0.016–0.024, the floor's background. On mild they hold the patch, up to
  0.17, and it still crosses, because going round costs more.
- **What it learned on one hazard carries to a harder one in the same place.** On the ladder, the
  moderate episode's field sends it round the severe hazard on its first meeting: 82.8, against
  151.9 fresh. The mild episode did not: crossing mild is cheap, so it crossed moderate as well
  (108.3).
- **CoPH's own memory forgets.** It keeps the 256 newest cells. On moderate and double_mild, a
  detour's cells evict the hazard's, so the episode after the detour drives through again (108.3,
  81.9, 108.3). On severe the carrier turned back at the hazard, and the detour evicted the hazard's
  cells before the episode ended, so it never learns. The working carry keeps every cell the
  episode fitted.
- **The frozen control.** A frozen learner never fits its field, so every cell it carries reads
  about 0.155 wherever it drove, against the 0.02 it assumes for floor it has not seen. Carried
  forward, that steers it off every route it drove before, hazard or not:
  - on `clear` its cost rises from 52.4 to 79.4 and 83.1;
  - on mild, from 68.3 to 79.5 and 83.1.

  So the frozen run's lower costs on the harder scenes are that artifact, not learning. The learning
  carrier is told apart by `clear` and mild, where it stays on the direct route.
- **The frozen learner's first episodes are 1.1 s faster.** Its controller keeps its starting
  damping, 0.6. The learning controller refits it towards the plant's 0.85.

## What it does not show

- **One layout per scene.** The demo is deterministic, so each cell is one episode, with no
  interval. A change of layout or seed would move every number.
- **A hazard that stays put.** A carried field is only as good as the hazard's staying where it was.
  In demo 2c the spills are new each episode, and carrying the field there made no difference.
- **Not CoPH's own carry.** The carry that works is GRL-SNAM's: it keeps every cell the episode
  fitted, and keeps carried cells out of the eviction. With CoPH's own route memory the carrier
  forgets what it learned. After a detour, or after severe's turn back, CoPH's 256 cells hold none
  within 1.5 m of the hazard.
- **A step, not a slope.** The cost falls in one episode and then stays. This is the carrier
  remembering where the hazard is, which its route field does. It is not a skill that improves with
  practice: the policy and damping, which are not tied to a place, change nothing across episodes
  (demo 2c's `controller` arm).
- **The carrier only.** The scout, with risk weight 0.25, has no reason to detour and never does.
