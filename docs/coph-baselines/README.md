# Demo 2c's baselines: the results

Step 3 of the plan for Dr. Bajaj's question (2026-12-03): do CoPH's cooperative strategies
improve as they learn, against no learning and against the state of the art? Yi Wang's answer
(2026-12-09) picked the baselines and the measures:
- a classical coverage planner;
- MAPPO without communication;
- CommNet or TarMAC, with what each message costs in bytes;
- the [topology ladder](../coph-ladder/README.md)'s measures: learning curves, time to full
  coverage, and coverage within a time limit.

This page gives the baselines' results on demo 2c's floors beside CoPH's, and what each
comparison does and does not show.

- [BASELINES.md](BASELINES.md): the tables, every arm on every floor, CoPH's published arms
  included.
- [baselines.json](baselines.json): the same numbers, with each measure's mean, interval, count and
  range.
- [curves/](curves/): the trained policies' learning curves.
- [mappo-open/](mappo-open/) and [commnet-open/](commnet-open/): each training run's log
  (`curve.jsonl`), its settings (`config.json`) and its last evaluation's episodes (`final.json`).
- [fresh-seeds.md](fresh-seeds.md): the classical arms on ten seeds other than the ladder's.

## Results

Ten seeds (81000-81009) on each floor, as in the ladder. Intervals are 95% t intervals over the
episodes. CoPH's two arms are the ladder's current run's
([docs/coph-ladder](../coph-ladder/README.md), CVC-Lab/GRL-SNAM#250): `off` (no messages) and
`coverage` (coverage messages). The classical arms are `frontier` (no messages) and `auction`
(coverage messages). Each pair has the same information: the robots know the floor's lanes, sense
1.25 m, and send messages or don't.

### Finished, and time to full coverage

Finished means the floor covered and every spill cleaned, within 300 s. Time to cover counts only
the episodes that covered the floor.

| floor | CoPH off | frontier | CoPH coverage | auction |
|---|---|---|---|---|
| open | 10/10 · 150 ± 15 s | 10/10 · 153 ± 11 s | 10/10 · 90 ± 6 s | 10/10 · 94 ± 8 s |
| island | 10/10 · 133 ± 8 s | 10/10 · 137 ± 8 s | 10/10 · 83 ± 5 s | 10/10 · 87 ± 7 s |
| islands | 10/10 · 146 ± 15 s | 10/10 · 128 ± 11 s | 10/10 · 95 ± 8 s | 10/10 · 90 ± 10 s |
| rooms | 10/10 · 170 ± 15 s | 10/10 · 154 ± 24 s | 10/10 · 115 ± 16 s | 10/10 · 104 ± 8 s |
| aisles | 9/10 · 220 ± 23 s (9 covered) | 7/10 · 232 ± 26 s (8 covered) | 10/10 · 147 ± 11 s | 9/10 · 203 ± 40 s (9 covered) |

### Coverage by 60 s, and bytes per episode

| floor | CoPH off | frontier | CoPH coverage | auction |
|---|---|---|---|---|
| open | 70% | 51% | 79% · 54.8 kB | 71% · 35.3 kB |
| island | 69% | 55% | 81% · 57.3 kB | 80% · 36.6 kB |
| islands | 59% | 58% | 80% · 62.1 kB | 77% · 36.3 kB |
| rooms | 57% | 71% | 64% · 65.9 kB | 69% · 40.6 kB |
| aisles | 54% | 55% | 62% · 83.2 kB | 59% · 67.3 kB |

No classical episode ended in a contact or a wall hit. The robots came no nearer each other than
0.70 m, nor nearer a wall than 0.18 m. [BASELINES.md](BASELINES.md) has every measure: distance to
cover against the shortest route, coverage by 120 s, task time, the failures and why, and the
paired differences.

### Paired by seed

Arm minus arm on the same seeds: negative is faster. Times pair only the seeds both arms covered.

Time to full coverage (s), with the number of seeds both arms covered:

| floor | auction - frontier | frontier - CoPH off | auction - CoPH coverage |
|---|---|---|---|
| open | -59.5 ± 10.8 (10) | +2.9 ± 19.0 (10) | +3.7 ± 10.9 (10) |
| island | -49.7 ± 7.5 (10) | +3.6 ± 11.8 (10) | +4.4 ± 9.1 (10) |
| islands | -38.4 ± 13.8 (10) | -17.7 ± 16.3 (10) | -5.0 ± 15.9 (10) |
| rooms | -50.7 ± 22.3 (10) | -16.2 ± 31.6 (10) | -11.6 ± 14.8 (10) |
| aisles | -30.7 ± 66.1 (7) | +13.8 ± 45.2 (8) | +55.9 ± 43.2 (9) |

Coverage by 60 s (percentage points), over all ten seeds:

| floor | auction - frontier | frontier - CoPH off | auction - CoPH coverage |
|---|---|---|---|
| open | +20 ± 5 | -18 ± 7 | -8 ± 5 |
| island | +26 ± 7 | -15 ± 6 | -1 ± 8 |
| islands | +19 ± 6 | -1 ± 4 | -3 ± 6 |
| rooms | -2 ± 4 | +15 ± 5 | +6 ± 3 |
| aisles | +4 ± 5 | 0 ± 7 | -3 ± 4 |

### MAPPO and CommNet on the open floor

Each trained for 250 iterations: 1,024,000 decisions, 1,632 training episodes, about 136 hours of
simulated driving. Each is one training run, with seed 0. Each was evaluated on the ladder's ten
seeds before training and every 10 iterations; the table shows six of those 26 evaluations.

| | untrained | 40 it. | 100 it. | 150 it. | 200 it. | 250 it. |
|---|---|---|---|---|---|---|
| MAPPO: covered by 60 s | 13% | 32% | 53% | 61% | 59% | 59% |
| MAPPO: covered by 120 s | 22% | 35% | 62% | 70% | 77% | 78% |
| MAPPO: covered by 300 s | 37% | 38% | 72% | 80% | 91% | 91% |
| CommNet: covered by 60 s | 14% | 37% | 48% | 58% | 62% | 65% |
| CommNet: covered by 120 s | 22% | 44% | 62% | 66% | 79% | 81% |
| CommNet: covered by 300 s | 37% | 49% | 69% | 72% | 89% | 93% |

No evaluation episode of either finished or covered the whole floor: at 250 iterations every one
ran out of time with 2 to 14 of the floor's 48 blocks left. CommNet's cleaner cleaned all three
spills in each of the ten; MAPPO's cleaned 26 of 30. None ended in a contact or a wall hit: the
shield sees to that. CommNet's messages cost 80,000 bytes per episode: 64 bytes per robot, at each
of the 625 decisions of a 300 s episode.

Coverage by 60 s stopped rising after about 150 iterations (MAPPO) and 170 (CommNet). Coverage by
120 s and by 300 s rose until about 180 to 200 iterations. Over the last 50 they moved up and down
within about 8 points. CommNet's evaluation at 160 iterations fell back to 45% by 60 s before
recovering; one run per arm shows such dips but can't say how often they happen. Each robot drives
most of the 300 s: 74 to 87 m (MAPPO) and 37 to 89 m (CommNet), of the 93 m it could at 0.31 m/s.

Paired by seed with the planners and CoPH on the open floor, at 250 iterations, in points of the
floor covered (negative is less):

| | by 60 s | by 120 s |
|---|---|---|
| MAPPO - frontier | +8 ± 3 | -10 ± 6 |
| MAPPO - CoPH off | -11 ± 6 | -15 ± 5 |
| CommNet - auction | -6 ± 7 | -19 ± 3 |
| CommNet - CoPH coverage | -14 ± 4 | -19 ± 3 |

Without messages, MAPPO covers more than the frontier planner in the first minute and less by the
second, and CoPH's `off` arm covers more than MAPPO by both. With messages, CommNet's first minute
is within the interval of the auction's. By 120 s it is 19 points behind, when the auction and
CoPH's coverage arm have covered the whole floor in every episode. [BASELINES.md](BASELINES.md)
pairs each policy with all four arms.

![MAPPO on the open floor, covered by 60 s](curves/open-mappo-covered_60.svg)
![CommNet on the open floor, covered by 60 s](curves/open-commnet16-covered_60.svg)

[curves/](curves/) has the same charts for coverage by 120 s, finished, and time to cover.

## What it shows

- **Coverage messages speed up the classical planner.** Paired by seed, the auction covered the
  floor 38 to 60 s sooner than the frontier on the open, island, islands and rooms floors. Each of
  those intervals is clear of zero. On the aisles it was 31 s sooner on average, over the 7 seeds
  both covered, but that interval (±66 s) reaches zero. It also finished more aisle episodes, 9
  against 7. The same holds on ten other seeds.
- **Off the aisles, a hand-built auction does as well as CoPH's coverage messages, for fewer
  bytes.** On the open, island, islands and rooms floors the two arms' times to cover differ by
  12 s or less on average, and every interval spans zero. With ten seeds those intervals are ±9 to
  ±16 s, so a smaller difference would not show. The auction sends 58 to 64% of the bytes CoPH's
  coverage arm sends there.
- **On the aisles, CoPH's coverage messages do better.** CoPH's coverage arm finished all 10 aisle
  episodes, the auction 9. Over the 9 seeds both covered, CoPH covered the floor 56 ± 43 s sooner.
  There the auction sends 81% of CoPH's bytes.
- **Without messages, neither planner is ahead everywhere.** CoPH's `off` arm covered more by 60 s
  on the open and island floors (15 to 18 points) and finished more aisle episodes (9 against 7).
  The frontier covered more by 60 s in the rooms (15 points) and covered the islands floor 18 s
  sooner. On the other floors their times to cover differ by less than the intervals.
- **MAPPO and CommNet learn a fast first minute, but don't finish.** Over 250 iterations coverage
  by 60 s went from 13% to 59% (MAPPO) and from 14% to 65% (CommNet). Paired by seed, MAPPO covers
  more of the open floor in the first minute than the frontier planner (8 ± 3 points), and
  CommNet's difference from the auction spans zero (-6 ± 7). By 120 s both are behind those
  planners, and no evaluation episode covered the whole floor, where every classical and CoPH arm
  covered all of it in every episode.
- **For Dr. Bajaj's question.** CoPH reaches its numbers with no training episodes. Neither its
  learning within an episode (the ladder's `coverage_frozen` arm) nor across episodes (step 2)
  moved them. A classical auction, with no learning at all, reaches the same numbers off the aisles.
  The learned baselines are the arms whose curves rise: after 1,632 training episodes they lead a
  planner without messages for the first minute and finish no episode. So these runs show CoPH
  starting where the learned baselines have yet to reach, not CoPH improving as it learns.

## The baselines

All of them run in `grl_snam.coph.baselines`, on one world shared with CoPH's runs.

### The world they share with CoPH

`plant.py` does demo 2c's world in numpy, for a batch of episodes at once: CoPH's plant (a damped
point mass, damping 0.85, a 0.12 s step, forces up to 3 N/kg), the floors' lanes, walls and hit
test, the spills, the 13 sensor readings within 1.25 m with the same noise, and the coverage of the
floor's 0.5 m cells. The tests check it against CoPH's `FloorWorld.step`:
- the same state to 1e-13 after every step;
- the same hits, on every floor;
- the same readings, point for point.

An episode starts, runs and ends as CoPH's do: the same two starts, three spills that appear
between 8 and 60 s, and 2500 steps (300 s). It ends early when the floor is covered and every spill
cleaned, when the robots touch, or when one hits a wall. Each episode is measured by the ladder's
own code (`coverage_demo.metrics`, `coverage_ladder.MEASURES`), against the same shortest routes.

Two things are the baselines' own, not CoPH's:
- **Velocity commands at 0.31 m/s.** A baseline asks for a velocity, and a velocity loop turns it
  into a force within the plant's limit. 0.31 m/s is the speed CoPH's robots cover the floor at: in
  the ladder's `coverage` arm on the open floor, the robot that drives farther goes 27.8 m in the
  92 s to full coverage.
- **A one-step shield.** A force whose step would bring a robot nearer the other than 0.72 m
  (CoPH's step guard), or within 0.08 m of the world's hit margin, is slid: first the part toward
  the other robot is dropped, then the part into the walls. If it is still unsafe, the robot
  brakes. CoPH has its own safety layer (a CBF projection and the step guard). The baselines get
  this simpler one, so none of them has to learn not to crash.

### The classical planner (`classical.py`)

Two robots that know the floor's lanes, as CoPH's robots know the surveyed network, but not where
the other has been. Each drives its lanes to the nearest block it does not know is covered: the
nearest frontier, as in Yamauchi's frontier exploration. Every block whose node a robot passes is
covered. No learning. Two arms:
- **`frontier`**: no messages. Each robot knows only where it has been, so like CoPH's `off` arm
  each may cover the whole floor.
- **`auction`**: every 0.96 s (CoPH's cadence) each robot sends a coverage message. It holds:
  - the cells the robot covered since its last message;
  - the block it is heading for, and its bid (its route's length);
  - the nodes it found wet or dry.

  A robot does not take a block the other bid less for. A block near the other's target costs
  more, so the robots spread out (Burgard et al.'s utility discount). Messages are counted in bytes
  as compact JSON, as CoPH's coverage messages are counted.

As in CoPH's runs:
- The cleaner goes first to the spills it knows of: the wettest node of each wet patch.
- The avoider routes around wet floor.
- A robot that knows of no work patrols, to the block it saw longest ago. That is how it finds
  spills that appear late.
- They keep right when they meet.
- When one is held up by the other, one gives way. The avoider goes first, to a node 1 m off the
  cleaner's line.

Seven changes came from the pilot runs and two earlier full runs. Each fixes a way the robots
stood off, or one stood still, for the rest of an episode:
- **Circling counts as held up.** Two robots could circle each other at speed for minutes, each
  sliding off the shield. A robot is now held up when the shield turned it for the other and it got
  no nearer its waypoint, moving or not. Demo 2c counts only a stopped robot.
- **A robot that can't get out of the way hands over.** If the robot giving way is itself held up
  on the way to its node, it drops its goal and the other robot gives way instead.
- **The shield slides along walls.** It used to brake a robot that keep-right had turned into a
  wall. In a 1 m aisle that stopped the robot for good.
- **A node dries only on a reading near it.** CoPH's planner marks a node dry when every reading
  nearest it is below half the wet threshold. At a spill's edge those readings cross the threshold
  both ways as the robot moves, so the node turns wet and dry every few steps. A cleaner reading a
  spill in the next aisle through the wall reversed every second. With coverage messages, an
  avoider's flickering node turned the cleaner back every 4 s. A node now dries only when the
  readings within 0.3 m of the node itself are dry.
- **A spill patch the cleaner has tried is left.** When the cleaner reaches a wet node and it stays
  wet, it tries the patch's next node. CoPH's planner starts the patch over once every node is
  tried. With a spill across a wall that kept a cleaner standing at the same node for the rest of
  the episode. Now it leaves the patch until one of its nodes dries and wets again.
- **The line of travel follows the lane.** A robot giving way keeps 1 m off the other's line of
  travel. With the other braked, that line ran from it toward this robot, and in a 1 m aisle a
  0.3 m sideways offset tilted it out of the aisle. Both robots then found their refuges inside
  the aisle and swapped give-ways every 7 s. The line now runs along the lane the other robot is
  on.
- **A robot re-routes when its next waypoint is behind a wall.** Pushed round a wall's end by the
  other robot, a cleaner kept driving at its next waypoint through the wall, and the shield held it
  there for the rest of the episode.

### The multi-agent environment (`env.py`)

Demo 2c as a multi-agent environment with PettingZoo's parallel API: `reset`, `step`, `state`,
`observation_space` and `action_space`, keyed by agent. PettingZoo is not on cvcpkg (gymnasium
is), so it is a thin equivalent with no dependency. A vector form steps a batch of episodes for
training. The world, spills and metrics are `plant.py`'s.
- **An action** is stop, or drive at 0.31 m/s in one of eight compass directions, held for 0.48 s
  (four plant steps).
- **An observation is local.** It holds the robot's own position, velocity, the time and its role.
  It holds a 5 × 5 patch of 0.5 m cells around the robot: in sensor range, floor, wall, the wettest
  reading, the other robot. And it holds the other robot's offset and velocity, while within
  1.25 m. There is no global map.
- **Memory is the agent's.** Each robot keeps a map of the cells it swept and read wet, built only
  from its own observations. Without communication, a robot can't know where the other has been.
- **The reward** is the team's, shared by both robots:
  - +10 for the whole floor, paid per cell newly covered;
  - +3 per spill cleaned;
  - +5 on finishing, plus up to 5 more the sooner it finishes;
  - -0.01 per decision;
  - -0.2 per second the avoider spends on wet floor;
  - -10 on a contact or a wall hit.

### MAPPO and CommNet (`mappo.py`)

- **MAPPO** (Yu et al., 2022): PPO with one actor shared by both robots (each told its role) and a
  centralised critic. The actor reads only what a robot may know: its observation and its own
  memory. The critic reads the true state, and only in training.
- **CommNet** (Sukhbaatar et al., 2016): at each decision each robot's actor turns its hidden state
  into a message of 16 floats. Each robot then acts on its own state and the message it receives.
  Gradients flow through the messages in training, so the robots learn what to say. A message costs
  64 bytes (float32), counted per robot per decision, as CoPH's messages are counted per robot.
  TarMAC's targeted attention has nothing to choose between with one other robot, so CommNet
  stands for the learned-communication family here.
- **Training** steps 32 episodes at once, 128 decisions each per iteration (4096 decisions), with
  PPO's usual settings (4 epochs, clip 0.2, γ 0.99, λ 0.95, learning rate 3e-4). Training episodes
  draw fresh seeds from 1,000,000 up, never the ladder's.
- **Evaluation**, before training and every 10 iterations, runs the ladder's ten seeds
  (81000-81009) with the policy's sampled actions (a fixed sampling seed). Each episode is measured
  by the ladder's code.

## The two time axes

The learning curves are over environment steps: decisions of 0.48 s. Each chart also marks how many
training episodes had finished, along its top. CoPH's learning is measured differently:
- **Within an episode**, CoPH's learners update about once a second. The ladder found no measurable
  difference between `coverage` and `coverage_frozen`, CoPH with its learners frozen.
- **Across episodes**, step 2 (CVC-Lab/GRL-SNAM#251) carried CoPH's controller, its route field or
  its division of labour from one episode to the next. No arm's curve fell below a fresh learner's
  over 6 episodes.

So CoPH's line on each chart is flat at its mean in the ladder's run: it needs no training
episodes to reach it, and more don't move it. The classical arms don't learn at all. MAPPO and
CommNet start from nothing and learn from the training episodes marked on each chart's top axis.

## What it does not show

- **The learned baselines at their best.** 250 iterations (1.0 M decisions) is a modest budget:
  MAPPO's benchmark results train for several million steps. The curves had flattened by the end,
  but a larger network, other settings or more steps might still finish episodes. Each arm is one
  training run with one seed, on the open floor only, so the gap between MAPPO and CommNet may be the
  seed, not the messages. The walled floors were not trained.
- **A held-out test of the classical planner.** Its seven changes were found by running the
  ladder's own seeds, 81000-81009. The run on ten other seeds (below) checks that they hold.
- **The planners alone.** The baselines drive at 0.31 m/s behind a one-step shield. CoPH drives
  through its own controller, CBF projection and step guard. Some of each time difference is that
  difference, not the planner.
- **More than one CoPH run.** CoPH's columns are one ladder run, CVC-Lab/GRL-SNAM#250's, with ten
  seeds per floor. This page first compared the baselines with the run before #250's fixes
  ([docs/coph-ladder/router-fix](../coph-ladder/router-fix/README.md)). Off the aisles the
  comparison with the auction held. On the aisles it reversed: then the auction finished 9 to
  CoPH's 4, and now CoPH finishes 10 to the auction's 9 and covers the floor sooner. Without
  messages, CoPH's `off` arm no longer covers the open floor sooner than the frontier.
- **The same cost for every byte.** The auction and CoPH's coverage messages are compact JSON, sent
  about once a second. CommNet's are 16 float32s at every 0.48 s decision. The byte counts compare
  what each sends, not what a radio would pay for them. CoPH's `coverage_field` arm, whose field
  packets are 3.8-4.3 MB per episode, is in BASELINES.md but is not paired here.
- **The policies' most likely actions.** MAPPO and CommNet are evaluated with sampled actions, as
  they were trained, with a fixed sampling seed. Taking each policy's most likely action might do
  better or worse.

### The classical planner on ten other seeds

Seeds 82000-82009 place the spills differently; the planner was not changed for any of them. On
every floor and arm, the interval on these seeds overlaps the interval on the ladder's seeds:

| floor | frontier, ladder seeds | frontier, other seeds | auction, ladder seeds | auction, other seeds |
|---|---|---|---|---|
| open | 10/10 · 153 ± 11 s | 10/10 · 156 ± 13 s | 10/10 · 94 ± 8 s | 10/10 · 95 ± 7 s |
| island | 10/10 · 137 ± 8 s | 10/10 · 134 ± 12 s | 10/10 · 87 ± 7 s | 10/10 · 96 ± 14 s |
| islands | 10/10 · 128 ± 11 s | 10/10 · 134 ± 15 s | 10/10 · 90 ± 10 s | 10/10 · 83 ± 5 s |
| rooms | 10/10 · 154 ± 24 s | 10/10 · 152 ± 11 s | 10/10 · 104 ± 8 s | 10/10 · 112 ± 11 s |
| aisles | 7/10 · 232 ± 26 s | 6/10 · 247 ± 34 s | 9/10 · 203 ± 40 s | 9/10 · 199 ± 30 s |

Again there was no contact or wall hit. Paired by seed, the auction covered the floor 38 to 61 s
sooner than the frontier on average on every floor. On the aisles, where only 7 seeds paired, the
interval (-52.6 ± 52.6 s) reaches zero.
[fresh-seeds.md](fresh-seeds.md) has the full tables.

## How it ran

On CMPS-A91453, at below-normal priority, beside a cvcpkg builder and other CoPH runs. Python 3.11.13,
numpy 2.4.6 and torch 2.8.0 (CPU), from cvcpkg. Each run used an exported snapshot of the branch,
so later commits did not change a running job.

| run | code | started (UTC) | took | command |
|---|---|---|---|---|
| classical, 5 floors × 10 seeds × 2 arms | 0b44d6c | 2026-12-18 07:58 | 9 min | `python -m grl_snam.coph.baselines.ladder --out <dir> --workers 6` |
| MAPPO, open floor, to 40 iterations | bb2bd40 | 07:31 | 33 min of training | `python -m grl_snam.coph.baselines.mappo --out <dir> --floor open --iterations 40` |
| CommNet, open floor, to 40 iterations | 0b44d6c | 08:08 | 13 min of training | the same, with `--message 16` |
| classical, seeds 82000-82009 | 6a320d5 | 08:29 | 3 min | the classical command, with `--seeds 82000 ... 82009` |
| MAPPO, from 40 to 250 iterations | 6a320d5 | 17:49 | 98 min of training | the MAPPO command, with `--iterations 250` |
| CommNet, from 40 to 250 iterations | 6a320d5 | 19:38 | 61 min of training | the CommNet command, with `--iterations 250` |
| report | f3c66aa | 21:06 | 12 min | `python -m grl_snam.coph.baselines.ladder --out <dir> --report-only --coph-episodes <ladder run> --learned <mappo> <commnet>` |

- The MAPPO run was started for 100 iterations and stopped after 10, because it was running at a
  quarter of a core. It was resumed from its iteration-10 checkpoint to 40. The part of iteration
  11 it had begun was dropped, with the 32 training episodes then in progress: the resumed run
  started new ones, on seeds not used before. The first ten iterations' log rows are the ones the
  first run wrote.
- Both runs stopped at 40 iterations, within the hour a run could take unasked, and were resumed
  from their iteration-40 checkpoints to 250 once Joe approved the longer runs, one after the
  other. Each resume again dropped the 32 training episodes in progress, 120 decisions into them.
- The environment and trainer are the same in bb2bd40, 0b44d6c and 6a320d5, except that 6a320d5's
  trainer evaluates the untrained policy when it starts from nothing (not on a resume).
- The untrained point of each curve was added after the first 40 iterations, by the trainer of
  6a320d5. It evaluates the untrained policy with its own random generator. Retraining each run's
  first iteration with it reproduced the run's first log row to every digit, so the untrained
  policy is the run's own.
- `--coph-episodes` points at the ladder run on b6ee54b, on every floor: CVC-Lab/GRL-SNAM#250's
  code, merged as 86c437b. Its `ladder.json` is [docs/coph-ladder](../coph-ladder/README.md)'s.
  This page's first version compared the classical arms with the earlier run
  ([docs/coph-ladder/router-fix](../coph-ladder/router-fix/README.md)). The classical arms
  themselves were not run again, since they do not use CoPH's code.
- The report ran first on 86c437b, then on f3c66aa, which adds the trained policies' pairs and
  coverage by 120 s to the paired table. Everything else in its tables, and its charts, came out the
  same.
