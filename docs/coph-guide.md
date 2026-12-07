# CoPH-Stagewise in 3-D: a guide to the demo

GRL-SNAM carries CoPH-Sense's CoPH-Stagewise as `grl_snam.coph` (vendored at upstream `c1f1ff3`)
and shows its two demos, crossing and hazard, in a 3-D viewer, `grl-snam ariadne coph`. The same
viewer shows demo 2c, GRL-SNAM's own: two robots clean a floor together while spills appear
([its section](#demo-2c-two-robots-clean-a-floor-while-spills-appear)). Two pages run in your
browser, with nothing to install:

- **The playback page**: the 3-D viewer, both arms side by side, playing the reference's own
  episodes with a guided walkthrough.
  - crossing: <https://transfix.github.io/grl-snam-demos/coph/live/?demo=crossing>
  - hazard: <https://transfix.github.io/grl-snam-demos/coph/live/?demo=hazard>
  - coverage (demo 2c, three arms): <https://transfix.github.io/grl-snam-demos/coph/live/?demo=coverage>
- **The computing page**: libcvc's C++ port of the learner and fleet computes the crossing as you
  watch, and you can switch the packets off and on:
  <https://transfix.github.io/grl-snam-demos/coph/native/>
- **The poster** links both pages. It has the walkthrough video (2:36), and it says what the
  reference does and does not establish: <https://transfix.github.io/grl-snam-demos/coph/>. Its
  [demo 2c section](https://transfix.github.io/grl-snam-demos/coph/#demo-2c) has that demo's own
  walkthrough video, its measured numbers and what they do not show.

This guide covers:
- what each demo runs;
- what everything on the screen means;
- how the two pages differ from each other and from computing a run yourself;
- how to run the demos on your own machine.

![The crossing at 52 s: the four windows and the two arms](img/coph/window.jpg)

## What runs

Each demo shows **two arms side by side**, one episode each: communication off on the left, CoPH
on the right. They use the same seed and the same code, so communication is the only difference.
Both episodes come from the vendored runner, unchanged: the viewer only reads them, and their
outcomes are the reference's (GRL-SNAM's vendored copy reproduces upstream's 40 episodes field for
field).

### The method, in the numbers the demos use

- **Stages.** Each agent learns its route in 3 m × 4 m stages. It keeps the current stage and the
  two before it, and revises them as new evidence comes in.
- **The field.** Each stage holds a risk field `r`: a softplus of a 4 × 4 grid of radial basis
  functions (width 0.8 m), fitted to the risk readings the agent senses within 1.25 m. With the
  obstacle barriers and the goal it makes the potential `V`.
- **The plant.** A point of unit mass: `q' = v`, `v' = −d v + u`. It is commanded by
  `u = −∇V − 1.4 v`, with `|u| ≤ 3`. The control step is 0.12 s.
- **The learner.** Every 8 control steps (0.96 s) an update proposes a new field, a damping
  estimate `d` and a policy `π` (risk and barrier weights, from replay). A validation gate keeps
  the update only if the held-out losses get no worse by more than a slack of 0.003.
- **The ledger.** Work, heat (what the damping dissipates) and the change in kinetic energy
  balance to about 1e-15 a step. Every jump in the shaping energy that a revision causes is
  booked apart from the physical work.
- **Packets.** On the same 8-step cadence, an agent sends at most 4 field anchors (position, value
  and gradient), a covariance and provenance. In crossing, a packet also reports the doors its
  sender has sensed. A receiver takes a packet in only under its own gate.

### Crossing

Two agents start at opposite ends of a corridor maze, each bound for the other's start: agent 0
(orange) in the west, agent 1 (blue) in the east. Two doors in the maze are shut, and neither
agent knows where.

- **Left, communication off** (arm `disabled`): each agent finds every door itself.
- **Right, CoPH both ways** (arm `reciprocal_fixed`): what one agent senses reaches the other, who
  can turn away from a door it has never seen.
- Seed 76000, a 2,500-step horizon (300 s). On this seed sharing saves the team 27.1 m of
  detour, as the reference reports over its own 2 seeds × 4 arms.
- The vendored runner has two more arms, one-way sharing each way (`one_way_01`, `one_way_10`),
  which you can run yourself.

### Hazard ('severe')

A graded hazard (red) lies across the middle corridor. A risk-tolerant scout (orange, risk weight
0.25) crosses first. A risk-averse carrier (blue, risk weight 6) leaves the same start 25 s later,
for the same goal.

- **Left, communication off** (arm `none`): the carrier knows nothing of the hazard until it
  drives in.
- **Right, the shared field** (arm `field`): the scout sends what it has fitted. The carrier's
  router prices the scout's field at the carrier's own risk weight, and it takes the north
  corridor.
- Seed 79000, an 1,800-step horizon (216 s). The carrier's cost (time + risk) is 151.9 with
  communication off and 83.8 with the shared field.
- The reference's result is over 1 seed × 4 scenes × 8 arms. The other scenes (`mild`,
  `moderate`, `double_mild`) and arms (`occupancy_0p1`, `occupancy_0p25`, `occupancy_1`,
  `decision`, `raw`, `no_learning`) run on your own machine.

## What the playback page shows

This section covers the 3-D viewer, which is the same in the playback page and on your machine.
The computing page is simpler and has [its own section](#the-computing-page).

### The window

The numbers refer to the picture at the top.

1. **Headline.** Its first line names the demo and the two arms; while the walkthrough plays, it
   shows the walkthrough's caption instead (yellow). Then, in the roadmap's labels:
   - **green:** what the reference established, with its own seed counts;
   - **white:** this run's own number, once both arms have finished;
   - **amber:** what the reference has not established: any gain from replay (it runs in both
     arms), from the receiver's field fitting (it runs in the CoPH arm), or from adaptive-rate
     sharing (not exercised: the arms export every 0.96 s);
   - **amber:** that the validation gate cannot reject. Its slack, 0.003, is about 100 times the
     typical held-out field loss, and the reference's 40 episodes kept all 5,212 updates. The line
     counts this run's updates so far: kept, rejected, and kept with a worse held-out loss (and by
     how much at most);
   - **grey:** the run's state: finished or running, goals, wall hits, and where the run came
     from. A wall hit is an agent's step ending in geometry, which ends its run; the reference's
     "collisions" are these. Once the run is finished it also counts the contacts between the
     agents (their drawn cars overlapping) and their closest approach, and whenever two driving
     agents are within 0.3 m it says they pass through each other: CoPH-Stagewise models no
     contact between agents.
2. **CoPH**, the controls.
   - *Position* scrubs through the run (0 to 1), and *time* reads the play head against the run's
     end.
   - *Playing*, *Loop* and *Speed* (0.1× to 8×) control playback. *Live* follows the newest
     moment of a run that is still being computed; in the page the run is already finished.
   - *Heat map* picks what the floors show: the true risk field, or agent 0's or agent 1's own
     fitted `r`.
   - *Camera* picks the overview of both arms, or a camera that follows agent 0 in the right
     arm. After you have moved the camera, switching to Follow and back to Overview puts it back.
   - *Learning panels* shows or hides the Learning window.
   - *Walkthrough*, the step counter, and *Back*, *Next* and *Restart* drive the scripted
     walkthrough (below). Unticking Walkthrough hands the run back to you.
3. **Learning**: what one agent's learner (*Agent*) measured at each of its updates, in both
   arms.
   - The top chart is the held-out field loss before (dots) and after (line) each update. The gate
     compares these, and its threshold, before + 0.003, is the dotted line for the right arm.
   - The bottom chart is a statistic *Show* picks:
     - the agent's own field against the truth, `|r − r_true|`, where it has sensed (with a 10–90 %
       band) and where it has not;
     - the damping estimate against the world's;
     - `π` (risk and barrier weights, from replay; no gain from replay is established);
     - the held-out plant loss;
     - the replay cost after each update's line search.
   - Both charts mark when the agent first knew of a door ("door (arm)") and when it reached its
     goal ("goal (arm)"). A cursor stands at the play head, and a click on either chart seeks
     there.
4. **Agents**: one row per agent per arm. In crossing the agents are "0 west" and "1 east"; in
   hazard, "scout .25" and "carrier 6", by risk weight.
   - *status*: waiting (not yet started), driving, arrived, hit a wall or timed out;
   - *ver*: the learner's version;
   - *π r\** and *π b\**: the policy's risk and barrier weights;
   - *d*: the damping estimate;
   - *acc/rej*: updates the gate kept and rejected;
   - *last*: the last update's reason;
   - *sent B* and *recv B\**: packet payload bytes sent and received;
   - the energy ledger in J for unit mass: *work*, *heat*, *dKE*, *shaping* (the energy jumps
     revisions caused) and *residual* (dKE − work + heat; about 1e-15);
   - The starred columns, and the amber note under the table, flag what runs here but has not been
     established: `π` comes from replay, and what an agent receives feeds its field fit.
5. **The left arm**: communication off.
6. **The right arm**: CoPH.

### On a floor

![The CoPH arm of the crossing at 6.0 s, close up](img/coph/floor.jpg)

1. **A car.** Each agent is drawn as a car, the Humvee's model scaled to a RoboRacer's 0.58 m (a
   box when the model is not installed), heading along its velocity. The car is for display only:
   CoPH drives a point. Agent 0 is orange and agent 1 blue, in every arm.
2. **The sensor disc**, 1.25 m around a driving agent: what it can sense.
3. **The kept stages**: an outline per stage the agent keeps, in its colour, the newest brightest.
4. **A goal**: a pyramid in the colour of the agent bound for it. Here it is agent 1's, at the
   west end, where agent 0 starts.
5. **A door** (crossing): a full-width slab across a corridor. It is drawn once an agent of that
   arm has sensed it, or has been told about it.
6. **A packet**: an arc from where the sender was to the receiver, at delivery. It is green when
   the receiver's gate accepted the update that took the packet in, red when not, and wider for
   more bytes. It stays up 2.5 s of simulated time.
7. **The nameplate**, naming the arm.
8. **Off the network**: the dark ground lies outside the surveyed corridors. The light corridors
   carry the heat map. Each agent's path so far is drawn as a thin line in its colour (in the
   window picture above).

**The heat map.** The true risk field is flat in crossing, which has no risk patches, and is the
red patch in hazard. An agent's own `r` is drawn only over the stages it keeps (uncoloured
elsewhere), on the same scale as the truth, so you can watch its fit find the hazard.

![The hazard at 38 s: the scout has arrived; on the right its field reaches the carrier](img/coph/hazard.jpg)

### The walkthrough

The page opens on a scripted walkthrough of its demo. Each step moves the camera, plays part of
the run (sometimes slower or faster), and holds while its caption is read. The run keeps playing
slowly during holds and camera moves. The captions' times come from the episode itself.

![Walkthrough, crossing step 2: agent 1's packet reaches agent 0](img/coph/walkthrough-crossing.jpg)

- **Crossing, 8 steps:**
  1. the setup;
  2. agent 1 senses the middle door at 4.0 s, and its packet reaches agent 0 at 4.8 s, who turns
     north before seeing the door;
  3. the north door is reported the other way;
  4. on the left, with no communication, each agent finds the middle door itself;
  5. on the left, both find the north door too;
  6. a close-up where the two CoPH agents pass through each other (63.5 s), because the reference
     models no contact between agents;
  7. the arrivals;
  8. this seed's saving, with agent 0's held-out loss against the gate in the Learning window.
- **Hazard, 7 steps:**
  1. the setup;
  2. the scout drives through, with the floors showing the scout's own `r` picking the hazard up;
  3. the scout's packets reach the carrier at 26.0 s, before it has sensed anything, and it takes
     the north corridor;
  4. on the left, the carrier's own `r` finds the hazard only once it drives in, and it turns back;
  5. the arrival on the right;
  6. the arrival on the left;
  7. the carrier's cost in each arm, with the carrier's held-out loss in the Learning window.

![Walkthrough, hazard step 3: the scout's field reaches the carrier](img/coph/walkthrough-hazard.jpg)

## Demo 2c: two robots clean a floor while spills appear

![Demo 2c at 45 s, seed 81000: communication off, shared coverage, and shared coverage with CoPH's spill field](img/coph/coverage.jpg)

Demo 2c is the CoPH researchers' request for two agents that share and complete a task. It is
GRL-SNAM's own demo: CoPH-Sense has no coverage or spill demo, so nothing in it comes from the
reference. CoPH's learner, router, packets and validation gate are the vendored ones, unchanged
([`coverage_demo.py`](../grl_snam/coph/coverage_demo.py)). The playback page shows it at
<https://transfix.github.io/grl-snam-demos/coph/live/?demo=coverage>, with three arms side by side.

### What runs

**The floor** is 8 × 6 blocks of 1 m on a lattice of lanes 1 m apart, which the vendored maze
router routes on (the hazard demo's network world).
- Coverage is counted in 0.5 m cells. A cell is covered when a robot's centre passes within 0.6 m
  of its centre, so a pass along a lane covers that lane's blocks with 0.1 m to spare.
- A block is covered when its four cells are.

**The robots** are CoPH's own point mass, an omnidirectional base (Aditya's answer 4), drawn as a
round robot. Both start at 0 s, in opposite corners.
- **The cleaner** (orange, agent 0, risk weight 0.25, the hazard demo's scout weight) mops. It is
  drawn to spills, and cleans one by driving within 0.5 m of its centre.
- **The avoider** (blue, agent 1, risk weight 6, the hazard demo's carrier weight) vacuums and
  keeps off wet floor.
- Each prices the spill field at its own weight, as the hazard demo's agents price its hazard: the
  router's cost for a stretch of lane is its length × (1 + 4 w r).

**The spills.** Each seed has three, at uniform times between 8 and 60 s.
- Each is a Gaussian risk patch, σ 0.45 m and peak 1.5 (the hazard demo's 'severe' peak).
- Each sits at a node at least 2 m from both starts and 2.5 m from the others, moved by up to
  0.15 m.
- A robot senses a spill as it senses any risk: CoPH's 21 readings within 1.25 m.

**The task** is every cell covered and every spill cleaned. The episode ends when the task is
done, or at 300 s (2,500 control steps).

**What a robot knows.**
- Its own path, so the cells it covered.
- Its own sensor readings. A node is wet when a reading nearest it is at least 0.3, and dry when
  every reading nearest it is below 0.15.
- Anything more depends on the arm.

**The robots avoid each other.** CoPH's agents do not see each other. As points they would drive
through each other, and until this change they did, in 28 of the 60 episodes, while the viewer's
"0 collisions" counted only a robot leaving the lanes. Now:
- Each robot senses the other within 1.25 m, in every arm, as it senses spills: a sensor, not a
  message.
- The sensed robot goes into the robot's own safety layer, the vendored controller's CBF
  projection and step guard, never into its router or its map
  ([`VENDORED.md`](../grl_snam/coph/VENDORED.md), change 10).
  - The guard keeps the centres 0.72 m apart: neither the robot's step nor its braking path after
    it may come closer. Bodies touch under 0.6 m, so that leaves one step of the other robot's
    motion. The projection holds that disc too, so at 0.72 m a robot can still slide past the
    other or back away; without it, one run (seed 81006) held both robots braking for 160 s.
  - The projection keeps the robot 0.9 m from the other's centre shifted 0.15 m to its left. While
    the other is ahead, the controller's target also moves up to 0.5 m to the robot's right. Two
    robots meeting in a lane both move over to their right and pass.
- Avoidance alone can stall: two robots whose routes each run through the other's node hold each
  other off for good. So the cleaner has right of way. When either robot has been held up for 1 s
  (the other in range, the safety layer acting, slower than 0.05 m/s), the avoider gives way. It
  drives to the neighbouring node farthest from the cleaner's line of travel, and waits there until
  the cleaner is out of range or 4 s have passed. That time counts as idle.
- A contact (centres under 0.6 m) ends the episode as a failure, like a robot leaving the lanes.

**Two approaches.** Aditya's answer 1 asked for both mapless navigation and navigation in a
dynamic environment, which could mean either of two ways to put coverage into CoPH. Both run:
- **Above CoPH** (the arms `off`, `coverage`, `coverage_field`). A planner picks each robot's next
  goal from its known covered map, and CoPH navigates there as it does to a mission goal.
  - The planner commits to a run along a lane. The run goes through the nearest uncovered block,
    along whichever lane has more uncovered blocks in a row; the robot enters at the nearer end and
    drives to the far end.
  - It shares the run as a claim, which the other robot leaves alone. A claim lapses 3 s after the
    last coverage message (`CLAIM_LAPSE`), as when a robot runs out of [byte budget](#byte-budgets).
- **In CoPH's task potential** (the `vtask_` arms). There is no planner and no claim.
  - At every control step the goal is the nearest uncovered block by the robot's own route cost.
    For the cleaner, a known spill counts at a third of its cost.
  - CoPH's task term, ½k|q − target|² with the router's target toward that goal, so descends
    ½k·d(q, U)², the squared distance to the uncovered floor U. U shrinks as either robot covers
    floor.
- In both, the cleaner goes to the spills it knows of first, and the avoider leaves the blocks it
  believes wet to the cleaner. A robot with nothing left that it knows of patrols the block
  visited longest ago; that time counts as idle.

**The arms** differ only in what the robots send each other every 0.96 s. The main runs set no byte
budget (Aditya's answer 2). [Byte budgets](#byte-budgets) below runs four of them.

| Arm (above CoPH) | Arm (in V_task) | What is shared |
|---|---|---|
| `off` | `vtask_off` | nothing |
| `coverage` | `vtask_coverage` | a coverage message: the cells visited since the last one, the claim (above CoPH only), and the nodes believed wet that were since found dry |
| `coverage_field` | `vtask_coverage_field` | the coverage message, and CoPH's own field packets as the hazard demo's `field` arm sends them |

A field packet that the receiver's learner accepts tells its planner of wet floor too.
- The receiver's router already prices the packet's anchors, as in the hazard demo.
- An anchor at or above 0.3 inside the sender's sensor disc when it sent counts as sensed then.
- Any other anchor is the sender's older evidence, from its retained stages. It does not make wet a
  node the receiver has since found dry.

### What it measured

Every arm ran on 10 paired seeds (81000–81009), 60 episodes in all. A seed gives every arm the
same spills, starts and sensor noise, so on any seed the difference between two arms is the arms'
alone. Each cell below is the mean over the seeds, with a 95 % t interval.
- **done**: the task finished within 300 s.
- **covered**: when the last cell was covered.
- **spill known after / cleaned after**: per spill, how long after it appeared the cleaner first
  believed the floor wet there, and when it was cleaned; averaged over the spills.
- **overlap**: the share of the floor both robots covered.
- **efficiency**: cells covered, over the cells each robot covered summed (1 is no overlap).
- **idle**: time spent patrolling, with nothing left that the robot knew of.
- **kB**: bytes sent by both robots.

| arm | done | task (s) | covered (s) | last spill cleaned (s) | spill known after (s) | spill cleaned after (s) | overlap | efficiency | idle, cleaner (s) | idle, avoider (s) | coverage kB | field kB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | 10/10 | 137.1 ± 11.6 | 134.2 ± 13.5 | 115.8 ± 19.3 | 32.7 ± 11.1 | 36.8 ± 11.1 | 70% ± 11 | 0.59 ± 0.04 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0 ± 0 | 0 ± 0 |
| `coverage` | 10/10 | 136.7 ± 35.4 | 92.0 ± 8.6 | 133.0 ± 38.1 | 38.0 ± 15.0 | 42.1 ± 15.0 | 34% ± 16 | 0.76 ± 0.08 | 47.9 ± 33.4 | 49.6 ± 37.3 | 66 ± 17 | 0 ± 0 |
| `coverage_field` | 10/10 | 108.1 ± 15.5 | 99.6 ± 6.2 | 92.8 ± 21.0 | 15.6 ± 7.7 | 26.5 ± 7.7 | 24% ± 10 | 0.81 ± 0.06 | 15.3 ± 18.1 | 10.3 ± 18.2 | 52 ± 7 | 3568 ± 489 |
| `vtask_off` | 10/10 | 151.2 ± 12.9 | 151.2 ± 12.9 | 110.7 ± 14.4 | 32.5 ± 8.5 | 38.1 ± 8.4 | 78% ± 10 | 0.56 ± 0.03 | 0.0 ± 0.0 | 0.8 ± 1.5 | 0 ± 0 | 0 ± 0 |
| `vtask_coverage` | 10/10 | 121.5 ± 13.7 | 105.1 ± 8.8 | 115.9 ± 16.5 | 35.5 ± 8.4 | 39.9 ± 8.6 | 26% ± 10 | 0.80 ± 0.06 | 14.6 ± 16.0 | 21.0 ± 16.2 | 57 ± 7 | 0 ± 0 |
| `vtask_coverage_field` | 10/10 | 109.9 ± 7.3 | 105.0 ± 10.8 | 97.6 ± 11.6 | 12.9 ± 4.4 | 33.3 ± 8.2 | 21% ± 3 | 0.83 ± 0.02 | 0.8 ± 1.7 | 11.0 ± 8.5 | 51 ± 3 | 3703 ± 381 |

| difference, same seed | task (s) | covered (s) | last spill cleaned (s) | spill known after (s) | spill cleaned after (s) | overlap | efficiency | idle, cleaner (s) | idle, avoider (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coverage` − `off` | -0.3 ± 31.2 | -42.2 ± 14.4 | +17.2 ± 26.9 | +5.3 ± 9.9 | +5.3 ± 9.9 | -36% ± 14 | +0.17 ± 0.08 | +47.9 ± 33.4 | +49.6 ± 37.3 |
| `coverage_field` − `coverage` | -28.6 ± 25.0 | +7.7 ± 8.9 | -40.2 ± 28.4 | -22.4 ± 12.8 | -15.6 ± 11.2 | -10% ± 10 | +0.05 ± 0.05 | -32.6 ± 20.5 | -39.4 ± 27.7 |
| `coverage_field` − `off` | -29.0 ± 17.5 | -34.5 ± 15.8 | -23.0 ± 24.3 | -17.1 ± 13.1 | -10.4 ± 11.7 | -46% ± 14 | +0.22 ± 0.07 | +15.3 ± 18.1 | +10.3 ± 18.2 |
| `vtask_coverage` − `vtask_off` | -29.8 ± 22.3 | -46.2 ± 14.0 | +5.2 ± 22.0 | +3.0 ± 7.2 | +1.8 ± 7.6 | -53% ± 16 | +0.24 ± 0.08 | +14.6 ± 16.0 | +20.1 ± 16.6 |
| `vtask_coverage_field` − `vtask_coverage` | -11.6 ± 19.0 | -0.1 ± 11.4 | -18.3 ± 21.0 | -22.7 ± 9.5 | -6.7 ± 8.8 | -5% ± 12 | +0.02 ± 0.07 | -13.8 ± 16.1 | -9.9 ± 18.4 |
| `vtask_coverage_field` − `vtask_off` | -41.4 ± 15.6 | -46.3 ± 17.4 | -13.1 ± 15.8 | -19.7 ± 9.7 | -4.8 ± 7.8 | -57% ± 11 | +0.26 ± 0.04 | +0.8 ± 1.7 | +10.2 ± 8.1 |
| `vtask_off` − `off` | +14.2 ± 20.1 | +17.1 ± 22.7 | -5.1 ± 18.6 | -0.2 ± 12.7 | +1.3 ± 13.8 | +8% ± 16 | -0.03 ± 0.06 | 0.0 ± 0.0 | +0.8 ± 1.5 |
| `vtask_coverage` − `coverage` | -15.2 ± 43.3 | +13.1 ± 12.0 | -17.1 ± 46.5 | -2.5 ± 18.4 | -2.2 ± 18.7 | -8% ± 21 | +0.04 ± 0.12 | -33.3 ± 40.9 | -28.7 ± 46.1 |
| `vtask_coverage_field` − `coverage_field` | +1.8 ± 15.5 | +5.3 ± 15.2 | +4.8 ± 18.7 | -2.8 ± 7.8 | +6.8 ± 9.4 | -3% ± 11 | +0.01 ± 0.07 | -14.5 ± 18.6 | +0.8 ± 22.0 |

The robots' avoidance of each other, per arm:
- **contacts**: episodes in which the robots touched (centres under 0.6 m), which ends the episode
  as a failure.
- **closest approach**: the robots' least centre distance in an episode; the mean over the seeds,
  and the least over them.
- **avoiding**: seconds in which a robot's safety layer changed its command while it sensed the
  other robot, summed over both robots.
- **gave way**: how often the avoider gave way to the cleaner in an episode.

| arm | contacts | closest approach, mean (m) | closest approach, least (m) | avoiding (s, both) | gave way |
|---|---:|---:|---:|---:|---:|
| `off` | 0/10 | 0.99 ± 0.12 | 0.75 | 3.2 ± 3.0 | 0.0 ± 0.0 |
| `coverage` | 0/10 | 1.02 ± 0.25 | 0.73 | 8.2 ± 7.6 | 0.4 ± 0.6 |
| `coverage_field` | 0/10 | 1.07 ± 0.20 | 0.85 | 2.0 ± 1.4 | 0.0 ± 0.0 |
| `vtask_off` | 0/10 | 0.94 ± 0.14 | 0.72 | 12.1 ± 10.4 | 0.2 ± 0.3 |
| `vtask_coverage` | 0/10 | 0.83 ± 0.05 | 0.75 | 14.2 ± 7.5 | 0.3 ± 0.3 |
| `vtask_coverage_field` | 0/10 | 0.93 ± 0.09 | 0.80 | 9.1 ± 8.3 | 0.2 ± 0.3 |

What it shows:
- **Every episode did the task, and the robots never touched.** All 60 finished within 300 s,
  with no wall hit and no contact. The robots' centres came no closer than 0.72 m (they touch under
  0.6 m), and the avoider gave way in 9 of the 60 episodes (11 times in all). Every step's energy
  residual is below 1e-15. The avoider spent no time on wet floor in five arms, and 9 s in one
  `vtask_coverage` episode: it senses a spill from 1.25 m away and routes round it, told or not.
- **Shared coverage splits the floor, but slows spill finding** (above CoPH, `coverage` against
  `off`). The floor is covered 42 ± 14 s sooner, overlap falls from 70 % to 34 %, and efficiency
  rises from 0.59 to 0.76. The task time does not move (−0.3 ± 31 s). Each robot now covers about
  half the floor, so a spill that appears in the avoider's half after the cleaner has left is not
  seen by the cleaner until it patrols. The robots idle about 50 s each, and the last spill is
  cleaned 17 s later on average than with no communication.
- **CoPH's spill field fixes that** (`coverage_field` against `coverage`).
  - The cleaner learns of a spill 22 ± 13 s sooner (16 s after it appears instead of 38), cleans
    it 16 ± 11 s sooner, and idles 33 s less.
  - The task takes 108 s, against 137 s both with no communication (−29 ± 18 s) and with shared
    coverage alone (−29 ± 25 s).
  - The floor is covered 8 ± 9 s later, as the cleaner leaves its lane for spills sooner, which
    10 seeds do not resolve.
- **Coverage in V_task shows the same pattern.**
  - With nothing shared, the step-by-step descent covers the floor 17 ± 23 s more slowly than the
    planner's lane runs, which 10 seeds do not resolve. Its target is always the nearest uncovered
    block, so the pull on the robot stays weak.
  - With coverage and the field shared, the task takes 110 s, 41 ± 16 s sooner than with nothing
    shared. The field's gain over shared coverage alone (−12 ± 19 s) is not resolved.
- **At equal sharing, the two approaches are not told apart by 10 seeds.** With coverage and the
  field, the task time differs by 2 ± 16 s, and the overlap is 21 % (V_task) against 24 % (above
  CoPH). The planner's claims did not cut overlap below what a shared map alone gives.
- **Avoiding each other.** With the other robot in range, the robots' safety layers changed their
  commands for 2–14 s an episode on average (both robots together), most in the V_task arms. The
  closest approach in an arm averaged 0.83–1.07 m.
- **Bytes.** The coverage messages come to 51–66 kB an episode for both robots. CoPH's field
  packets come to about 3.6–3.7 MB, some 70 times more. No byte budget was set; see
  [Byte budgets](#byte-budgets) for what one costs.
- **The gate rejects here.** The validation gate rejected 41–125 updates an arm (1–5 %), where
  demo 2a's episodes kept every update. A spill that appears raises the held-out field loss.

Ten paired seeds is five times the reference's crossing protocol (2 seeds). It resolves the main
effects:
- shared coverage on time to cover and overlap;
- the field on spill detection and idle time, and above CoPH on the task time against shared
  coverage alone;
- either approach with coverage and the field, against communication off.

The smaller effects above are reported with intervals that include zero.

`grl-snam coph coverage --out DIR` reruns them (about 15 minutes an episode on one core); its
`REPORT.md` holds every column and comparison.

### Byte budgets

Aditya suggested trying variations. `--byte-budget B` gives each robot B bytes for the episode,
counted as CoPH counts them: everything it sends, field payload, status, acks and coverage messages.
- A message that would take its sender past the budget is not sent.
  - A field exchange goes only if the query and the payload fit the sender's budget and the reply
    fits the receiver's. CoPH's own staggered demo charges the status before it checks the payload,
    which spends a robot's last bytes on exchanges that never finish.
  - An ack that does not fit is not counted.
  - A coverage message that is not sent hands its visits and dried nodes on to the next one.
- Each robot's field packet goes before its coverage message, so the field spends the budget first.
- Above CoPH, a robot drops the other's claim 3 s after the other's last coverage message, and keeps
  what the other last said it swept. Unbudgeted a robot hears one at least every 0.96 s (in all 20
  of the main runs' episodes that share coverage above CoPH), so the main runs are unchanged.

The budgets are 1 MB, 240 kB (the staggered demo's default), 60 kB and 15 kB a robot. With the field
a robot sends 1.5–2.8 MB unbudgeted, so every budget binds. Coverage alone sends 21–58 kB a robot,
so its arms ran at 15 kB only. Each budget ran on the 10 seeds above, 100 episodes in all.
- **task (s)**: over the episodes that finished.
- **vs unbudgeted** and **vs off**: the paired difference against the same seed's episode in the
  main runs, the same arm unbudgeted and the arm with nothing shared.
- **sent**: per robot.
- **field stopped** and **coverage stopped**: when a robot's first field exchange or coverage message
  was not sent, averaged over the robots that reached it (their count in brackets).
- **claim lapsed**: when a robot first dropped the other's claim, averaged the same way. Above CoPH
  only; the `vtask_` arms have no claims.

| arm | budget | done | task (s) | vs unbudgeted (s) | vs off (s) | covered (s) | spill known after (s) | sent (kB) | field stopped (s) | coverage stopped (s) | claim lapsed (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coverage` | none | 10/10 | 137 ± 35 | | -0 ± 31 | 92 ± 9 | 38 ± 15 | 32.9 ± 8.5 | - | - | - |
| `coverage` | 15 kB | 9/10 | 115 ± 24 | -10 ± 21 | -21 ± 19 | 94 ± 9 | 29 ± 13 | 14.9 | - | 62 (20) | 64 (20) |
| `coverage_field` | none | 10/10 | 108 ± 16 | | -29 ± 18 | 100 ± 6 | 16 ± 8 | 1810 ± 248 | - | - | - |
| `coverage_field` | 1 MB | 10/10 | 128 ± 48 | +20 ± 33 | -9 ± 47 | 95 ± 6 | 24 ± 18 | 993 ± 10 | 62 (20) | 73 (15) | 72 (13) |
| `coverage_field` | 240 kB | 10/10 | 132 ± 16 | +24 ± 21 | -5 ± 16 | 118 ± 11 | 33 ± 9 | 239.9 | 16 (20) | 29 (20) | 31 (20) |
| `coverage_field` | 60 kB | 10/10 | 131 ± 19 | +23 ± 26 | -6 ± 23 | 121 ± 14 | 29 ± 12 | 59.9 | 5 (20) | 19 (20) | 21 (20) |
| `coverage_field` | 15 kB | 10/10 | 135 ± 12 | +27 ± 18 | -2 ± 19 | 130 ± 11 | 30 ± 12 | 14.9 | 2 (20) | 13 (20) | 15 (20) |
| `vtask_coverage` | none | 10/10 | 121 ± 14 | | -30 ± 22 | 105 ± 9 | 36 ± 8 | 28.4 ± 3.3 | - | - | - |
| `vtask_coverage` | 15 kB | 10/10 | 140 ± 26 | +18 ± 18 | -11 ± 35 | 114 ± 12 | 40 ± 10 | 14.9 | - | 64 (20) | - |
| `vtask_coverage_field` | none | 10/10 | 110 ± 7 | | -41 ± 16 | 105 ± 11 | 13 ± 4 | 1877 ± 192 | - | - | - |
| `vtask_coverage_field` | 1 MB | 10/10 | 118 ± 11 | +8 ± 10 | -33 ± 16 | 115 ± 14 | 16 ± 6 | 997 ± 6 | 62 (20) | 85 (17) | - |
| `vtask_coverage_field` | 240 kB | 10/10 | 126 ± 12 | +16 ± 15 | -25 ± 20 | 125 ± 13 | 35 ± 8 | 239.9 | 16 (20) | 38 (20) | - |
| `vtask_coverage_field` | 60 kB | 10/10 | 130 ± 13 | +20 ± 12 | -22 ± 14 | 126 ± 10 | 31 ± 11 | 59.9 | 5 (20) | 20 (20) | - |
| `vtask_coverage_field` | 15 kB | 10/10 | 128 ± 13 | +18 ± 16 | -23 ± 9 | 127 ± 14 | 28 ± 6 | 14.9 | 2 (20) | 13 (20) | - |

The field's gain over shared coverage alone, task time on the same seed (at 1 MB to 60 kB the
coverage arm is unbudgeted, since it never reaches those budgets):

| budget | `coverage_field` − `coverage` (s) | `vtask_coverage_field` − `vtask_coverage` (s) |
|---|---:|---:|
| none | -29 ± 25 | -12 ± 19 |
| 1 MB | -9 ± 33 | -3 ± 23 |
| 240 kB | -4 ± 33 | +4 ± 17 |
| 60 kB | -5 ± 37 | +8 ± 21 |
| 15 kB | +19 ± 25 (9 seeds) | -12 ± 34 |

What the claim lapse changed above CoPH, each episode against the same seed and budget run with a
claim kept for good:

| arm | budget | done, kept → lapsed | task, lapsed − kept (s) | seeds that changed | overlap, kept → lapsed |
|---|---|---|---:|---:|---|
| `coverage` | 15 kB | 7 → 9 | -18 ± 44 (7 seeds) | 9/10 | 0.42 → 0.37 |
| `coverage_field` | 1 MB | 9 → 10 | -3 ± 12 (9 seeds) | 7/10 | 0.27 → 0.30 |
| `coverage_field` | 240 kB | 10 → 10 | -6 ± 25 | 8/10 | 0.53 → 0.56 |
| `coverage_field` | 60 kB | 10 → 10 | +4 ± 14 | 9/10 | 0.50 → 0.56 |
| `coverage_field` | 15 kB | 10 → 10 | +8 ± 8 | 10/10 | 0.51 → 0.61 |

What it shows:
- **No robot went over its budget, and the robots never touched.** None of the 100 episodes had a
  contact or a wall hit. The robots' centres came no closer than 0.72 m, and every step's energy
  residual is below 1e-15.
- **The field spends the budget in seconds, and shared coverage stops with it.** A robot's field
  exchanges stop at 2 s (15 kB), 5 s (60 kB), 16 s (240 kB) and 62 s (1 MB). Its coverage messages
  stop soon after, at 13, 19–20, 29–38 and 73–85 s. With coverage alone, 15 kB lasts until 62–64 s,
  so at 15 kB sending the field as well cuts shared coverage short by about 50 s. The floor is then
  covered 19–30 s later than unbudgeted (same seed) at 240 kB and below in both approaches. At 1 MB
  10 seeds do not resolve a difference.
- **Below 1 MB the field's gain is gone.** The spills appear between 8.5 and 59 s.
  - At 1 MB the field lasts through nearly all of them. In V_task the cleaner learns of a spill
    16 s after it appears, 3 ± 3 s later than unbudgeted. Above CoPH the mean is 24 s because one
    spill, 81001's last, is found only at 293 s.
  - At 240 kB and below it learns of one after 28–35 s, 14–22 s later than unbudgeted on the same
    seed, and about as late as with shared coverage alone (36–38 s unbudgeted).
  - The field's gain over coverage alone on the task time, −29 ± 25 s (above CoPH) and −12 ± 19 s
    (V_task) unbudgeted, is not resolved at any budget.
- **What a budget costs.** In V_task, with coverage and the field, 240 kB and below costs 16–20 s
  against the unbudgeted run, resolved at each of the three. The arm is still 22–33 s sooner than
  with nothing shared at every budget. Above CoPH the cost is 20–27 s, resolved at 240 kB and
  15 kB, and no budget is told apart from nothing shared.
- **A silent robot's claim lapses.** Once a robot's coverage messages stop, the other drops its
  claim 3 s later (**claim lapsed** above). Kept for good, a claim's blocks were never covered or
  patrolled by the other robot, and 4 of the 100 episodes ran out of time with a spill left there:
  `coverage` at 15 kB on seeds 81001, 81006 and 81007, and `coverage_field` at 1 MB on 81001.
  - With the lapse three of them finish: 81006 and 81007 at 117 and 115 s, and 81001 at 1 MB at
    298 s.
  - Coverage alone at 15 kB gains most. 9 of its 10 episodes finish, and it is now 21 ± 19 s sooner
    than with nothing shared; with the claim kept, no difference was resolved.
  - With the field at 15 kB it costs time. Coverage messages stop at 13 s, and once the claims lapse
    each robot also covers blocks the other swept after that, which it never heard of. The overlap
    rises from 0.51 to 0.61 (+0.10 ± 0.07), and the task takes 8 ± 8 s longer. At 60 kB to 1 MB the
    change is not resolved.
  - Unbudgeted nothing changes: seed 81000's two arms above CoPH rerun identically.
- **One episode still ran out of time**: `coverage` at 15 kB on 81001. The floor was covered, but a
  spill in the corner block at (0, 5) was still wet at 300 s. It appeared at 46 s, about 15 s after
  the avoider had swept that block, and neither robot came within sensor range of it again.
  - Both robots were patrolling: each drives to the block it believes was visited longest ago. A
    patrol goal counts as reached 0.3 m from the block's centre, and a robot can get there without
    its brush sweeping any of the block's cells, so the block stays the oldest.
  - From 210 s the cleaner went back and forth between two such blocks, and the corner block was
    7th to 9th in line.
  - Unbudgeted, the robots reach that corner only at 211–240 s. Patrolling runs unbudgeted too, so
    changing what counts as a visit would change the main runs; this change leaves it.

`grl-snam coph coverage --out DIR --byte-budget B --arms coverage_field,vtask_coverage_field`
reruns one budget.

### On the screen

The window is demo 2a's, with three floors. Left to right they are `off`, `coverage` and
`coverage_field`; `--arms` shows the V_task arms instead.
- **The floor.** Cells the cleaner covered are orange, the avoider's are blue, and cells both
  covered are purple (the overlap). The 1 m blocks are outlined faintly.
- **The spills.** The heat map is the true risk field at the play head. A spill shows red, ringed
  in blue at twice its σ, from when it appears until it is cleaned; then a small green ring marks
  where it was. Heat map → an agent's own `r` shows that robot's fitted field instead.
- **The robots** are discs with a bump at the front. Each robot's goal is a pyramid in its
  colour, which moves when the planner picks a new goal. The sensor disc, the kept stages and the
  track are as in crossing and hazard.
- **Packets.**
  - A coverage message is a low cyan arc from where the sender was to the receiver.
  - A CoPH field packet is the higher arc of demo 2a: green when the receiver's gate accepted the
    update that took it in, red when not.
- **Headline.**
  - The green line (what the reference established) is empty: the reference has no coverage demo.
  - The cyan line says what GRL-SNAM's own paired seeds measured.
  - The white line gives this run's numbers once every arm has finished.
  - The amber lines say what is not from the reference, and count the gate's decisions so far. Unlike
    demo 2a's, this gate rejects some updates.
- **Robots** (in place of Agents), one row per arm:
  - the floor covered by either robot and by both, and the spills cleaned of those out so far;
  - then, as "cleaner / avoider": what each is doing (cover, clean, patrol, give way), the floor it covered
    itself, its idle seconds, its learner's version and accepts / rejects, the bytes it sent (CoPH
    field packets, coverage messages), its work, and the ledger's largest residual.
- **Learning** is demo 2a's. Its markers are the spills' appearances and each arm's time to cover.
  The own-field-against-truth statistic compares with the truth at each update's time, since the
  spills come and go.

### The walkthrough

The page opens on the walkthrough's eight steps:

![Walkthrough step 4, seed 81000, at 55.5 s: on the coverage + field floor the cleaner (orange) heads for the spill it found; the green arcs are field packets between the robots](img/coph/walkthrough-coverage.jpg)

1. the setup;
2. the robots splitting the floor, or not;
3. the first spill appearing;
4. when each arm's cleaner learns of it, and how (sensed, or told by a field packet);
5. when each arm cleans it;
6. the avoider keeping off wet floor;
7. each arm's time to cover and its overlap;
8. this run's numbers, with the cleaner's held-out field loss in the Learning window.

### What it does not show

- **It is a mechanism demo.** It has one floor layout, three spills per seed and the 10 seeds
  above. It is not a held-out evaluation.
- **The planner is GRL-SNAM's.** The layer, the claims and each robot's spill registry are new,
  and the reference has nothing to compare them with.
- **Cleaning is visiting.** A spill is gone the moment the cleaner's centre comes within 0.5 m of
  its centre. Wet floor stays covered: a spill does not undo coverage.
- **Stale evidence.** After the cleaner cleans a spill, the avoider's router can price the
  cleaner's older anchors there until they expire (300 s, the hazard demo's TTL). Its planner
  knows the floor is dry from the coverage message's report.
- **Avoidance is GRL-SNAM's, not learned.** CoPH-Stagewise models no contact between agents. The
  robots keep apart through a sensed disc in each one's safety layer and a fixed right of way, not
  through anything CoPH learns or shares. A robot senses the other's position and velocity
  exactly, within 1.25 m.
- **No contact dynamics.** A contact ends the episode; nothing models bodies pushing each other.
- **What demo 2a does not establish, demo 2c does not either.** That covers any gain from replay
  or from the receiver's field fitting.

## The computing page

![The computing page at 57.6 s, packets on: the green line is a packet arriving](img/coph/native.jpg)

The crossing again, computed in the page as you watch: no torch, no run file, nothing baked
when the site is built.
- **What runs:** libcvc's C++ port of CoPH-Stagewise (its learners, its fleet and the channel
  between them, which pycvc calls `NavCophFleet`), compiled to WebAssembly with the rest of the
  page.
- **Pace:** each frame runs a few control steps, 4 by default.
- **Whose demo:** libcvc's own crossing demo (`examples/ariadne/python/coph.py` and `coph.ari`,
  libcvc 4.0.10).

**The run.**
- **The world:** the crossing's maze and its two doors, one in the middle corridor and one in the
  north corridor. Agent 0 starts at the west end of the middle corridor, bound east, and agent 1
  goes the other way.
- **The seeds:** the world seeds are 152000 and 152001, the episode GRL-SNAM's golden file and
  libcvc's tests use (G12). So this is not the playback page's seed-76000 episode.
- **The packets:** with packets on, it is the playback page's right arm (`reciprocal_fixed`); with
  them off, its left arm (`disabled`).

**What you see:**

1. **CoPH crossing**, the maze from above. The corridors are light grey and the doors red.
   **Agent 0 is blue and agent 1 amber here**, the other way round from the playback page.
   - Each agent is a filled dot with its trail behind it, and a darker ring for its sensor's
     1.25 m reach.
   - The ring in an agent's colour at the far end is its goal.
   - A green line joins the two agents for a moment whenever a packet arrives.
2. **Run**, the controls and the totals.
   - *CoPH ticks per frame* (1 to 20) sets the speed.
   - *Packets between the agents* switches the sharing off (each agent learns alone) or on, and
     restarts the run.
   - *Paused* and *Restart* do what they say.
   - Under them:
     - *time*: simulated seconds, at 0.12 s a control step.
     - *packets*: sent, delivered and accepted. A packet counts as accepted when the receiver's
       next revision, with the packet folded in, passes the receiver's own gate and is committed.
     - *status*: when each agent reaches its goal, or whether it hits a wall or a door or runs
       out of steps.
3. **Agents**, one line per agent.
   - *stage*: the 3 m × 4 m stage it is learning now.
   - *version*: how many revisions it has committed.
   - *damping*: its estimate of `d`, fitted from its own motion. The world's is 0.85.
   - *policy*: (π₀, π₁), the weights its potential gives the learned risk field and the barriers.
     It starts at (1, 2).
   - *energy*: the ledger's work, heat and residual (ΔKE − work + heat), near 1e-15.
   - The plot under each line is the agent's distance to its goal over time.

**How it compares with the reference.** GRL-SNAM's live parity test
([`tests/coph/test_native_parity.py`](../tests/coph/test_native_parity.py), CI's *coph parity*
job) runs this crossing, packets on, both ways: the vendored torch runner beside `NavCophFleet`,
on the same world, seeds and sensor noise.
- **Decisions:** every decision agrees exactly: samples, routed controls, updates, every packet
  sent and delivered, and each agent's arrival step and outcome.
- **Motion:** over a whole run, states and forces agree to about 1e-8 and the committed policy to
  about 1e-10. The test allows 1e-6.
- **Energy and packets:** the energy accounts agree to 1e-9 of their terms, and packet sizes
  within 2 %.
- **What differs:** each revision's shaping jump. libcvc up to 4.0.11 books it at the goal, where
  the reference uses the routed navigation target. The page does not show it, and no decision
  reads it.

**What it does not have.**
- It runs one demo, the crossing; the hazard is not there.
- It draws a flat picture instead of the 3-D floors.
- It has no Learning window, no walkthrough and no heat map.
- The two arms are one switch instead of side by side.

## The playback page and your machine

**The playback page.** It runs the 3-D viewer, on Python, numpy and libcvc's Ariadne compiled to
WebAssembly, but torch does not run in a browser. So it plays back a **run file**
(`grl_snam.coph.runfile`, about 0.7 MB a demo) that the site's build makes with torch from the
vendored runner's episodes.

- A run file holds both arms' recorded messages: the poses, each update with its stage snapshot,
  the packets, the doors sensed and the outcomes. It also holds each floor's corridors and true
  risk field, and the Learning window's series.
- Nothing is learned in the browser: everything you see is the reference's own episode. The one
  thing the page computes is an agent's own `r` for the heat map, from the recorded stage
  weights, with numpy (equal to the vendored torch code to 1e-12).
- The page has the default arms and seeds only.
- The first visit downloads about 35 MB, almost all of it the WebAssembly runtime; later visits
  come from the browser's cache. A GPU helps: about 20 frames a second with one, a few without.

**Your machine** can run the vendored runner live, one worker process per arm, with the play head
following it (*Live*). A full crossing arm takes about 20 minutes of computing for about 130 s of
episode, and a hazard arm about 6 minutes, so a live run plays slower than real time. It can also
replay a run's episodes, or play a run file. All three give the same frames (GRL-SNAM's tests check
this).

## Running it yourself

The viewer needs torch and libcvc's Python graphics bindings (`pycvc_gl`, with its Ariadne
host). cvcpkg installs both. Run this checkout's code with them:

```bash
git clone https://github.com/CVC-Lab/GRL-SNAM && cd GRL-SNAM
cvcpkg install grl-snam-cp312 vehicle-humvee --prefix ./env && . ./env/bin/activate
export PYTHONPATH=$PWD
```

[The headless quickstart](headless-quickstart.md) has more on cvcpkg.

```bash
python -m grl_snam.ariadne coph crossing                     # live: both default arms, seed 76000
python -m grl_snam.ariadne coph hazard --scene severe        # live: none beside field, seed 79000
grl-snam coph crossing --out runs/crossing                   # every arm, headless (no viewer)
python -m grl_snam.ariadne coph crossing --from runs/crossing --arms disabled,one_way_01
python -m grl_snam.ariadne coph crossing --from runs/crossing --tour     # the walkthrough
python -m grl_snam.ariadne coph walkthrough --from runs/coph # crossing, then hazard
python -m grl_snam.ariadne coph crossing --from runs/crossing --bake crossing.coph.npz
python -m grl_snam.ariadne coph crossing --from crossing.coph.npz         # needs no torch
```

Demo 2c works the same way, with three arms:

```bash
grl-snam coph coverage --out runs/coverage                   # 10 paired seeds x 6 arms -> REPORT.md
grl-snam coph coverage --out runs/b60000 --byte-budget 60000 \
    --arms coverage_field,vtask_coverage_field                # 60 kB a robot (Byte budgets)
python -m grl_snam.ariadne coph coverage                     # live: off, coverage, coverage_field
python -m grl_snam.ariadne coph coverage --from runs/coverage --tour
python -m grl_snam.ariadne coph coverage --from runs/coverage \
    --arms vtask_off,vtask_coverage,vtask_coverage_field     # coverage in CoPH's task potential
```

`grl-snam coph coverage` resumes: episodes already under `--out` are kept, and `--summary-only`
rewrites `results.json` and `REPORT.md` from them.

- `--tour` and `walkthrough` compute any missing episodes under `--from` first (about 20 minutes
  for crossing), then replay them.
- `--heat agent0` starts on an agent's own field, `--at 60` at a given time, and `--seed`,
  `--scene` and `--arms` pick other episodes.
- `--headless --log run.npz` writes the run's log without drawing.
- [`grl_snam/ariadne/README.md`](../grl_snam/ariadne/README.md) lists every option, including
  recording a video (`--record`) and a PNG per walkthrough step (`--shots`).

The computing page's demo runs on your machine too, in the same environment. Run it from a
checkout of [libcvc](https://github.com/transfix/libcvc) whose tag matches the installed pycvc
(4.0.10 or later):

```bash
python examples/ariadne/python/coph.py                          # a window, packets on
python examples/ariadne/python/coph.py --no-packets             # each agent learns alone
python examples/ariadne/python/coph.py --headless --frames 600  # no window: the readouts, printed
```

## Where the code is

| What | Where |
|---|---|
| The method and the demos, vendored | [`grl_snam/coph/`](../grl_snam/coph/) ([`VENDORED.md`](../grl_snam/coph/VENDORED.md) records every local change) |
| Demo 2c: the floor, the spills, the planner, the runner and the metrics | [`grl_snam/coph/coverage_demo.py`](../grl_snam/coph/coverage_demo.py), [`floor.py`](../grl_snam/coph/floor.py) (no torch) |
| The episode as messages, and what the viewer draws from them | [`grl_snam/coph/feed.py`](../grl_snam/coph/feed.py), [`timeline.py`](../grl_snam/coph/timeline.py) |
| Run files | [`grl_snam/coph/runfile.py`](../grl_snam/coph/runfile.py) |
| The viewer, its walkthrough and the page's behaviour | [`grl_snam/ariadne/coph.py`](../grl_snam/ariadne/coph.py), [`docs/coph.ari`](../grl_snam/ariadne/docs/coph.ari) |
| The computing page | [`pages/coph_native.py`](../pages/coph_native.py), which runs libcvc's `examples/ariadne/python/coph.py` and `coph.ari`; libcvc's C++ CoPH is `inc/cvc/nav/coph_*.h` |
| The live parity test, torch against libcvc | [`tests/coph/test_native_parity.py`](../tests/coph/test_native_parity.py) |
| Demo 2c's tests | [`tests/test_coph_coverage.py`](../tests/test_coph_coverage.py) |
| The pages and the poster | [`pages/assemble.py`](../pages/assemble.py) (`--coph`, `--coph-native`), [`pages/site/coph/`](../pages/site/coph/), [`pages/coph_native_link.html`](../pages/coph_native_link.html) |
