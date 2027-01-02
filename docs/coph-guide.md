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
  - hazard across episodes (the carrier's episode 1 beside its episode 2,
    [its section](#the-hazard-demo-across-episodes)):
    <https://transfix.github.io/grl-snam-demos/coph/live/?demo=episodes>
  - spills that recur (demo 2c's episode 5 with and without the sites learned before it,
    [its section](#demo-2c-with-spills-that-recur)):
    <https://transfix.github.io/grl-snam-demos/coph/live/?demo=sites>
- **The computing page**: libcvc's C++ port of the learner and fleet computes the crossing as you
  watch, and you can switch the packets off and on:
  <https://transfix.github.io/grl-snam-demos/coph/native/>
- **The poster** links both pages. It has the walkthrough video (5:13), and it says what the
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
     agents (their drawn robots overlapping) and their closest approach, and whenever two driving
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
     walkthrough (below). Unticking Walkthrough hands the run back to you. The walkthrough picks
     the heat map and the Learning panels for each step until you change one; after that it
     leaves that one as you set it, until *Restart*.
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

1. **A robot.** Each agent is drawn as a round omnidirectional robot, 0.30 m in radius, the same
   as demo 2c's, with a bump at its front showing its heading. The robot is for display only:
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
the run in real time (two crossing moments in slow motion), and holds while its caption is read.
The run keeps playing slowly during holds and camera moves. The captions' times come from the
episode itself.

The page opens playing, with Playing and Live checked, as the other demos do, and they stay
checked while the walkthrough plays the run. Unchecking Playing pauses the walkthrough where it
is, and checking it again carries on. Unchecking Walkthrough, or dragging the position slider,
hands the run to you. The Learning window stays open the whole time; a step that names an agent
picks which of its charts it shows.

The play head keeps world time the way the One World demos do: libcvc's world clock, advanced by
each frame's wall-clock time. A slow frame's time is made up on the next frame, so the run stays
in step with the wall clock; a stall of more than a quarter of a second (a hidden tab) is skipped.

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
  (the other in range, the safety layer acting, slower than 0.05 m/s), or for 10 s by that average
  over each 1 s (two robots jittering face to face), the two tell each other their goals and the
  avoider gives way. It drives along the lanes, never past the cleaner, to the nearest node clear
  of the cleaner's route, and waits there until the cleaner is out of range or 4 s have passed.
  With no such node (deeper in an aisle than the cleaner's goal), or once it has not reached its
  node in 20 s, the cleaner gives way instead, clear of the avoider's route, and keeps on to its
  node even when it loses sight of the avoider. That time counts as idle.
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
  believes wet to the cleaner. A robot with nothing left that it knows of patrols: it drives to
  the block visited longest ago, until all four of the block's cells are swept again (by either
  robot, as far as it knows). That time counts as idle.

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

Every arm ran on 10 paired seeds (81000–81009), 60 episodes in all, on the code of
[the topology ladder's results](coph-ladder/README.md) (2026-12-18). A seed gives every arm the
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
| `off` | 10/10 | 150.3 ± 15.1 | 150.3 ± 15.1 | 126.8 ± 19.8 | 36.5 ± 9.6 | 41.6 ± 9.8 | 79% ± 12 | 0.56 ± 0.04 | 0.0 ± 0.0 | 0.4 ± 1.0 | 0 ± 0 | 0 ± 0 |
| `coverage` | 10/10 | 113.8 ± 22.2 | 89.9 ± 5.9 | 107.6 ± 25.4 | 28.7 ± 11.6 | 33.6 ± 11.5 | 25% ± 12 | 0.81 ± 0.07 | 28.6 ± 21.8 | 28.4 ± 24.6 | 55 ± 11 | 0 ± 0 |
| `coverage_field` | 10/10 | 117.9 ± 25.8 | 101.3 ± 7.2 | 98.7 ± 32.4 | 17.2 ± 10.5 | 28.2 ± 11.5 | 29% ± 13 | 0.79 ± 0.07 | 20.5 ± 24.6 | 21.6 ± 27.1 | 57 ± 12 | 3922 ± 843 |
| `vtask_off` | 10/10 | 152.2 ± 20.9 | 152.2 ± 20.9 | 119.7 ± 23.2 | 32.5 ± 8.5 | 44.4 ± 17.3 | 75% ± 9 | 0.57 ± 0.03 | 0.3 ± 0.6 | 4.1 ± 9.3 | 0 ± 0 | 0 ± 0 |
| `vtask_coverage` | 10/10 | 116.7 ± 14.7 | 102.0 ± 6.9 | 111.9 ± 18.0 | 34.1 ± 8.0 | 38.4 ± 8.3 | 28% ± 10 | 0.79 ± 0.06 | 12.7 ± 15.6 | 26.2 ± 14.0 | 54 ± 7 | 0 ± 0 |
| `vtask_coverage_field` | 10/10 | 106.9 ± 8.4 | 103.2 ± 9.6 | 91.8 ± 12.3 | 14.0 ± 5.4 | 30.7 ± 8.8 | 25% ± 7 | 0.81 ± 0.05 | 0.9 ± 2.0 | 8.1 ± 8.2 | 50 ± 4 | 3639 ± 401 |

| difference, same seed | task (s) | covered (s) | last spill cleaned (s) | spill known after (s) | spill cleaned after (s) | overlap | efficiency | idle, cleaner (s) | idle, avoider (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coverage` − `off` | -36.5 ± 25.8 | -60.4 ± 16.8 | -19.2 ± 30.7 | -7.8 ± 13.2 | -8.1 ± 13.4 | -54% ± 18 | +0.25 ± 0.09 | +28.6 ± 21.8 | +27.9 ± 24.9 |
| `coverage_field` − `coverage` | +4.1 ± 20.5 | +11.4 ± 6.1 | -9.0 ± 27.0 | -11.5 ± 11.8 | -5.3 ± 11.2 | +4% ± 8 | -0.02 ± 0.05 | -8.1 ± 18.2 | -6.8 ± 24.0 |
| `coverage_field` − `off` | -32.4 ± 30.1 | -49.0 ± 18.0 | -28.1 ± 34.0 | -19.3 ± 14.7 | -13.4 ± 14.7 | -50% ± 17 | +0.22 ± 0.08 | +20.5 ± 24.6 | +21.1 ± 27.2 |
| `vtask_coverage` − `vtask_off` | -35.5 ± 30.0 | -50.1 ± 23.7 | -7.7 ± 36.6 | +1.6 ± 8.9 | -6.0 ± 20.4 | -47% ± 15 | +0.21 ± 0.08 | +12.4 ± 15.8 | +22.0 ± 19.7 |
| `vtask_coverage_field` − `vtask_coverage` | -9.8 ± 19.0 | +1.1 ± 6.3 | -20.1 ± 19.1 | -20.1 ± 7.8 | -7.7 ± 6.3 | -3% ± 14 | +0.02 ± 0.09 | -11.8 ± 16.2 | -18.0 ± 14.7 |
| `vtask_coverage_field` − `vtask_off` | -45.3 ± 24.1 | -49.0 ± 23.7 | -27.9 ± 29.0 | -18.6 ± 6.3 | -13.7 ± 19.6 | -50% ± 11 | +0.23 ± 0.05 | +0.6 ± 2.1 | +4.0 ± 13.9 |
| `vtask_off` − `off` | +1.9 ± 21.5 | +1.9 ± 21.5 | -7.1 ± 27.7 | -3.9 ± 11.7 | +2.8 ± 21.5 | -4% ± 15 | +0.01 ± 0.05 | +0.3 ± 0.6 | +3.7 ± 9.5 |
| `vtask_coverage` − `coverage` | +2.9 ± 26.6 | +12.1 ± 11.4 | +4.3 ± 32.8 | +5.4 ± 12.9 | +4.8 ± 13.4 | +3% ± 16 | -0.02 ± 0.10 | -16.0 ± 26.9 | -2.2 ± 32.2 |
| `vtask_coverage_field` − `coverage_field` | -11.0 ± 27.4 | +1.9 ± 14.9 | -6.8 ± 29.9 | -3.3 ± 12.6 | +2.4 ± 12.3 | -4% ± 15 | +0.02 ± 0.09 | -19.7 ± 25.1 | -13.4 ± 26.9 |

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
| `off` | 0/10 | 0.91 ± 0.11 | 0.72 | 10.0 ± 9.3 | 0.1 ± 0.2 |
| `coverage` | 0/10 | 1.29 ± 0.40 | 0.79 | 3.0 ± 3.0 | 0.0 ± 0.0 |
| `coverage_field` | 0/10 | 1.00 ± 0.17 | 0.77 | 5.4 ± 4.1 | 0.1 ± 0.2 |
| `vtask_off` | 0/10 | 0.95 ± 0.14 | 0.73 | 15.4 ± 20.8 | 0.4 ± 0.9 |
| `vtask_coverage` | 0/10 | 0.87 ± 0.06 | 0.75 | 11.0 ± 6.1 | 0.1 ± 0.2 |
| `vtask_coverage_field` | 0/10 | 1.04 ± 0.31 | 0.72 | 9.2 ± 8.3 | 0.1 ± 0.2 |

What it shows:
- **Every episode did the task, and the robots never touched.** All 60 finished within 300 s,
  with no wall hit and no contact. The robots' centres came no closer than 0.72 m (they touch under
  0.6 m), and the avoider gave way in 5 of the 60 episodes. Every step's energy residual is below
  1e-15. The avoider spent no time on wet floor in four arms, and 0.5–4.3 s in four episodes of
  the two V_task arms that share coverage: it senses a spill from 1.25 m away and routes round it,
  told or not.
- **Shared coverage carries the gain** (above CoPH, `coverage` against `off`). The floor is
  covered 60 ± 17 s sooner, overlap falls from 79 % to 25 %, and efficiency rises from 0.56 to
  0.81. The task takes 114 s against 150 s, 37 ± 26 s sooner. Each robot now covers about half
  the floor and then idles, about 28 s each, patrolling for spills. Spills are found no later:
  the cleaner learns of one 8 ± 13 s sooner, which 10 seeds do not resolve.
- **CoPH's spill field finds spills sooner, but no longer shortens the task** (`coverage_field`
  against `coverage`).
  - Above CoPH the cleaner learns of a spill 12 ± 12 s sooner (17 s after it appears instead of
    29), an interval that only just includes zero. In V_task it is 20 ± 8 s sooner (14 s against
    34), which 10 seeds resolve.
  - The task time is not: +4 ± 21 s above CoPH and −10 ± 19 s in V_task. Above CoPH the floor is
    covered 11 ± 6 s later, as the cleaner leaves its lane for spills sooner.
  - Coverage and the field together are still 32 ± 30 s sooner than with nothing shared above
    CoPH (118 s against 150 s), an interval that only just excludes zero, and 45 ± 24 s sooner in
    V_task (107 s against 152 s).
  - Two seeds are slow above CoPH. On 81001 a spill appeared in the corner block at (0, 5) soon
    after a robot had swept it, and was found 134 s after it appeared with coverage alone and
    135 s with the field: the task took 184 and 206 s. On 81004, with the field, the third spill
    was found 108 s after it appeared, and the task took 156 s.
- **In V_task, the same pattern.** With nothing shared, the step-by-step descent takes as long as
  the planner's lane runs (2 ± 22 s apart). With coverage shared it is 36 ± 30 s sooner, and
  with the field as well 45 ± 24 s sooner.
- **At equal sharing, the two approaches are not told apart by 10 seeds.** With coverage and the
  field, the task time differs by 11 ± 27 s, and the overlap is 25 % (V_task) against 29 % (above
  CoPH). The planner's claims did not cut overlap below what a shared map alone gives.
- **Avoiding each other.** With the other robot in range, the robots' safety layers changed their
  commands for 3–15 s an episode on average (both robots together). One `vtask_off` episode
  (81005) spent 95 s at it and gave way 4 times; it took 225 s. The closest approach in an arm
  averaged 0.87–1.29 m.
- **Bytes.** The coverage messages come to 50–57 kB an episode for both robots. CoPH's field
  packets come to 3.6–3.9 MB, some 70 times more. No byte budget was set; see
  [Byte budgets](#byte-budgets) for what one costs.
- **The gate rejects here.** The validation gate rejected 44–91 updates an arm (1–4 %), where
  demo 2a's episodes kept every update. A spill that appears raises the held-out field loss.
- **What changed since the 2026-12-09 run.** These runs are on the code of
  [the topology ladder's results](coph-ladder/README.md): the router's fallback and rejoin, the
  step guard's braking path, giving way along the lanes and the spill-sensing fixes. Paired with
  that run on the same seed:
  - `off` takes 13 ± 11 s longer. As on
    [the ladder's open floor](coph-ladder/README.md#what-it-shows), with no messages the avoider
    keeps the nodes of a spill the cleaner has cleaned wet, and leaves that floor to the cleaner.
  - `coverage` is 14 ± 20 s sooner, most of it on two seeds (81000 and 81004, 72 and 55 s
    sooner), where the cleaner now finds the third spill 93 and 67 s sooner. `coverage_field` is
    6 ± 10 s slower; on 81004 its third spill is found 40 s later.
  - The V_task arms are within 5 s on average.
  - So the field's earlier gain over coverage alone above CoPH (−16 ± 19 s, never resolved) is
    gone: shared coverage now finds those spills without it.
- **What counts as a patrol visit matters.** A patrol goal used to count as reached 0.3 m from its
  node. A robot that came in at an angle then turned back with a far cell unswept, so the block
  stayed the oldest and the robot came back to it. In the 2026-12-09 run under that rule, it
  happened at 61 of the 99 patrol goals reached. Requiring the block to be swept again changed 15
  of the 40 episodes that share coverage, and none of those with nothing shared, where no robot
  patrols.

Ten paired seeds is five times the reference's crossing protocol (2 seeds). It resolves the main
effects:
- shared coverage on time to cover, overlap and task time;
- the field on spill detection in V_task (above CoPH only just not);
- coverage and the field together against communication off: in V_task clearly, above CoPH only
  just.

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
  what the other last said it swept. Unbudgeted a robot hears one at least every 0.96 s, so in the
  main runs no claim lapses.

The budgets are 1 MB, 240 kB (the staggered demo's default), 60 kB and 15 kB a robot. With the field
a robot sends 1.4–3.5 MB unbudgeted, so every budget binds. Coverage alone sends 21–45 kB a robot,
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
| `coverage` | none | 10/10 | 114 ± 22 |  | -36 ± 26 | 90 ± 6 | 29 ± 12 | 27.4 ± 5.3 | - | - | - |
| `coverage` | 15 kB | 10/10 | 123 ± 41 | +9 ± 24 | -27 ± 43 | 97 ± 12 | 32 ± 15 | 14.9 | - | 60–63 (20) | 63–65 (20) |
| `coverage_field` | none | 10/10 | 118 ± 26 |  | -32 ± 30 | 101 ± 7 | 17 ± 10 | 1989 ± 428 | - | - | - |
| `coverage_field` | 1 MB | 10/10 | 127 ± 44 | +9 ± 23 | -23 ± 47 | 100 ± 8 | 23 ± 17 | 995 ± 8 | 52–66 (20) | 60–100 (15) | 62–95 (13) |
| `coverage_field` | 240 kB | 10/10 | 129 ± 15 | +12 ± 29 | -21 ± 20 | 124 ± 12 | 28 ± 10 | 240 | 16 (20) | 20–62 (20) | 22–65 (20) |
| `coverage_field` | 60 kB | 10/10 | 127 ± 16 | +9 ± 30 | -23 ± 20 | 124 ± 18 | 28 ± 8 | 59.9 | 5 (20) | 15–23 (20) | 18–25 (20) |
| `coverage_field` | 15 kB | 10/10 | 133 ± 14 | +15 ± 27 | -18 ± 20 | 124 ± 14 | 30 ± 12 | 14.9 | 2 (20) | 9–14 (20) | 11–16 (20) |
| `vtask_coverage` | none | 10/10 | 117 ± 15 |  | -36 ± 30 | 102 ± 7 | 34 ± 8 | 27.1 ± 3.5 | - | - | - |
| `vtask_coverage` | 15 kB | 10/10 | 122 ± 16 | +5 ± 9 | -30 ± 30 | 109 ± 7 | 35 ± 9 | 14.9 | - | 64–66 (20) | - |
| `vtask_coverage_field` | none | 10/10 | 107 ± 8 |  | -45 ± 24 | 103 ± 10 | 14 ± 5 | 1844 ± 202 | - | - | - |
| `vtask_coverage_field` | 1 MB | 10/10 | 107 ± 9 | +0 ± 3 | -45 ± 25 | 103 ± 9 | 17 ± 7 | 994 ± 9 | 49–65 (20) | 56–106 (15) | - |
| `vtask_coverage_field` | 240 kB | 10/10 | 123 ± 10 | +16 ± 12 | -29 ± 24 | 122 ± 10 | 33 ± 10 | 240 | 16 (20) | 27–50 (20) | - |
| `vtask_coverage_field` | 60 kB | 10/10 | 129 ± 13 | +22 ± 12 | -24 ± 26 | 126 ± 12 | 29 ± 12 | 59.9 | 5 (20) | 16–25 (20) | - |
| `vtask_coverage_field` | 15 kB | 10/10 | 125 ± 11 | +18 ± 11 | -27 ± 22 | 124 ± 12 | 28 ± 6 | 14.9 | 2 (20) | 9–15 (20) | - |

The field's gain over shared coverage alone, task time on the same seed (at 1 MB to 60 kB the
coverage arm is unbudgeted, since it never reaches those budgets):

| budget | `coverage_field` − `coverage` (s) | `vtask_coverage_field` − `vtask_coverage` (s) |
|---|---:|---:|
| none | +4 ± 21 | -10 ± 19 |
| 1 MB | +13 ± 32 | -9 ± 20 |
| 240 kB | +16 ± 26 | +6 ± 19 |
| 60 kB | +13 ± 31 | +12 ± 21 |
| 15 kB | +10 ± 38 | +3 ± 25 |

What it shows:
- **Every episode finished, no robot went over its budget, and the robots never touched.** All 100
  episodes did the task within 300 s, with no contact and no wall hit. The robots' centres came no
  closer than 0.72 m, and every step's energy residual is below 1e-15.
- **The field spends the budget in seconds, and shared coverage stops with it.** A robot's field
  exchanges stop at 2 s (15 kB), 5 s (60 kB), 16 s (240 kB) and 49–66 s (1 MB). Its coverage
  messages stop soon after, at 9–15, 15–25, 20–62 and 56–106 s (at 1 MB, 15 of the 20 robots
  reach it). With coverage alone, 15 kB lasts until 60–66 s. At 240 kB and below the floor is then
  covered at 122–126 s, about 20 s later than unbudgeted, in both approaches. At 1 MB it is not.
- **Below 1 MB the field finds spills no sooner than coverage alone.** The spills appear between
  8.5 and 59 s.
  - At 1 MB the field lasts through nearly all of them. In V_task the cleaner learns of a spill
    17 s after it appears, against 14 s unbudgeted. Above CoPH the mean is 23 s, because one spill,
    81001's corner spill, is found only 248 s after it appears.
  - At 240 kB and below it learns of one after 28–33 s, about as late as with shared coverage
    alone (29 s above CoPH and 34 s in V_task, unbudgeted).
  - The field's gain over coverage alone on the task time is not resolved at any budget, nor
    unbudgeted: from −10 to +16 s.
- **What a budget costs.** In V_task, with coverage and the field, 240 kB and below costs 16–22 s
  against the unbudgeted run, resolved at each of the three; 1 MB costs nothing (0 ± 3 s). The arm
  is still 24–29 s sooner than with nothing shared, resolved at 240 kB and 15 kB, not at 60 kB.
  Above CoPH the cost is 9–15 s, not resolved at any budget, and only at 240 kB and 60 kB is the
  arm told apart from nothing shared (21 ± 20 and 23 ± 20 s sooner). Coverage alone at 15 kB costs
  9 ± 24 s above CoPH and 5 ± 9 s in V_task, neither resolved.
- **A silent robot's claim lapses.** Once a robot's coverage messages stop, the other drops its
  claim 3 s later (**claim lapsed** above). Kept for good, a claim's blocks were never covered or
  patrolled by the other robot; before the lapse was added, 4 of these 100 episodes ran out of time
  with a spill left there. The lapse has a cost when shared coverage stops early: each robot then
  also covers blocks the other swept after its last message, which it never heard of. When the
  lapse was added (with the field at 15 kB), overlap rose from 0.51 to 0.61, and the task took
  8 ± 8 s longer.
- **The slowest episodes are both on 81001.** A spill appears in the corner block at (0, 5) soon
  after a robot swept it. Patrolling oldest block first, the robots come back to that block
  late. With the field at 1 MB above CoPH it is found 248 s after it appears and the task takes
  299 s, 1 s inside the horizon; with coverage alone at 15 kB, 280 s.
- **What changed since the 2026-12-09 run.** Paired with that run's episode on the same seed, arm
  and budget, one change is resolved: `vtask_coverage` at 15 kB is 24 ± 18 s sooner. Every other
  budgeted arm is within 11 s on average. All 100 episodes finished in both runs.

`grl-snam coph coverage --out DIR --byte-budget B --arms coverage_field,vtask_coverage_field`
reruns one budget.

### The topology ladder

Dr. Bajaj asked to see the team's strategies across environments of increasing complexity, with
failure modes, communication cost, and CoPH's learning against no learning. Yi Wang answered the
questions that raised: the complexity that matters is obstacles of different topology; "optimal"
could be a greedy approach or a travelling-salesman route; and the measures are time to full
coverage, or the share covered within a time limit. The ladder runs demo 2c on five floors
([`coverage_ladder.py`](../grl_snam/coph/coverage_ladder.py)).

**The floors** keep the 8 × 6 lattice and both starts ([`floor.py`](../grl_snam/coph/floor.py),
`FLOORS`):

| floor | what it adds | blocks | holes | doorways | dead ends |
|---|---|---|---|---|---|
| open | nothing: demo 2c's own floor | 48 | 0 | 0 | 0 |
| island | a 2 × 2 island in the middle, so a loop around it | 44 | 1 | 0 | 0 |
| islands | two 1 × 2 islands | 44 | 2 | 0 | 0 |
| rooms | three rooms joined by two 1 m doorways in a row, no loop | 48 | 0 | 2 | 0 |
| aisles | six aisles, 1 m wide and 6 m deep, off a 2 m hall | 48 | 0 | 0 | 6 |

- Walls are the world's own obstacles (slabs), as the crossing demo's doors are. Each robot senses a
  wall within its 1.25 m sensor range, and its safety layer keeps clear of it. Walls are drawn
  0.1 m thick. A robot's centre hits one 0.17 m from its line (the world's 0.12 m margin), and a
  hit ends the episode as a failure.
- No lane crosses a wall, so the router goes around. An island's blocks have no floor to cover.
- A lane runs 0.5 m from a wall, so a robot on its lane is 0.15 m clear of it, drawn body and all.
- **Why the walls have no body margin.** The vendored router keeps a robot's way on 0.17 m clear of
  every obstacle's surface, and a robot already closer than that has no way on: it brakes, for
  good. A pilot with walls grown by the drawn robot's radius left 0.1 m beside a lane. On the island
  a robot that cut a corner stopped beside it from 58 s. In the rooms the avoider gave way beside a
  doorway, stopped, and held the cleaner on the other side (seed 81000). So a drawn robot can
  overlap a drawn wall before it hits, and the report gives each floor's closest approach.

**The references** know the whole floor and drive its lanes at 0.3 m/s, the hazard demo's reference
speed ([`coverage_reference.py`](../grl_snam/coph/coverage_reference.py)). Demo 2c's robots cruise
at 0.31 m/s.
- **greedy**: whenever a robot has no target, it takes the nearest block that neither robot has
  covered or is heading for.
- **shortest**: two open routes from the starts that together visit every block, the longer as short
  as possible (a min-max two-route travelling-salesman problem). The routes come from a local search,
  and a lower bound shows how close they are: every block takes a lane, and a dead end k blocks deep
  costs 2k unless a route starts or ends in it. On the open, island, islands and rooms floors the
  routes meet the bound, so they are optimal. On the aisles they are 33 m against a bound of 32 m.
- The references only cover. They see no spills, clean nothing, turn on the spot and never meet, so
  their times are floors under the robots'.

**What each floor runs:** four arms on the same 10 seeds.
- `off`, `coverage` and `coverage_field`, as above.
- `coverage_frozen`: `coverage` with CoPH's learners frozen (the vendored `Learner`'s
  `mode="frozen"`): no field fit, no damping fit, no replay. The coverage layer, its messages and
  the safety layer are unchanged.

**The measures** are per episode.
- Time to full coverage, and the distance the longer robot had driven by then, each also divided by
  the shortest routes'.
- The share of the floor covered by 60 s and by 120 s.
- The task time: coverage, plus every spill cleaned.
- The outcome, one of four:
  - done;
  - the robots touched;
  - a wall hit;
  - the 300 s horizon with work left. The failure table says whether that was floor, a spill, or
    both.
- Stalls: a robot stuck for 10 s or more, under 0.05 m/s with work to do.
- Spills the cleaner never knew of.
- Updates CoPH's validation gate rejected.

`python -m grl_snam.coph.coverage_ladder --out DIR` runs it and writes `DIR/LADDER.md`; `--floors`,
`--arms` and `--seeds` narrow it. `grl-snam coph coverage --floor rooms` runs one floor alone.

**The results** are in [`coph-ladder/`](coph-ladder/README.md), with the tables, the data and a
drawing of each floor: 200 episodes in one run (2026-12-18), after demo 2c's give-way, avoidance and
spill-sensing fixes.
- In 200 episodes the robots never touched and never hit a wall.
- 199 finished: every block covered and every spill cleaned within 300 s. The one timeout was on the
  aisles without coverage messages, with 2 blocks left and no stall. With coverage messages every
  floor finished 10 of 10.
- Coverage messages cut the time to full coverage by 51-73 s on every floor. With them, the robots
  took 1.17-1.50 times as long as the shortest routes.
- Freezing CoPH's learners left coverage unchanged within an episode. It did put the avoider on wet
  floor: on the open floor and the island, no avoider with a learner ever stood on it, and with the
  learners frozen it did for about 3 s an episode.
- Field packets cost 63-73 times the bytes of coverage messages, and measurably sped coverage on
  no floor.
- **Earlier runs.** In the first run ([`coph-ladder/first-run/`](coph-ladder/first-run/README.md)),
  48 of the 63 timeouts on the walled floors came from one step of the vendored router.
  - It snaps its waypoint to a 0.1 m grid. Beside a wall's end, the line to the snapped waypoint
    can pass inside the router's 0.17 m clearance when the waypoint itself was clear.
  - The router then reports no way on, and a robot that has stopped gets that answer for good.
  - With the fix (VENDORED.md's local change 11, turned on only by demo 2c), the router takes a
    clear corner of the waypoint's grid cell, or the waypoint itself, instead. In the re-run
    ([`coph-ladder/router-fix/`](coph-ladder/router-fix/README.md)) the walled floors' timeouts
    fell from 63 to 29, and the router never found no way on.
  - That run's commonest failure was the robots holding each other up. Demo 2c's give-way and
    avoidance, the step guard at a wall (local change 12), the router off the corridor's edge
    (local change 13) and the robots' reading of a spill's edge were then fixed, which brought the
    walled floors' timeouts from 29 to 1.

### Learning across episodes

Every ladder episode starts fresh. A series runs episodes one after another, each starting from
what the one before it ended with, to see whether a team that carries something forward gets better
from episode to episode ([`coverage_series.py`](../grl_snam/coph/coverage_series.py)). Each kind of
state is its own arm, measured against `fresh` on the same episodes:

| arm | carries | between floors |
|---|---|---|
| `fresh` | nothing | - |
| `controller` | each robot's CoPH policy (its risk and barrier weights) and plant damping, as the episode before left them | yes |
| `field` | each robot's CoPH route field: up to 256 cells of learned risk, 0.2 m apart, that its router prices lanes by | no: its cells are places on one floor |
| `prior` | the coverage layer's division of labour: which robot covered each block first | yes, less the blocks a floor does not have |

- **Why these three.** CoPH carries nothing across episodes itself. Its exports come only from
  local measurements and expire after 300 s, and its field is a window of stages about the robot.
  - The policy and damping are the only learned parameters not tied to a place. They are the
    robot's own, learned from its own transitions.
  - The field is carried with its cells' ages, so the robot's own new evidence displaces carried
    cells first, and they never outrank a measurement.
  - The division of labour is GRL-SNAM's, not CoPH's. With it, each robot leaves the other's share
    alone, as it leaves a claim, until its own share has nothing left for it.
- **What does not carry.** Spills are drawn afresh each episode, so a carried field holds the last
  episode's hazards. Walls are not carried: the lattice already has them.
- **Pairing.** A series' first episode carries nothing, so the arms share it. Every arm then sees
  the same floors and spills in the same order. Each later episode starts from its own arm's episode
  before. Without a carry, an episode is exactly a ladder episode.

`grl-snam coph series --out DIR --floors rooms --episodes 6` runs 8 series on one floor and writes
`DIR/SERIES.md`, `DIR/series.json` and learning curves (`DIR/curves/*.svg`). `--floors open island
islands rooms aisles` walks the ladder, one episode per floor. A run that stops part way resumes.

**The results** are in [`coph-series/`](coph-series/README.md): 8 series of 6 episodes on the rooms
floor with all four arms, and 8 walks up the ladder with `fresh`, `controller` and `prior`, 272
episodes in all.
- Nothing carried makes the team better from episode to episode. No arm's curve falls below
  `fresh`'s.
- `controller` changes nothing: in 72 paired episodes it matched `fresh` to 0.12 s. Damping refits
  to the plant's within two updates of any episode, and the policy hardly moves.
- `field` makes no measurable difference (0.5 ± 3.4 s on the rooms floor). A robot's own evidence
  replaces its 256 cells in about 20 s.
- `prior` costs time: 6.4 ± 10.7 s on the rooms floor, 13.3 ± 13.4 s on the walk and 44 s on the
  aisles. It also costs episodes: 7 timeouts against 2 for `fresh`. A share fixed from a past
  episode overrides the split the coverage layer already makes as it goes, and takes robots past
  each other.

### The hazard demo across episodes

Demo 2c's spills are drawn afresh each episode, so a carried field holds hazards that are gone. The
hazard demo's hazard stays put. [`hazard_series.py`](../grl_snam/coph/hazard_series.py) runs its
scenes one episode after another, with nothing shared between the robots. Each robot's learner
starts from the route-field cells it ended the episode before with.
- **What is carried.** `fresh` carries nothing. `recent` carries CoPH's own route memory as the
  episode ended: the 256 newest cells, which the next episode's evidence evicts first. `episode`
  carries every cell the learner fitted in the episode, and keeps carried cells out of the eviction
  (new evidence at a cell still replaces it).
- **The controls.** Each memory runs with the learners on. `episode` also runs with them frozen. A
  frozen learner never fits its field, so every cell it carries reads about 0.155, above the 0.02 it
  assumes for unseen floor: carried forward, it steers off every route it drove, hazard or not. The
  `clear` scene, the same crossing with no hazard, and mild, which is cheaper to cross than to go
  round, tell that apart from learning the hazard.
- **The chains.** Each scene runs three times. `ladder` runs mild, moderate, then severe. The
  reference is one episode per scene with the scout's field shared.

`grl-snam coph hazard-series --out DIR` runs it all (77 episodes, about 25 minutes on 8 workers),
resumes a run that stopped, and writes `DIR/REPORT.md`, `DIR/results.json` and `DIR/curves/*.svg`.

**The results** are in [`coph-hazard-series/`](coph-hazard-series/README.md). The demo is
deterministic, so each number is one episode. The carrier's cost (time + 4 × 6 × exposure):

| scene | fresh | carrying every cell, learners on | frozen | shared, one episode |
|---|---|---|---|---|
| clear | 54.0 | 54.0, 54.0, 54.0 | 52.4, 79.4, 83.1 | 54.0 |
| mild | 70.4 | 70.4, 70.4, 70.4 | 68.3, 79.5, 83.1 | 70.4 |
| moderate | 108.3 | 108.3, 81.9, 81.9 | 105.4, 79.7, 83.2 | 83.0 |
| severe | 151.9 | 151.9, 82.8, 82.8 | 211.3, 80.3, 83.3 | 83.8 |
| ladder | 70.4, 108.3, 151.9 | 70.4, 108.3, 82.8 | 68.3, 79.7, 83.3 | 70.4, 83.0, 83.8 |

- A carrier alone learns the hazard from its own past episode. From its second episode it does as
  well as one episode with the scout's field shared, and keeps the direct route where there is
  nothing worth avoiding.
- What it learned on moderate sends it round severe at the first meeting (82.8, against 151.9).
- CoPH's own 256-cell memory forgets: a detour's cells evict the hazard's, so moderate goes 108.3,
  81.9, 108.3, and severe stays at 151.9.
- The cost falls in one episode and then stays. That is the route field remembering where the
  hazard is, not a skill improving with practice.

**Watch it** in the playback page:
<https://transfix.github.io/grl-snam-demos/coph/live/?demo=episodes>, or
`python -m grl_snam.ariadne coph episodes --from DIR` on a series' `--out` directory (it computes
the severe chain's first two episodes there when they are missing). The left floor is episode 1 of
the `severe` chain, with every cell carried and the learners on; the right floor is episode 2. The
walkthrough starts on the heat map "Agent 1's carried field", the cells the carrier carried into
each episode: none on the left, and on the right the hazard where it met it. In episode 2 the
carrier takes the north corridor from the start (82.8). In episode 1 it drives into the hazard,
turns back at 43.5 s and goes round (151.9). The robots share nothing in either. The site bakes
the page's run file (`--bake`) on every build, computing the two episodes when its cache has none.

### Demo 2c with spills that recur

The hazard demo's hazard stays put but nothing in it needs covering. Here demo 2c's spills come back:
each series has 4 leak sites, and each episode's 3 spills come at 3 of them, at new times.
[`spill_sites.py`](../grl_snam/coph/spill_sites.py) runs 5-episode series, on one floor or up a
floor ladder (one episode on each of open, island, islands, rooms and aisles; the leak sites are at
places every floor has).
- **What a robot remembers.** After each learner update, the cells of its CoPH route field that
  read wet, one place per spill, with how many spills it found and when. CoPH itself starts fresh
  each episode.
- **What it does with them** (the coverage layer, `Planner.set_sites`, rule `pull`). Until it has
  found as many spills as last time, the cleaner starts each coverage run toward the remembered
  site most overdue a look, so it covers floor near the sites while spills come, and once its own
  floor is covered it looks at due sites instead of patrolling. The avoider covers as it would.
  Driving out to look while there was still floor to cover cost more coverage time than it saved.
- **The arms.** `fresh` (nothing remembered), `sites`, `frozen` (CoPH's learners frozen, so its
  field never reads wet) and `oracle` (told the true sites). `decoy`, run only when asked for, starts
  from the sites another series' cleaner remembered. A control scene with demo 2c's own spills,
  anywhere, runs `fresh` and `sites`.

`grl-snam coph spill-sites --out DIR` runs it (`--series`, `--arms`, `--floors` for the ladder),
resumes a run that stopped, and writes `DIR/SITES.md`, `DIR/sites.json` and `DIR/curves/*.svg`.

**In the page** (`?demo=sites`, or `grl-snam ariadne coph sites`): series 23's episode 5 twice,
on the same spills. On the left the team remembers nothing. On the right the cleaner starts from
the four sites its route field read wet in episodes 1–4, ringed in magenta.
- Both cleaners drive the same route and cover the floor at 79.4 s, with the second spill still
  out. Then the right one looks at the sites and cleans it at 102.0 s; the left one patrols and
  cleans it at 148.1 s.
- This is one of the clearest series: 46.1 s sooner, the second most of the 24. In episode 5, 12
  series finished sooner with the sites, 9 within 0.5 s and 3 slower.
- The run file starts the right arm from what the published run carried into that episode
  (`SITES_CARRY` in [`coph.py`](../grl_snam/ariadne/coph.py)), so the site build computes two
  episodes, not five.

**The results** are in [`coph-spill-sites/`](coph-spill-sites/README.md): two runs of 24 series,
`fresh`, `sites` and `oracle`, 336 episodes each, and the open floor's `frozen` and `decoy` arms and
control scene, 432 more.
- **On the open floor, what the cleaner learned makes the team faster.** From episode 2 on, `sites`
  finishes 7.7 ± 5.3 s sooner than `fresh`, finds and cleans each spill 3.7 ± 1.9 s sooner and
  drives 4.5 ± 2.9 m less; coverage takes as long. Its task time falls from 112.3 s in episode 1 to
  99.9 s in episode 5, level with `oracle` (9.9 ± 5.7 s faster than `fresh`) by episodes 4 and 5.
- **It takes CoPH's learning, and the right places.** With CoPH's learners frozen the cleaner
  remembers no site, and no gain shows (−0.5 ± 7.9 s against `fresh`). With another series' sites
  there is none either (0.0 ± 4.3 s), and `sites` finishes 7.6 ± 6.5 s sooner than that. With spills
  anywhere, remembering costs nothing measurable (3.8 ± 5.4 s sooner).
- **Up the floor ladder, the sites carry and still help.** The sites learned on one floor carry to
  the next, and `sites` finishes 7.5 ± 5.9 s sooner than `fresh` on floors 2–5, about two thirds of
  `oracle`'s 11.4 ± 5.9 s. The gain is uneven: 16 of 24 series are faster, and no single floor's
  difference is resolved on its own.
- **Failure modes.** A stand-off beside a doorway on the rooms floor ran one ladder episode out of
  time in `sites` and `oracle`; demo 2c's give-way now has a backstop for it (`STANDOFF`), and that
  episode, re-run, finishes 20 s before `fresh`'s. A give-way loop in an aisle timed out 2 of 24
  aisles episodes in every arm, `fresh` included; a cleaner giving way after the avoider gave up
  now backs all the way out, and one of the two, re-run, finishes. The other still times out (97 %
  covered): the cleaner checks nodes it read wet across the aisle's wall before it goes round to
  the spill.
- The first run (8 series, an older rule that looked at the sites only after the floor was covered)
  found the sites learned but no measurable gain; it is kept in `coph-spill-sites/first/`.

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

![Walkthrough step 4, seed 81000, at 55.5 s: on the coverage + field floor the cleaner (orange) and the avoider (blue) meet mid-floor, and the green arcs are CoPH's field packets between them; in this run every arm's cleaner found the first spill by sensing it, at 54 s with communication off and 42 s in both shared arms](img/coph/walkthrough-coverage.jpg)

1. the setup;
2. the robots splitting the floor, or not;
3. the first spill appearing;
4. when each arm's cleaner learns of it, and how (sensed, or told by a field packet);
5. when each arm cleans it;
6. the avoider keeping off wet floor;
7. each arm's time to cover and its overlap;
8. this run's numbers, with the cleaner's held-out field loss in the Learning window.

### What it does not show

- **It is a mechanism demo.** It has five floor layouts (one in the main runs, all five in the
  ladder), three spills per seed and the 10 seeds above. It is not a held-out evaluation.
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
cvcpkg install grl-snam-cp312 --prefix ./env && . ./env/bin/activate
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
| Demo 2c's topology ladder: the floors, the references, the runs and the report | [`floor.py`](../grl_snam/coph/floor.py) (`FLOORS`), [`coverage_reference.py`](../grl_snam/coph/coverage_reference.py), [`coverage_ladder.py`](../grl_snam/coph/coverage_ladder.py); tests in [`tests/test_coph_coverage_ladder.py`](../tests/test_coph_coverage_ladder.py) |
| Demo 2c's episode series: what carries, the runner and the report | [`coverage_series.py`](../grl_snam/coph/coverage_series.py), `carry_in`/`carry_out` and `Planner.set_prior` in [`coverage_demo.py`](../grl_snam/coph/coverage_demo.py); tests in [`tests/test_coph_coverage_series.py`](../tests/test_coph_coverage_series.py) |
| The pages and the poster | [`pages/assemble.py`](../pages/assemble.py) (`--coph`, `--coph-native`), [`pages/site/coph/`](../pages/site/coph/), [`pages/coph_native_link.html`](../pages/coph_native_link.html) |
