# CoPH-Stagewise in 3-D: a guide to the demo

GRL-SNAM carries CoPH-Sense's CoPH-Stagewise as `grl_snam.coph` (vendored at upstream `c1f1ff3`)
and shows its two demos, crossing and hazard, in a 3-D viewer, `grl-snam ariadne coph`. Two
pages run in your browser, with nothing to install:

- **The playback page**: the 3-D viewer, both arms side by side, playing the reference's own
  episodes with a guided walkthrough.
  - crossing: <https://transfix.github.io/grl-snam-demos/coph/live/?demo=crossing>
  - hazard: <https://transfix.github.io/grl-snam-demos/coph/live/?demo=hazard>
- **The computing page**: libcvc's C++ port of the learner and fleet computes the crossing as you
  watch, and you can switch the packets off and on:
  <https://transfix.github.io/grl-snam-demos/coph/native/>
- **The poster** links both pages. It has the walkthrough video (2:36), and it says what the
  reference does and does not establish: <https://transfix.github.io/grl-snam-demos/coph/>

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
   - **grey:** the run's state (finished or running, goals, collisions, where the run came from).
     Whenever two driving agents overlap it adds that they pass through each other: CoPH-Stagewise
     models no contact between agents.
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
   - *status*: waiting (not yet started), driving, arrived, collided or timed out;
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
| The episode as messages, and what the viewer draws from them | [`grl_snam/coph/feed.py`](../grl_snam/coph/feed.py), [`timeline.py`](../grl_snam/coph/timeline.py) |
| Run files | [`grl_snam/coph/runfile.py`](../grl_snam/coph/runfile.py) |
| The viewer, its walkthrough and the page's behaviour | [`grl_snam/ariadne/coph.py`](../grl_snam/ariadne/coph.py), [`docs/coph.ari`](../grl_snam/ariadne/docs/coph.ari) |
| The computing page | [`pages/coph_native.py`](../pages/coph_native.py), which runs libcvc's `examples/ariadne/python/coph.py` and `coph.ari`; libcvc's C++ CoPH is `inc/cvc/nav/coph_*.h` |
| The live parity test, torch against libcvc | [`tests/coph/test_native_parity.py`](../tests/coph/test_native_parity.py) |
| The pages and the poster | [`pages/assemble.py`](../pages/assemble.py) (`--coph`, `--coph-native`), [`pages/site/coph/`](../pages/site/coph/), [`pages/coph_native_link.html`](../pages/coph_native_link.html) |
