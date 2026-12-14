# GRL-SNAM on Ariadne

GRL-SNAM's demos as Python hosts of Ariadne (`.ari`) documents. The document (`docs/*.ari`) holds
the panels, the controls and the look: a pale sky, a low warm three-point sun with a cool fill,
and soft-edged shadows that follow the camera. The port (`grl_snam/ariadne/*.py`) runs the demo,
or replays its recording, draws it into the document's scene, and writes what the panels show.
Vehicles on Austin are Humvees at their real size (4.7 m; the `vehicle-humvee` package's model,
else a box that size).

```bash
grl-snam ariadne --list               # or: python -m grl_snam.ariadne --list
grl-snam ariadne <port> --help
```

Every port takes `--offscreen` (GL, no window), `--headless` (no GL: the readouts only),
`--frames N` (stop after N frames) and `--png PATH` (save the last frame).

**Testing a multi-car controller of your own?** Start from the `cars` template, libcvc's
`pycvc_gl.cars`: [Write your own multi-car controller](#write-your-own-multi-car-controller).

## Requirements

- pycvc_gl with its Python host, `pycvc_gl.ariadne` (libcvc 3.7.9+, transfix/libcvc#985). With an
  older pycvc_gl the ports refuse to start and say so; their tests skip.
- `live` and `fleet` also need libcvc's multi-car template's pieces, `pycvc_gl.cars` (pycvc-gl
  3.7.12+): its settings, worlds, panels and log ([Settings, worlds and plants on `live` and
  `fleet`](#settings-worlds-and-plants-on-live-and-fleet)). With an older pycvc_gl they say what
  to install.
- torch (every port but `live austin-planner` and `cars`).
- Austin, for `live`, `squad` and `fleet`:
  - `live`'s and `fleet`'s documents name their city themselves: the `scene-austin-south-small`
    package on cvcpkg.org, which the host downloads once (libcvc's Ariadne data,
    transfix/libcvc#998). `--uri` or `--bundle DIR` (or `GRL_SNAM_SCENE_BUNDLE`) points them at
    another package or a bundle on disk.
  - `squad` finds a bundle as `grl-snam demo` does: `GRL_SNAM_SCENE_BUNDLE`, else
    `<prefix>/share/cvc-scenes/austin_south` (`scene-austin-south`, or
    `scene-austin-south-small`).
  - The Humvee comes from the city's package when it carries one (the small one does), else
    `vehicle-humvee` (`share/cvc-scenes/shared/Humvee.glb`) or the bundle's own copy.
- The published policy (`grl-snam-weights`) for `live austin-freedrive` / `austin-learned`; `fleet`
  uses it when installed.
- `scrub` deploys on the document's world's vehicles, so it needs `pycvc_gl.cars`'
  `HostCars(scale=)` (libcvc after 4.0.17), and torch for `.pt` checkpoints. `scrub --view` needs neither. The learning check's checkpoints (every one its
  retrains saved) are the `grl-snam-learning-checkpoints` package.

```bash
cvcpkg install grl-snam-cp312 scene-austin-south vehicle-humvee grl-snam-weights --prefix <prefix>
```

## The ports

### `live`: the live Austin demos

```bash
python -m grl_snam.ariadne live austin-freedrive   # the learned SDF navigator, no route
python -m grl_snam.ariadne live austin-learned     # an A* spine + learned SDF control
python -m grl_snam.ariadne live austin-patrol      # a grounded A* patrol
python -m grl_snam.ariadne live austin-planner     # the surrogate planner (needs vtkmodules)
python -m grl_snam.ariadne live austin-freedrive --plant humvee      # on a Jolt Humvee
python -m grl_snam.ariadne live austin-freedrive --world generated   # in a generated world
python -m grl_snam.ariadne live austin-freedrive --headless --frames 900 --log run.npz
```

The demo modules in `grl_snam.demos` run unchanged: `setup()` builds the scene and `step(dt)`
drives it, through an Ariadne host instead of VolRover3 or a bare window. The document adds:
- the navigator's HUD as panels: its NavMetrics (at `hud.*`), clearance and speed plots,
  progress, and the policy's coefficients as plots;
- the pictures around the vehicle: the signed distance with its predicted path, and where the wall
  barrier reaches;
- pause, sim speed and camera controls, and libcvc's settings panel.

On Austin the box becomes a Humvee. The published policy's metric (scale 1/300) lets it reach
270 m/s on Austin; the Sim speed slider goes down to 0.1x, and `nav.vehicle.vmax` caps it.

`austin-freedrive` also runs:
- **in another world:** another city (`--uri`), libcvc's terrain generator (`--world generated`)
  or the flat square (`--world flat`). Its start and goal are picked far apart there.
- **on a plant:** `--plant kinematic`, `humvee`, `roboracer`, `dynamic:humvee`. libcvc's
  navigator (nav@1) then drives one of the document's own world's vehicles (`docs/live.ari`'s
  `world: vehicles:`, `pycvc_gl.cars.HostCars`) from the same start to the same goal, with the
  same policy (`grl-snam-weights`, exported to `.cvcnav`), planning in its trained frame
  (`HostCars(scale=)`, libcvc after 4.0.17: without it the port refuses the plant rather than
  drive the policy at the world's default scale). The world draws the vehicle and runs it on its
  clock; headless, a navigator tick a frame. Between plants the Plant combo switches live.
  At 1/300 the vehicle does not reach its goal yet: libcvc's drive takes a Humvee for stalled
  (its carrot's thresholds are in the navigator's units, 0.15 of them in 40 ticks, 45 m at 1/300)
  and circles the goal some 40 m out, where at libcvc's 0.05 it parks there.

- **with several policies side by side** (`--arms`, on a plant). This is the Laboratory's
  comparison view; see [Arms](#arms-policies-side-by-side) below.

The other demos stay on Austin and on their own stepping:
- `austin-learned`: its A* spine and corner goals are placed for Austin, and its corridor
  follower is its own Python on the torch rollout.
- `austin-patrol`: it plays back an A* loop with no navigator and no physics.
- `austin-planner`: it has an analytic world of its own.

Every demo but `austin-planner` runs `--headless` too (a lab that draws nothing).
`--log run.npz` writes what the `cars` template writes, one row a frame (on a plant, one a tick):
states, coefficients, the rasters every `--raster-every` frames with the predicted path, and
every setting in `meta`. The exit code is 0, 1 when the run failed, and 3 below `--min-arrivals`
(1 for reaching the goal).

The world is the document's ([The world: the document's](#the-world-the-documents)); on Austin,
its `data:` block's city:
- **Where it comes from:** the host downloads the package once, and later runs read the local
  cache. It unpacks the package into the state tree and decodes it.
- **What draws it:** the scene's `city` node draws the terrain, with the package's aerial image
  draped over it, and the buildings. The same node's bodies are in the scene's physics world.
- **What the demo reads:** the same objects, through `DemoHost.city`. Its terrain sampler,
  occupancy grids and SDF come from that one load, so no bundle file is read twice.
- **A local bundle instead:** `--bundle DIR` (or `GRL_SNAM_SCENE_BUNDLE`) loads a bundle on disk
  into the document's city, with nothing downloaded.
- **When the package cannot load** (offline, no cache), the port says why and stops.
- **`austin-planner`** drives a world of its own, so the city never loads for it.

#### Arms: policies side by side

```bash
python -m grl_snam.ariadne live austin-freedrive --plant kinematic --arms trained,untrained,constant
python -m grl_snam.ariadne live austin-freedrive --plant humvee --arms trained,step0=run/coef.step000000.cvcnav \
    --arm flat=const:hist=run/history.jsonl
python -m grl_snam.ariadne live austin-freedrive --plant kinematic --world flat --headless --frames 900 \
    --arms trained,untrained,constant --set arms.goal=-20,-5 --retarget-at 12 --log arms.npz
```

Each arm is a vehicle of the document's own world (`pycvc_gl.cars.HostCars`), with the same
start, goal and seed as the others, in a collision group of its own: the arms drive through one
another, and each has a navigator of its own. The world draws each in its arm's colour (its chart
colour: blue, orange, green, ...), with a tag above it, and steps them together a navigator tick at
a time (paused, one tick a frame at most).
- **An arm** is a bare name or what `grl-snam arms-eval --arm` takes, `NAME=PATH.cvcnav`,
  `NAME=PATH.pt` or `NAME=const:...` (`--arm` adds one more). The bare names are:
  - `trained`: the published policy, which `--plant` without `--arms` drives (needs
    `grl-snam-weights`);
  - `untrained`: a CoefMLP as `torch.manual_seed(--seed)` initializes it (`untrained=PATH` takes a
    run's step-0 checkpoint instead);
  - `constant`: `const:bias`, CoefMLP's output bias everywhere (alpha 1, beta 3, gamma 4).

  As in `arms-eval`, a constant arm takes its input layout from the first arm with a net. Each
  policy is exported to `.cvcnav` and is its vehicle's nav@1 policy. Every arm runs in the frame
  of the first `.pt` arm that records one, else the published policy's (1/300): the world's
  navigators plan at that nav scale (`WorldEntities.set_nav_scale`).
- **Retarget** (the Stats window's button, the Demo menu, or `--retarget-at S,...`) moves every
  arm's goal on the same tick. It goes to the Goal field's `x, y` (`arms.goal`) once that point
  is clear of buildings by the vehicle's half-width, read from the world's signed distance;
  otherwise it says why not. With the field empty, it goes to a free point far from every arm.
  Each Retarget starts a new leg: every arm's `nav_stats` collector restarts there.
- **Stats**: one row per arm for the current leg (Laboratory §6.5):
  - the minimum and mean clearance (m) and the ticks penetrating;
  - the path length (m) and the elapsed time (s, to the goal once there);
  - the wall time per tick (ms) and whether it reached the goal. One world ticks every arm's
    navigator together, so no arm has a wall time of its own: ms reads n/a.

  The rows come from libcvc's `nav_stats` (`WorldEntities.begin_nav_stats`, each arm's
  navigator's). The mean clearance is the drive telemetry's.
- **Ledger**, per arm:
  - the coefficients in force and the terms of U_nav, from the world's drive telemetry
    (`WorldEntities.drive_telemetry`, every field; `pycvc_gl.cars` keeps only the coefficients);
  - the books against U_nav, summed over the run and for this tick: `dU`, `drive`, `projection`
    (`projection_work`), `context` (`context_work`: a Retarget books here), `dKE` and the
    `residual`, with `dU = drive + projection + context + residual`. The residual is zero while
    nothing moves the agent between ticks (`docs/vehicle-ph-plant.tex`, "Context work and
    projection work");
  - the plant ledger (libcvc's `plant_ledger.h`) for the arm the Agent combo picks: energy, tilt,
    load transfer, commands and contacts as a physics plant measures them. An item shows as n/a
    where it does not apply, which on the kinematic plant is every item.
- **Charts** (pycvc_gl's `chart:`, libcvc 3.7.14): every arm's clearance, the picked arm's
  cumulative books, and one book (the Book combo) summed for every arm. A marker shows where each
  leg starts. On an older pycvc_gl the charts are hidden and the rows show the same numbers.
- **Follow** picks the arm that the camera, the Navigator window and the rasters follow.
- **`--log run.npz`** writes a run log (`grl_snam.run_log/v1`, `grl_snam.learning.runlog`), which
  [`replay`](#replay-a-recorded-run-played-back) plays back. Per tick and arm it holds:
  - the pose, in the `cars` template's log fields (each arm a car);
  - the wall time (NaN: see Stats) and the vehicle's size;
  - every drive telemetry field, the books, the Stats row and the plant ledger's items.

  It also keeps the legs. Its `meta` has:
  - each arm's spec, its `.cvcnav`'s sha256 and its policy key;
  - the seed, start, goal and frame;
  - the keys that rebuild the world, and the settings;
  - the provenance: the GRL-SNAM version and commit, libcvc's version, and each `--history
    H.jsonl` (the training histories the arms come from) with its sha256.

  The exit code counts each arm's arrival at each leg's goal against `--min-arrivals`.

The windows are `docs/stats_panels.ari`'s units, which `docs/live.ari` imports; without `--arms`
they stay hidden. The torch path (`--plant torch`, the default) refuses `--arms` and says why: its
demo's state is module-level (`grl_snam.demos._common._STANDALONE` holds the one demo a process
runs), so a second arm would drive the first one's demo.

On open ground the policies tell apart only near walls and near the goal. Elsewhere every arm
accelerates at the plant's limit straight at its goal. On the world's vehicles that is starker
than it was on a sim_world per arm: on the flat square, arms whose barrier weights are 2 or more
(`untrained`, `constant`, `const:1,6,2`, even `const:20,6,2`) drive alike tick for tick, and one
whose barrier weights are next to nothing (`const:1,0.01,0.01`) keeps nearer the walls. The
published policy sits close to CoefMLP's bias (`docs/learning-validation.md`), so on Austin the
rows part after tens of seconds: `--set view.speed=4` gets there in 300 frames.

#### Traces: a session recorded and replayed exactly

```bash
python -m grl_snam.ariadne live austin-freedrive --plant kinematic --arms trained,untrained,constant \
    --record-trace session.trace
python -m grl_snam.ariadne live austin-freedrive --replay-trace session.trace
python -m grl_snam.ariadne live austin-freedrive --replay-trace session.trace --arms trained=other.cvcnav,untrained,constant
```

This is the Laboratory's live/replay harness (R49). The arms are vehicles of the document's
world, so the trace is the world's: libcvc's world trace (OW7j), an input trace
(`cvc.input_trace/v1`, libcvc's `docs/INPUT_TRACE.md`) with the world's header and the world's own
verbs as events. Without world traces in the installed pycvc, the flags say so.
- **What is recorded:** the session's inputs, from the world's tick 0.
  - The header: the document and its sha256, the prefix and the world clock. The arms (each one's
    spec and its `.cvcnav`'s sha256), the start, the goal, the seed, the plant and the frame go in
    its `meta`.
  - The world's verbs, as its own events: each arm's spawn and first goal at the start tick, then
    each Retarget's goals (`entity.goal`, every arm's on one tick).
  - Every write to the `nav`, `nav_plant`, `nav_grid` and `world` keys and to
    `scene.world.source` (a slider, `--set`), stamped with the world clock's tick. On its first
    tick the world writes its navigators' keys under the port's prefix (`live.nav.*`), as they
    first read them: the trace keeps those too, and a replay's world writes the same.
  - The world's state hash (`AriApp.world_state_hash`: the physics and every entity's pose, goal,
    command and intent) after each tick.

  The world steps paused, a navigator tick (7 quanta of 1/120 s) a frame at most, so every input
  carries the tick that consumed it.
- **What it leaves out:** the nav scale the arms plan at. A world trace does not record
  `WorldEntities.set_nav_scale` yet, so the scale is in `meta`, and this port's replay sets it
  before the arms are spawned. libcvc's own replay of the trace (`pycvc.world_trace_replay`,
  `cvc trace verify`) plans at the world's default scale, so it departs from the recording.
- **What a replay does:** it starts the world at tick 0, puts the app's clock in replay mode and
  spawns the arms itself (the start tick's events are their spawns). It writes the recorded
  settings at their ticks, gives the later events to the world, and compares every hash.
  - Headless, it runs to the end, a tick a frame, and prints whether the replay matches and, if
    not, the tick where it departs. The exit code is 1 when the replay departs with the recorded
    policies.
  - In a window, it plays at the sim speed. The Trace window shows the hashes compared, and has
    a Position slider and Restart. A seek plays the ticks to the play head, a tick a frame; a seek
    back loads the document again (so the world's entities are numbered from 1 again) and runs
    from tick 0.
- **`--arms` on a replay** runs other policies on the same inputs. The run is the recording's
  until the first tick where the policies drive apart. The replay says where it departs, and
  exits 0.
- **A vehicle plant** (`humvee`) replays on the binary that recorded it: Jolt is deterministic
  only within one binary.

`tests/test_lab_acceptance.py` holds the Laboratory's acceptance tests 5 and 6 (§9):
- one Retarget moves every arm's goal on the same tick, and the Stats rows tell apart the arms
  that drive apart;
- the replay gives byte-identical poses and the same final hash;
- with another build of a policy, the run matches until the first tick where the coefficients
  differ.

### `fog`: the fog-of-war stories

```bash
python -m grl_snam.ariadne fog ghost                 # ghost, blocker, city, traffic, pursuit, unit
python -m grl_snam.ariadne fog city --record         # record again first
```

Records the story into `traces/<story>` when that trace is missing or stale (as
`grl-snam fog record`), then replays it with `grl_snam.fog_scene`, the scene the capture and the
live player draw, seen from above. The document is the transport (play, speed, loop, scrubbing),
the recording's captions and the vehicle's HUD. Overview or follow camera.

### `squad`: squad recordings on Austin

```bash
python -m grl_snam.ariadne squad finale-rendezvous   # finale act one
python -m grl_snam.ariadne squad finale-pursuit      # finale act two
python -m grl_snam.ariadne squad convoy
python -m grl_snam.ariadne squad pursuit
python -m grl_snam.ariadne squad convoy --plant jolt:humvee   # recorded on a vehicle plant
```

Records the run into `traces/<run>` when it is missing (minutes; as `finale_record`,
`convoy_record`, `pursuit_record` do), then replays the recorded poses in 3-D Austin: a Humvee per
agent seated at its recorded heading, a pole in its colour, its goal (a pyramid) and its track.
`--plant` records on libcvc's sim_world and that plant (`kinematic`, `jolt:humvee`,
`dynamic:humvee`; [docs/PLANTS.md](../../docs/PLANTS.md)) into `traces/<run>-<plant>`.
The panels are the transport, the captions, a row per agent and the first agent's HUD.

### `fleet`: a live squad of Humvees, on the plant and in the world you pick

```bash
python -m grl_snam.ariadne fleet                         # Austin; GRL-SNAM's torch squad
python -m grl_snam.ariadne fleet --plant humvee          # libcvc's sim_world, Jolt Humvees
python -m grl_snam.ariadne fleet --plant dynamic:humvee  # the dynamic single-track Humvee
python -m grl_snam.ariadne fleet --plant kinematic       # libcvc's sim_world, nav's bicycle
python -m grl_snam.ariadne fleet --world generated --set world.seed=4   # a generated world
python -m grl_snam.ariadne fleet --headless --frames 600 --log run.npz --min-arrivals 2
```

`grl_snam.squad.Squad` run live, each agent starting blind, with New goals and Restart.
- **The plant** is `nav_plant.vehicle` (the Plant combo, `--plant`, `--set`):
  - `torch`, the default: GRL-SNAM's Python squad, the path that trains;
  - any plant libcvc's `plant_host` names: `kinematic`, `humvee`, `roboracer`,
    `dynamic:humvee`, `dynamic4w:humvee`. The squad then runs in libcvc's sim_world, each agent's
    belief its own plane. On a physics plant the agents drive vehicle routes planned on their own
    beliefs.

  Between libcvc's plants the switch is live: the agents keep their poses. To or from `torch`
  the squad is rebuilt. The old names still work (`jolt:humvee` is `humvee`).
- **The world:** the document's ([The world: the document's](#the-world-the-documents)): Austin
  from its `data:` block, another city (`--uri`, or the World window's Load), libcvc's terrain
  generator (`--world generated`), or the flat square (`--world flat`). The squad drives on its
  grid and its plant collides with its geometry. A new world (the World window's Source,
  Regenerate or Load) rebuilds the squad.
- **The panels:**
  - a row per agent;
  - the chosen agent's (`view.car`) coefficients (alpha, beta, gamma, and its clearance);
  - its pictures: the signed distance with its planned route, and its belief (fog of war: grey
    where it has not looked);
  - libcvc's settings and the generator.
- **Headless:** `--log run.npz` writes what the `cars` template writes, a row a tick. The exit code
  is 0, 1 when the run failed, and 3 below `--min-arrivals` (agents that arrived).

Measured on the first fleet with 4 agents over 18 s: torch moves all four (~10 m/s), kinematic all
four (14-18 m/s). On Jolt Humvees two stayed stuck in wall-escape mode before vehicle routes (the
navigator is sized for the story's bodies, not a 4.7 m Humvee). So torch is the default.

### Settings, worlds and plants on `live` and `fleet`

`live` and `fleet` take libcvc's multi-car template's settings, so they are set as in `cars`:
- in the document's `init:`;
- on the sliders (libcvc's Settings panel, `cars_panels.ari`);
- with `--set KEY=VALUE` / `--params FILE.json`;
- from Python (`host.set`).

On libcvc's navigator (fleet's sim_world on a plant; `live austin-freedrive` on a plant, whose
world's navigators read the port's keys) every `nav.*`, `nav.vehicle.*` and `nav_plant.*` key
applies, as libcvc reads it. libcvc's
[docs/CARS.md](https://github.com/transfix/libcvc/blob/master/docs/CARS.md#settings-the-state-tree)
lists them with their units and ranges.

On GRL-SNAM's torch navigator (`SdfNavigator`, normalized units) the keys that mean the same
thing are mapped onto it (`grl_snam/ariadne/_cars.py`). A length or speed is metres in the tree
and times the navigator's scale on it:

| key | torch `fleet` (bicycle) | `live austin-freedrive` (point) | `live austin-learned` | what it sets on the torch navigator |
|---|---|---|---|---|
| `nav.vehicle.vmax` | yes | yes | yes | `kw["vmax"]`, the top speed |
| `nav.vehicle.rr` | yes | yes | yes | `kw["rr"]`, the footprint disc |
| `nav.vehicle.d_hat` | yes | yes | yes | `kw["d_hat"]`, the barrier's range |
| `nav.reach_tol` | yes | yes | | `reach_tol`, the arrival radius |
| `nav.vehicle.a_max`, `a_lat_max` | yes | | | the bicycle's acceleration and cornering |
| `nav.vehicle.wheelbase`, `delta_max`, `k_steer` | yes | | | the bicycle's `L`, steering lock, wall steering |
| `nav.vehicle.allow_reverse` | yes | | | whether it may back up |
| `nav.range_m`, `nav.sense_every` | yes | | | the scenario's sensor range and ticks between looks |

The rest are libcvc's alone and do nothing on the torch navigator: `nav_plant.*`, the risk
governor, `nav.yield.*` and the multi-disc footprint. `austin-patrol` (a route played back) and
`austin-planner` (its own coefficients) take none.

### The world: the document's

`live`, `fleet`, `replay` and `scrub` drive in their document's world, which libcvc's world
runtime (`SceneWorld`) runs, as libcvc's own world documents do (libcvc's docs/ARIADNE.md,
"Worlds"; ARIADNE_WORLDS.md sections 14 and 18). Each document's scene declares its worlds as
nodes with `world:`:

| world | node | what it is |
|---|---|---|
| `data` | `city`, `source: { data: city }` | the city the `data:` block names: Austin's small package |
| `generated` | `gen`, `type: generated_world` | libcvc's terrain generator, its settings on the node (seed 7, 500 m, ...) |
| `flat` | `square` and four walls | a walled square 40 Humvee lengths (193.6 m) across, its grid at half a Humvee (`nav_grid.flat.cell`), as the `cars` template's |

- **One is on:** `scene: world: { source: data }`, the `scene.world.source` key. The scene draws
  only that world, its bodies are the physics world's, and the navigator's grid is its grid.
- **Choosing one is a change to the document:**
  - `--world NAME`, or the World window's Source (libcvc's `world_source` component), sets
    `scene.world.source`;
  - `--uri` / `--bundle`, or the World window's Load, loads another city into `data.city`, as the
    document's `(data-load "city" ...)` does;
  - `--set world.seed=4` (any of the generator's `world.*` keys), or the World window's
    Regenerate, makes a new generated world.
  The ports never build a world of their own.
- **What a port drives on** (`grl_snam/ariadne/_world.py`): the navigator's grid of the world on,
  from `SceneWorld::grid` (`pycvc.AriApp.grid`), at the document's cell (`nav_grid.<world>.cell`,
  else the scene's 2 m) and cut to its `nav_grid.half` (600 m); the terrain's height; and the
  world's geometry, which the plant collides with. On the generated world and on Austin that grid
  is the one `pycvc_gl.cars`'s `make_world` made, cell for cell, so deployed runs do not move.
  On the flat world it is the square's own grid, walled at its edge as `pycvc_gl.cars`'s flat
  world is. From libcvc 4.0.11, SceneWorld's grid of that world (`scene.world.grid.*`) also
  blocks the four walls that stand on the square (transfix/libcvc#1547), and `_world.standing`
  and `_world.check` count them.
- **The vehicles:** `live austin-freedrive` on a plant, its arms and `scrub`'s deploys drive the
  document's own world's vehicles (`world: vehicles:`, `pycvc_gl.cars.HostCars`), which the world
  runs on its clock and collides with its own bodies.
- **Still beside SceneWorld until libcvc's OW7:**
  - **`fleet`'s squad** is a `sim_world` with `plant_host` of its own, so it is handed a
    `pycvc_gl.cars.World` over that grid and that geometry.
  - **A drawn host's grid:** under a window, offscreen or in a page, `pycvc.AriApp.grid` finds no
    world (libcvc 4.0 reads `AppRuntime::scene_world()`, empty when a renderer runs it). The port
    makes the grid as SceneWorld does (`cvc::nav::make_grid`) over the same world, and checks it
    against what SceneWorld publishes (`scene.world.grid.*`).
  - **A generated world's geometry** is SceneWorld's own (`AriApp.world_geometry`,
    `_world.generated_geometry`); a port no longer generates it again from the node's keys.
  - **The crop** (`nav_grid.half`) cuts the grid only; the city's bodies and what is drawn are the
    whole city. It becomes the data node's region with libcvc's world bundles (GB2,
    transfix/libcvc#1380), which cuts all three.
- **A log or a report** records the world as `run` (the world on, the city, the crop) and
  `world_keys` (the generator's settings), and `replay` and `scrub --view` choose that world in
  their document again. Logs from before read the same way.

### `material`: material-aware navigation

```bash
python -m grl_snam.ariadne material
```

`grl-snam material-demo`'s two stories (the fog scenario and the reactive swarm), each with
material off and on, run as async functions on the app's background pool while the window
draws; each shows a picture (drawn with numpy, no matplotlib) and the off/on numbers.
The runs have no time cap, since each story ends on its own step budget. With
`--headless` or `--offscreen`, a run that does not finish ends the port with exit code 1 and
the reason.

### `coph`: CoPH-Stagewise's worlds in 3-D (demo 2a)

```bash
python -m grl_snam.ariadne coph crossing                       # live, seed 76000
python -m grl_snam.ariadne coph hazard --scene severe          # live, seed 79000
grl-snam coph crossing --out runs/crossing                     # every arm, headless (T1)
python -m grl_snam.ariadne coph crossing --from runs/crossing  # replay two of them
python -m grl_snam.ariadne coph crossing --headless --log run.npz --min-goals 4
python -m grl_snam.ariadne coph walkthrough --from runs/coph   # crossing, then hazard ('severe')
python -m grl_snam.ariadne coph walkthrough --from runs/coph --offscreen --width 1920 \
    --height 1080 --record coph-walkthrough.mp4                # the same, as a video
python -m grl_snam.ariadne coph crossing --from runs/crossing --bake crossing.coph.npz
python -m grl_snam.ariadne coph crossing --from crossing.coph.npz --tour   # no torch needed
```

The vendored crossing and hazard demos (`grl_snam.coph`, `grl-snam coph`), with communication off
on the left and CoPH on the right, on the same seed. Crossing shows `disabled` beside
`reciprocal_fixed`; hazard shows `none` beside `field` (`--arms A,B` picks others). A nameplate
north of each floor names its arm.
- **The claims, as the roadmap's §8 labels them** (the Headline window):
  - in green, what the reference established, with its own seed counts: crossing's 27.1 m team
    saving over 2 seeds x 4 arms with 16/16 goals, and hazard's worst-case excess cost of 4.6
    against 68.1 over 4 scenes x 8 arms;
  - this run's own number, once both arms finish;
  - in amber, what the reference has not established: a gain from replay (it runs in both arms),
    from receiver field fitting (it runs in the CoPH arm), or from adaptive-rate sharing, which
    neither demo exercises (both export every 0.96 s);
  - in amber, that the validation gate cannot reject: its 0.003 slack is about 100 times the
    typical held-out field loss, and the reference's 40 episodes kept all 5,212 updates. The line
    counts this run's kept and rejected updates up to the play head, and how many of the kept
    ones made the held-out field loss worse.
- **The layout.** The windows are docked so that the floors stay clear: CoPH and Learning down
  the right, the Headline above and Agents below, and the camera frames the floors in the rest.
  The window opens at 1600x900 unless `--width` and `--height` say otherwise.
- **The walkthrough** (`--tour`, or `walkthrough` for both demos in turn). It plays the default
  arms and seed as a sequence of steps, each with a caption in the Headline: camera moves, the
  play head at a set speed, and the heat map. Its times come from the episodes. The CoPH window's
  Back, Next and Restart buttons drive it, and Playing or a drag of the position slider hands the
  run back to the presenter. Each step also picks the heat map and shows or hides the Learning
  panels. Once the presenter changes either, later steps leave it as they set it, and Restart
  hands it back to the tour (`Tour.CHOICES`).
  - The run never stops for a caption. During camera moves and holds it plays on slowly, and at
    the episode's end the camera drifts.
  - **Agents pass through each other.** CoPH-Stagewise models no contact between agents: each
    senses only the walls, the doors and the risk. In crossing the two pass through each other
    on the south corridor (at 63.5 s with CoPH, at 104.8 s with communication off). The tour
    shows the first pass close up and says why. The status line says so whenever two driving
    agents overlap, and a finished run's status line counts the contacts (the robots' discs
    overlapping) and the closest approach, apart from wall hits. In hazard both robots end on the
    same goal, overlapping.
  - The video is on GRL-SNAM's Pages site, on the CoPH poster (`pages/site/coph/`).
  - [`docs/coph-guide.md`](../../docs/coph-guide.md) is the demo's guide for the CoPH researchers:
    what each demo runs, what everything on the screen means, how the playback page and the page
    that computes the crossing with libcvc's C++ port (`coph/native/`) differ, and how to run it.
  - A tour replays episodes: `--from DIR` (for `walkthrough`, `DIR/crossing` and `DIR/hazard`).
    It computes missing ones there first, headless, which takes about 20 minutes for crossing.
  - In a window, a finished tour leaves the window open for questions. Close it, and
    `walkthrough` goes on to hazard.
  - `--shots DIR` writes a PNG at the end of each step. `--record PATH` writes every frame to an
    H.264 mp4 through ffmpeg (on PATH, in `$FFMPEG`, or `--ffmpeg`). With `--offscreen`, frames
    step 1/30 s of the tour whatever the machine's speed, so the video plays smoothly.
- **Live, or a replay.**
  - Live, each arm runs in a worker process. The runner is called exactly as `grl-snam coph`
    calls it, so the outcomes are the same (`tests/test_coph_feed.py`). The play head follows the
    run while Live is on.
  - A full crossing arm takes about 20 minutes of computing for about 130 s of episode, and a
    hazard arm about 6 minutes. A live run therefore plays slower than real time.
  - `--out DIR` keeps the episodes in `grl-snam coph`'s layout, and `--from DIR` replays them.
  - **A run file** (`grl_snam.coph.runfile`, `*.coph.npz`, about 0.7 MB a demo, against 15-46
    MB of episodes an arm) plays a run back without torch. `--bake FILE` writes one from the
    episodes under `--from` (computing them first when missing), and `--from FILE` plays it. It
    carries each arm's messages, its floor's corridors and true risk field, its nameplate and
    the Learning window's series. An agent's own field is drawn with numpy
    (`grl_snam.coph.timeline.risk`, equal to the vendored torch `model.risk` to 1e-12).
- **In a web page** (`pages/assemble.py --coph`, on libcvc's ariglx-web): the Pages site's
  `coph/live/` plays each demo's run file, baked when the site is built. It opens on the
  walkthrough. `?demo=crossing`, `?demo=hazard` or `?demo=coverage` picks the demo (`GRL_SNAM_COPH_DEMO`, which
  `{demo}` in `--from` names), the tour runs on the page's frames, and the camera refits when the
  canvas changes size. The poster (`pages/site/coph/`) links to it.
  - **Even playback.** The page's frames come unevenly, and the Host passes each the wall-clock
    time since the last. `Pace` caps that at 0.1 s and smooths it, so a slow frame no longer
    stalls the run and then jumps it ahead. Each frame also does about the same drawing:
    - a floor's image is redrawn only when what it shows changes, and one arm's a frame;
    - one agent's track is redrawn a frame;
    - the sensor rings are meshes that follow the agents, not part of the floor's image;
    - demo 2c's floor (`Floor.coverage_image`) keeps its last image and repaints only the cells
      whose coverage changed, to the same pixels as `Floor.coverage_base` (about 20x faster
      natively when a robot covers a cell);
    - a message's arc is a node made while the view loads, `UNIT_ARC` laid from sender to
      receiver by its transform, so a delivery moves a node instead of making a path (each new
      message used to redraw every arc on that arm);
    - the readouts and the Robots table go through `Said`, which gives the host only what changed,
      and only the table's changed cells.

    Timed in the page (the live page's files with this code, each frame playing 1/60 s): Python
    per frame went from a median 9-13 ms, slowest 42-67 ms, to 5-9 ms, slowest 12-29 ms.
- **The floor:**
  - the surveyed corridors;
  - the risk field as a heat map: the truth, or one agent's own `r` over its kept stages (the
    Heat map combo, `--heat`);
  - each agent's three stages, the newest brightest;
  - its sensor disc.
- **The rest of the scene:**
  - Crossing's doors are full-width slabs, drawn once an agent of that arm has sensed or been
    told about them.
  - The agents are RoboRacer-sized (0.58 m), heading along their velocity. pycvc_gl packages no
    RoboRacer model, so they are the Humvee model scaled down when it is installed, else boxes.
  - Each packet is an arc from sender to receiver at delivery: green when the receiver's gate
    accepted the update that took it in, red when not, and as wide as its bytes.
- **The panels:** one row per agent per arm:
  - status, version, `pi` (risk, barrier), damping;
  - accepts and rejects, with the last update's reason;
  - packet payload bytes sent and received;
  - the energy ledger: work, heat, kinetic change, shaping jumps and the balance residual.
- **The learning panels** (the Learning window). They draw on pycvc_gl's `chart:` (libcvc
  3.7.14, `host.set_plot`). On an older pycvc_gl the document hides the window, and the port runs
  as before. For one agent (the Agent combo), each arm's learner at each of its updates:
  - **Held-out field loss**, before and after the update. The gate compares the two on the
    learner's validation readings, and the chart draws the gate's threshold, before + 0.003.
    That slack is about 100 times the typical loss here, so the gate accepts every update.
  - **One statistic below** (the Show combo):
    - the own field against the truth, `|r - r_true|` over the corridor its stages cover,
      where it has sensed (with a 10th..90th percentile band) and elsewhere;
    - the damping estimate against the world's;
    - `pi`;
    - the held-out plant loss;
    - the replay cost.
  - **Markers** where the agent first knew of a door and where it reached its goal. A cursor
    follows the play head, and a click on either chart seeks there.
- **Headless:** the run goes to its end. `--log run.npz` writes the `cars` template's log shape,
  with one column per agent per arm. CoPH drives a point, so `steer` and the commands are NaN, and
  the force is `coef_ux` and `coef_uy`. The ledger and the learner are `coef_*` columns too.
  - The exit code is 0, 1 when a run failed, 2 for bad arguments, and 3 below `--min-goals`.
  - `--at SECONDS` starts the play head mid-run, for a screenshot (`--offscreen --png`).

It needs torch, as `grl-snam coph` does (but not to play a run file), and no city.

#### `coph coverage`: two robots clean a floor while spills appear (demo 2c)

```bash
grl-snam coph coverage --out runs/coverage                       # 10 paired seeds x 6 arms, headless
python -m grl_snam.ariadne coph coverage                         # live: off, coverage, coverage_field
python -m grl_snam.ariadne coph coverage --from runs/coverage --tour
python -m grl_snam.ariadne coph coverage --from runs/coverage --arms vtask_off,vtask_coverage,vtask_coverage_field
```

GRL-SNAM's own demo (`grl_snam.coph.coverage_demo`), on the same viewer with three floors side by
side. Two of CoPH's point masses, drawn as round robots, cover a floor of 8 x 6 blocks of 1 m
while spills appear: the cleaner (risk weight 0.25) mops them and the avoider (6) keeps off wet
floor, each pricing the spill field at its own weight.
- The arms share nothing, a coverage message every 0.96 s, or that and CoPH's field packets. A
  planner above CoPH picks the goals, or (the `vtask_` arms) the goal is the nearest uncovered
  block, re-chosen every step.
- The robots avoid each other. Each senses the other within 1.25 m and puts it in its own safety
  layer (the vendored controller's CBF projection and step guard), and two robots meeting pass on
  their right. The cleaner has right of way: a held-up avoider gives way to a neighbouring node. A
  contact (centres under 0.6 m) ends the episode as a failure.
- The floor shows who covered what (orange, blue, purple for both), the spills as the true risk
  field at the play head, and each robot's goal. Coverage messages are low cyan arcs.
- The Robots table stands in for Agents: per arm, the floor covered and the spills cleaned, then
  cleaner / avoider. The Headline has no reference result; its cyan line gives the paired seeds.
  The status line counts wall hits (a robot leaving the lanes) and contacts between the robots
  separately, with their closest approach.
- [`docs/coph-guide.md`](../../docs/coph-guide.md#demo-2c-two-robots-clean-a-floor-while-spills-appear)
  covers it in full, with the measured numbers. Its walkthrough video is on the CoPH poster's
  demo 2c section (`pages/site/coph/coverage.mp4`), recorded with `--tour --offscreen --width 1920
  --height 1080 --record`.

### `coph-cars`: CoPH drives the cars (demo 2b, exploratory)

```bash
python -m grl_snam.ariadne coph-cars --arms --seeds 1 2 3 --out runs/coph-cars            # headless arms
python -m grl_snam.ariadne coph-cars --arms --layout convoy --seeds 1 2 3 --out runs/convoy
python -m grl_snam.ariadne coph-cars                      # the cars template's window, CoPH driving
```

Each car of libcvc's cars template carries one CoPH learner (`grl_snam.coph`, in the demos'
profile), as libcvc's `NAV-COPH-ROADMAP.md` §3.3 specifies:

- **Scale and clocks.** Froude scaling by `ctl.scale` (lengths x `s`, times x `sqrt(s)`), with one
  CoPH frame for all cars. CoPH steps every `0.12 sqrt(s)` s (two ticks at `s` = 1) and holds its
  force between steps.
- **Allocation.** Every tick the held force goes through `grl_snam.coph.allocation` to a steer
  and an acceleration. The learner observes the force the car took, and the force it did not take
  is booked as the unallocated work.
- **World.** Obstacles are the occupied cells in the sensor radius, as disks
  (`pycvc.nav_visible_obstacles`). Risk readings sample the risk plane of a material layer the
  port lays on the world: one seeded patch across each car's line to its goal. The goal well uses
  a local goal 30 m along the line.
- **The arms' world.** `--arms` runs headless in a world document of its own
  (`coph_cars.ArmsWorld`, `coph_cars.world_doc`): an open square 40 car lengths across, walled at
  its edge, on a grid of half a car length, its cars the template's `pycvc_gl.cars.HostCars`
  (pycvc-gl 4.0.17+) stepped a tick at a time. The window runs the template's own worlds.
- **Stages** follow the car along either axis (the demos' learner's rule). Routing is the
  profile's own A* through sensed footprints, since the cars' worlds have no surveyed network.
- **Panels.** The coefficient plots are `pi_risk`, `pi_barrier`, `damping` and `version`. The
  ledger is logged as `coef_*` columns. The Rasters window's cost is the chosen car's `V`
  (`ctl.view` 0) or its `r` (1). The template's predicted paths hold each car's current force;
  they teach the learners nothing.
- **Arms** (`--arms [off coph raw]`): communication off, CoPH packets and raw readings, headless,
  over paired seeds (each seed gives every arm the same starts, goals and patches). They run on
  the template's script API on a RoboRacer-sized flat square (21 m across), and a car arrives
  within 1.5 car lengths of its goal. `--layout convoy` puts the cars in a column on one route.
  `REPORT.md` leads with the allocation residual and the ledger, then arrivals, path length,
  contacts, excess risk cost against the best arm, bytes, and the packets by the receiver's
  verdict. `--logs` keeps each episode's template log.

Two things differ from the spec, because of the template:
- Inside the template's own loop (the window), a controller does not see the world's grid
  (`CarsState.world` is its kind), so obstacles come from the cars' rays.
- The template's flat square is a Humvee's (194 m across) whatever the vehicle, so the window's
  RoboRacers drive a large square. The arms use their own.

It is exploratory: the formulation treats a fully actuated point, and the allocation is new.
Claim only what the paired seeds measure. It needs torch and pycvc-gl 3.7.12+.

### `learn`: did it learn?

```bash
grl-snam ariadne learn run/history.jsonl                          # one training run
grl-snam ariadne learn seed*/history.jsonl --arms arms.json       # seeds, and the arms
grl-snam ariadne learn run/history.jsonl --follow                 # a run still training
grl-snam ariadne learn seed*/history.jsonl --arms arms.json --headless --report report.json
```

The learning instruments as windows. The port reads learning histories with `grl_snam.learning`:
any trainer that follows its conventions (`coef-train`, `grl-snam train`, `train_coef_energy`,
libcvc's `coef_trainer` and downstream trainers alike). It also reads an optional arms table
(`grl-snam arms-eval`'s `grl_snam.arms/v1`, or the A/B harness's JSON), and makes
`grl-snam learn-report`'s claims on them.

- **Did it learn?**: every claim, pass or fail, with its evidence, and the summary.
- **Loss**: the held-out curve Term picks against its training twin, marked where it was best,
  bent (Kneedle), went flat and turned back up. With several runs, Runs shows their band (the
  marks are the mean curve's) or each run's own curves and pick.
- **Heads**: a head's mean over the probe or held-out set, with its spread as a band, per run,
  marked where it settled.
- **Training**: each run's gradient norm, and each head's dtheta / theta per checkpoint for the
  run Run picks.
- **Checkpoints**: that run's checkpoints with Term's value, the pick marked `*`.
- **Arms** (with `--arms`): each arm's mean [95% CI] per metric, primary metrics first, and its
  paired difference to the untrained arm. `*` marks a CI that excludes 0, with better or worse.
- **Planted** (when a history logs `...planted.<region>.rel_err`): each region's recovered error
  at the pick and at the start, against `--planted-bound`.

The curves are pycvc_gl's `chart:` (libcvc 3.7.14). On an older pycvc_gl each window shows its
marks as text, and the tables are the same. `--follow` re-reads a history when it changes and
re-makes the claims at most every `--every` seconds. Headless, the port writes `--report` and
exits; `--strict` makes it exit 1 when a claim fails. It needs no torch and no city.

It also runs in a browser, on libcvc's `ariglx-web` (CPython, pycvc, pycvc_gl and numpy in
WebAssembly): there the port's Host adopts the page's, `host.run()` returns at once and the page
runs the frames, and the documents are read from files even when a package is in a zip
(`_host.BROWSER`, `_host.on_disk`). [`pages/`](../../pages/README.md) builds that page for
GitHub Pages.

### `replay`: a recorded run, played back

```bash
python -m grl_snam.ariadne live austin-freedrive --plant kinematic --arms trained,untrained,constant \
    --retarget-at 20 --log run.npz --headless --frames 900
python -m grl_snam.ariadne replay run.npz
python -m grl_snam.ariadne replay run.npz --at 26 --paused --camera orbit --offscreen --frames 90 --png at26.png
```

`replay` plays back a run log that `live --arms --log` wrote.
- **What it draws:** it rebuilds the recorded world from the log (the city, a generated world or
  the flat square). Each arm's ghost and track appear where the arm was at the play head.
- **The windows:** the Stats and Ledger windows (`docs/stats_panels.ari`) show what the live run
  showed at that tick, cell for cell. The replay writes them with the live run's own code, and
  `tests/test_ariadne_live_arms.py` checks this at the run's end and mid-run.
- **The transport:** `docs/replay.ari` has libcvc's `sim_transport` component:
  - Paused and Speed;
  - Step, which moves the play head one tick on while paused;
  - Restart.

  Beside it, a Position slider scrubs, and Loop and the camera are there too.
- **The charts** draw the whole run with a cursor at the play head (`play.t`), and a click on one
  seeks there.
- **The flags:** `--at SECONDS` starts the play head there, `--paused` holds it, `--loop` wraps it,
  and `--camera orbit` frames the world.
- **Headless,** nothing is drawn and no world is built: the panels follow the play head for
  `--frames` frames.
- **The exit code** is 0, and 2 for a file that is not a run log.

### `scrub`: watch it learn

```bash
python -m grl_snam.ariadne scrub run/history.jsonl                           # Austin, Humvee
python -m grl_snam.ariadne scrub run/history.jsonl --plant humvee --plant kinematic  # both
python -m grl_snam.ariadne scrub run/history.jsonl --world flat --ticks 600
python -m grl_snam.ariadne scrub run/history.jsonl --headless --report scrub.json
python -m grl_snam.ariadne scrub --view scrub.json [more.json ...]          # deployed before
```

`scrub` deploys every checkpoint of a training run. The learning history names the policy each
checkpoint saved: its `blob`, a `.cvcnav` or a `.pt`. A relative path is the history's
directory's, and blobs that are not there are listed and skipped.
- **The scenario:** each policy drives a vehicle of the document's world (`docs/scrub.ari`'s
  `world: vehicles:`) on `--plant` from the scenario's start to its goal for `--ticks` ticks, from
  the world's tick 0, as `live --arms` drives an arm, tick for tick. So checkpoint 0 deployed here
  is the untrained arm deployed there (on the same plant), which the tests check.
- **The plant:** `humvee` by default, the Jolt Humvee, which collides with the world's buildings.
  A car that drives into one stops against it. `kinematic`, nav's bicycle, has no collision
  response, so its cars drive through buildings: the scrubber's default until 2026-11-19.
  - `--plant` given again deploys every checkpoint on each plant, and the Scrub window's
    Plant combo shows the same run and step on another.
  - One `--report` holds one plant's run.
- **The cache:** each run is a run log, cached at `<history>.scrub/<blob sha256>-<scenario
  hash>.npz`. A second look costs nothing. The scenario hash covers the world (the document's
  world on, its city and its grid's crop, and a generated world's `world.*`), the start and goal,
  the seed, the ticks, the plant,
  the policies' frame (`--scale`, else the first `.pt` checkpoint's), the settings set on the
  command line, and libcvc's version.
- **What to look for:** [`docs/scrubber-guide.md`](../../docs/scrubber-guide.md) describes each
  window, and what a policy that is learning something useful looks like there.
- **Checkpoint k** is picked by a combo, a slider, Previous and Next, Most apart, or a click on
  a chart. It opens on the history's pick (`--at K` for another, `--at far` for the checkpoint
  whose car gets farthest from step 0's). Its car (orange, opaque) runs beside step 0's (blue,
  see-through) over the episode, each with its whole path drawn, with the Stats and Ledger
  windows for the two. The Episode window has the sim transport: Paused, Speed, Step, Restart.
- **How far apart they drive:** `apart_m` is the farthest k's car gets from step 0's at the same
  tick. The Scrub window says it for k (and at the end), and for the run's checkpoints all told.
  Under a car's width it says the two drive as one: the ghosts overlap, and scrubbing changes
  nothing you can see.
- **The deployed metric** (the Metric combo: reached, time, path, ticks penetrating, clearance,
  what is left to the goal, apart from step 0) is charted against the checkpoint's step, with
  step 0's as a dashed line. The Checkpoints window (Table) has them all as a table, one row per
  checkpoint.
- **Frames:** each frame moves the two cars to the play head. The Stats and Ledger tables follow
  it at most five times a second while it plays (at once for a new checkpoint, run or arm),
  writing only the cells that changed, and the paths are drawn once per checkpoint, so the frame
  costs about 1.5 ms of Python natively (25.6 ms before, when every frame rewrote the tables and
  every sixth redrew both trails).
- **The training curve** is a held-out curve from the history, with the `learn` port's marks.
  Both charts carry a cursor at checkpoint k.
- **Headless,** it deploys and reports: `--report R.json` writes every checkpoint's metrics
  and run log (`grl_snam.scrub/v1`), the scenario, and what deployed it (the GRL-SNAM commit,
  libcvc's version). `--blobs DIR` finds the saved policies there first (by file name), and
  `--cache DIR` caches the run logs there instead of `<history>.scrub/`. `--data-set NAME` puts
  the run's data set in the report (the learning check's `retrain`, `fixed/retrain`,
  `world-units/retrain`), and `--lean` caches lean run logs (`grl_snam.run_log/v2`: single
  precision, the cars template's derived fields left out, the arrays packed losslessly; about
  70 KB a checkpoint of 1200 ticks, read back the same), as the Pages site does. A lean log
  cached before they were packed is read, and packed in place.
- **View only:** `--view R.json ...` shows runs deployed before and deploys nothing, so it needs
  neither torch nor the policies, and no sim_world steps. It reads the reports, the run log each
  checkpoint lists (read when first shown) and the history each names, found as given, relative
  to the report, or by file name beside it, so a report travels with its files. A report may also
  be a run's bundle: one zip with the report (`scrub.json`), the history and the logs, which the
  view reads from it (the Pages site ships those; `pages/assemble.py` writes them). It does not
  hash the scenario again. `--data-set` and `--plant` pick the run it opens on. With several
  reports a Run combo picks one (their worlds must be the same),
  and a Set combo their data set when the reports name several. Picking another set shows its run
  of the same name at the same training step, so the learning check's retrains compare side by
  side.
  The world is rebuilt from the report: a generated world from its generator settings, a
  dataset from its package. A generated world's record also keeps its id and digest (libcvc's
  world identity: the id names the world's spec, the digest the world built, layer by layer), and
  the Scrub window shows both, short (`world 5af27285e3dc, digest 8beb5e297bda: the one deployed
  on`). With a digest on both sides the check is the digest: the same digest is the same world,
  and a navigator's grid that differs is only this build's rasterization of it. A digest that
  differs, or a report from before it was kept, is compared with what the deploy kept field by
  field (`world_check`): a generated world's settings and stats, a dataset's version and archive
  sha256, and the navigator's grid (a fingerprint, and its blocked cells, `world_grid`, about 8 KB
  a report). A field an older report lacks is not compared. Another world is "not quite the one
  deployed on", with what differs (its id first, when the spec differs). A grid differing in at most 1% of its cells is the same world
  rasterized by another build of libcvc: the page's wasm libcvc 4.0.7, like 4.0.0's, differs
  from the native deploy in 365 of the generated city's 251,001 cells (0.15%), and the Scrub
  window says so, and how near the two runs shown come to those cells (world-units/retrain/seed0
  at step 2700, where the page opens: 12 m at the nearest, so what they drove past is the same).
  stderr says which fields were compared. With `--no-world`, a city that is not
  on the machine in a browser, or a pycvc_gl without `pycvc_gl.cars`, it shows the windows
  alone. The Pages site's scrub page is this mode (`pages/README.md`).
- **`--windows ID,...`** opens only those windows (`scrub`, `checkpoints`, `training`,
  `episode`, `sim_transport`, `arms_stats`, `arms_ledger`); the Windows menu has the rest. No
  window has a set size: each fits what it shows, as far as the view's edge. `--camera orbit`
  looks at the world from above instead of following checkpoint k.
- **The exit code** is 0, and 2 when the history names no saved policy that is there, the plant
  is torch, or a report or a file it names is not there.

On the learning check's retrain (seed 0, 41 checkpoints, Austin, 60 s each), measured on the
kinematic plant, the default then, so through the buildings, no checkpoint reaches the goal, and
there are two outcomes:
- 25 checkpoints, step 0 among them, stop 516 to 558 m short, after 255 to 266 ticks
  penetrating.
- 16 checkpoints take another turn and end 865 to 883 m away, after 323 to 334 ticks. They are
  scattered from step 400 to step 4000, and include the history's pick (step 2100) and the last
  checkpoint.

Nothing orders the outcomes by training step. That is the null of `docs/learning-validation.md`,
seen checkpoint by checkpoint.

The Pages page's runs, deployed again on both plants with libcvc 4.0.7 and GRL-SNAM 8903d993
(2026-11-25), read back from the page's bundles: the three retrains, five seeds each, 41
checkpoints a seed, 205 a set, on libcvc's generated city for 1200 ticks (70 s), from (−462, 356)
to (388, 12), 917 m apart. No checkpoint reaches the goal on either plant. The start and goal are
two free points far apart on the navigator's grid (`live.start_and_goal`). 4.0.7's grid is not
4.0.0's (#1374, below), so they moved from 4.0.0's (−428, 350) and (36, −236), and these numbers
do not compare with 4.0.0's.

| set | plant | ticks penetrating | least clearance | path | left to the goal | apart from step 0 |
|---|---|---|---|---|---|---|
| `retrain` | kinematic | 60, every checkpoint | −4.47 to −4.45 m | 249–250 m | 753–755 m | 0.0 m; 0.0–1.2 m |
| `retrain` | humvee | 0 | −2.13 to 0.71 m | 236–547 m | 744–872 m | 39.4 m; 71–178 m |
| `fixed/retrain` | kinematic | 60, every checkpoint | −4.46 to −4.45 m | 250 m | 754–755 m | 1.2 m; 1.2 m |
| `fixed/retrain` | humvee | 0 | −1.90 to 0.70 m | 174–542 m | 647–867 m | 42.9 m; 84–187 m |
| `world-units/retrain` | kinematic | 59–60, every checkpoint | −4.36 to −4.26 m | 189–193 m | 745–746 m | 0.3 m; 0.4–0.5 m |
| `world-units/retrain` | humvee | 0 | 0.22–0.71 m | 170–447 m | 595–865 m | 94.8 m; 130–232 m |

"Apart from step 0" is `apart_m`, the farthest a checkpoint's car gets from step 0's at the same
tick: the median over the set's checkpoints, then the range of each seed's farthest.

- "Ticks penetrating" counts the ticks a car's centre is on a cell the navigator marks blocked.
  The generated city's grid blocks 9,050 of its 251,001 cells: 6,159 under buildings, 872 deep
  water, 19 boulders and the grid's 2,000 edge cells. libcvc 4.0.0 also marked the dry ground
  between the −4 m water level and −0.5 m as deep water; 4.0.7 has the fix
  (transfix/libcvc#1374). Every penetrating tick in the table is in a building, none on water.
- On kinematic, every checkpoint of every set drives the same line. At tick 290 (17 s) it noses
  about 2 m into a small building at (−299, 289), backs out by tick 350, and stays within 15 m of
  it to the end: its 59–60 ticks penetrating are that building. Every checkpoint drives within
  1.2 m of step 0, under the car's width (2.2 m), so the two cars overlap all the way and
  scrubbing through a kinematic set shows nothing.
- On the Humvee no tick penetrates, and every checkpoint touches a building (1 to 256 building
  contacts). 17 of the 615 roll over, 15 of them in the last 15 s.
- The Humvee's checkpoints part from step 0: half of a set's get at least 39 m (`retrain`), 43 m
  (`fixed/retrain`) or 95 m (`world-units/retrain`) from step 0's car. Training does not say
  which way: of each set's 200 checkpoints after step 0, 103, 104 and 129 end more than 1 m nearer
  the goal than step 0, and 91, 88 and 70 more than 1 m farther. Spearman's ρ between step and
  distance left is within ±0.14 on 14 of the 15 seeds (`fixed/retrain` seed 3: −0.39).
- `fixed/retrain`'s history picks step 0 on every seed (its held-out best is the untrained net).
  The page opens on `world-units/retrain`, whose checkpoints part most on the Humvee, at the
  checkpoint farthest from step 0 (seed 0, step 2700, 168.6 m), not its pick (step 700).
- In Austin (`scrub-austin/`, the same runs on the data world, libcvc 4.0.7) no checkpoint reaches
  the goal either. Kinematic counts 45 to 126 ticks penetrating, the Humvee none. The Humvee's
  checkpoints part from step 0 by a median of 3.0 to 4.5 m, and that page opens on
  `fixed/retrain`.

To see it yourself, with the retrain's checkpoints from cvcpkg.org:

```bash
cvcpkg install grl-snam-learning-checkpoints --prefix <prefix>
P=<prefix>/share/grl-snam-learning-checkpoints
python -m grl_snam.ariadne scrub docs/learning-validation/retrain/seed0.history.jsonl.gz --blobs $P/retrain/seed0
python -m grl_snam.ariadne scrub docs/learning-validation/fixed/retrain/seed0.history.jsonl.gz \
  --blobs $P/fixed/retrain/seed0                      # the retrain after the fix (§8)
```

**In a browser.** The Pages site's scrub page is `scrub --view` on the learning check's three
retrains (`retrain`, `fixed/retrain`, `world-units/retrain`; the Set combo picks one), five seeds
each, deployed when the site is built on libcvc's generated world on two plants, the Humvee and
kinematic (the Plant combo picks one; `pages/README.md`). It needs no download beyond the page.
On kinematic none of the 615 checkpoints reaches the goal: each stops at the same building, 745
to 755 m short. On the Humvee none does either (595 to 872 m short, with no tick penetrating), and
the training step does not order where its cars end.

### `cars`: N Ackermann cars driven by your own controller

```bash
grl-snam ariadne cars                                       # Austin, 6 Humvees
grl-snam ariadne cars --vehicle kinematic --world generated --cars 12
grl-snam ariadne cars --copy my_cars                        # the template, to edit
grl-snam ariadne cars --controller navigator --grl-policy   # GRL-SNAM's policy as the baseline
```

A template rather than a demo, and libcvc's, not GRL-SNAM's: `pycvc_gl.cars` (pycvc-gl 3.7.12+),
so any multi-car experiment can start from it. It needs no torch. See
[Write your own multi-car controller](#write-your-own-multi-car-controller) below.

## Write your own multi-car controller

`grl-snam ariadne cars --copy my_cars` (or `python -m pycvc_gl.cars --copy my_cars`) writes
libcvc's template: `cars.py`, with a `controller(s, p)` to edit, and `cars.ari`, its panels.
- **Each tick** (`pycvc_gl.cars.DT`: libcvc's tick, 0.05 s before libcvc 4.0.2 and 0.06 s since),
  `controller(s, p)` gets every car's state as numpy arrays (SI units):
  pose, speed, wheel angle, velocity, goal, range rays, collisions, limits and sizes.
- **It returns** `(steer, accel)` per car, which each car's plant takes in the navigator's place.
- **The plant is a state-tree setting**, `nav_plant.vehicle`: `kinematic`, `humvee`,
  `roboracer`, a comma list, or `dynamic[:presets]`. The document's Vehicle combo, its `init:`,
  `--vehicle` or `--set` switch it live. Physics is the host's plant, not something in the `.ari`
  file.
- **So are the navigator's and the vehicles' settings** (`nav.*`, `nav.vehicle.*`, `nav_plant.*`)
  and your own parameters (`ctl.*`).
- **The world:** the document's `data:` block (Austin from cvcpkg.org by default, or another
  package or local bundle), libcvc's terrain generator (its parameters in a panel, recorded in the
  log), or a flat square.
- **Headless:** `--headless --frames N --log run.npz` records every tick's states and commands,
  the coefficients, the rasters and every setting, and sets the exit code.

libcvc's [docs/CARS.md](https://github.com/transfix/libcvc/blob/master/docs/CARS.md) is the full guide. It covers the state table, the worlds, what
kinematic vs Jolt vs dynamic means for a controller (the steering rate, the driver model, tire slip,
measured), every setting with its unit and range, the panels, and batch runs.

What GRL-SNAM adds is `--grl-policy`:
- **With it,** libcvc's navigator (GRL-SNAM's navigator, in C++) drives with the published policy
  (`grl-snam-weights`, which needs torch to export it to `.cvcnav`), in the frame its checkpoint
  records (`meta["scale"]`, passed as `--nav-scale`: 1 unit = 300 m for the published policy; a
  `grl-snam train` checkpoint since docs/learning-validation.md §9 is 20 m per unit).
- **Without it,** `--controller navigator` uses libcvc's built-in policy.

The published policy was trained on the point surrogate. On vehicles it does worse than a
controller made for them ([docs/PLANTS.md](../../docs/PLANTS.md#what-to-expect)).

## Every demo and its port

| GRL-SNAM demo | How it runs today | Ariadne port |
|---|---|---|
| `grl-snam demo austin-freedrive` | VolRover3 or a pycvc_gl window | `live austin-freedrive` |
| `grl-snam demo austin-learned` | VolRover3 or a pycvc_gl window | `live austin-learned` |
| `grl-snam demo austin-patrol` | VolRover3 or a pycvc_gl window | `live austin-patrol` |
| `grl-snam demo austin-planner` | VolRover3 or a pycvc_gl window | `live austin-planner` (needs vtkmodules) |
| `grl-snam demo lab` | VolRover3 only | not ported: it drives VolRover3's own scene |
| `grl-snam fog record / capture / play / all` | trace, mp4, window | `fog <story>` (records, then plays) |
| `finale` (act one, rendezvous) | mp4 | `squad finale-rendezvous` |
| `finale` (act two, pursuit) | mp4 | `squad finale-pursuit` |
| `convoy_record` | traces only | `squad convoy` |
| `pursuit_record` | traces only | `squad pursuit` |
| `squad_record` / `squad_capture` | traces, mp4 | `squad` (Austin runs); `fleet` (live) |
| `Squad(plant=...)`, `--plant` on the recorders | library, `capture --plant` | `fleet --plant humvee / dynamic:humvee / kinematic` (any plant libcvc's `plant_host` names), `squad --plant` |
| `grl-snam material-demo` | two PNGs | `material` |
| `grl-snam coph crossing / hazard` | episodes, `results.json`, `REPORT.md` | `coph crossing` / `coph hazard` (live, or `--from` a run) |
| (new) CoPH driving the cars (demo 2b) | | `coph-cars` (the template's window; `--arms` headless) |
| `grl-snam learn-report` | text, `report.json` | `learn` (the claims, and the curves, heads, checkpoints and arms behind them) |
| (new) policies side by side, recorded | | `live austin-freedrive --arms ... --log`, then `replay run.npz` |
| (new) a training run's checkpoints, deployed | | `scrub run/history.jsonl` |
| `grl-snam capture drive / multigoal` | mp4 | covered by `live austin-freedrive` / `austin-learned` (the same navigator, live) |
| `grl-snam pipeline`, `build-sdf`, `train` | batch | not ported: no picture of their own |
| `wall_vis` | a post-pass for the finale | not ported |
| `*_bench` | console timings | not ported |
| `selftest`, `eval`, `experiments/e*` | console / paper figures | not ported |
| (new) your own multi-car controller | | `cars` (libcvc's template: `--copy DIR`) |
