# Vendored: CoPH-Stagewise

`grl_snam.coph` is a copy of the CoPH-Stagewise package from CoPH-Sense, pinned at one commit.
It holds the method's core and the two demos the CoPH roadmap builds on: crossing traverses and
graded hazards. The copy is kept in sync with upstream by re-vendoring and by the goldens
(libcvc `docs/roadmap/NAV-COPH-ROADMAP.md`, §3.1 and §3.4).

| | |
|---|---|
| Upstream | [SetasAditya/CoPH-Sense](https://github.com/SetasAditya/CoPH-Sense), `CoPH-Stagewise/coph_stagewise/` |
| Commit | `c1f1ff34d0db98c1ac61240778266d6e49b9c853` (2026-11-07) |
| License | MIT, like GRL-SNAM. The authors confirmed this on 2026-11-09. Upstream has no LICENSE file and no per-file copyright lines at this commit, so there are none to carry over. |
| Dependencies | torch, numpy and matplotlib. Upstream's scipy and Pillow are used only by modules that stay out. |

The copied files keep upstream's formatting and names, so that re-syncing is a mechanical diff.
black and ruff skip them (`pyproject.toml` lists them). `__init__.py`, `results.py`, `feed.py`,
`timeline.py`, `runfile.py`, `allocation.py`, `coverage_demo.py`, `coverage_reference.py`,
`coverage_ladder.py`, `coverage_series.py`, `hazard_series.py`, `spill_sites.py` and `floor.py`
are GRL-SNAM's own code and are linted.

## What was copied

**Verbatim** (byte-identical to upstream): `hazard_oracle`, `learner`, `maze_geometry`, `model`,
`records`, `replay_budget`, `route_oracle`, `scenarios`, `shapes`, `sharing`, `stage_prediction`,
`terrain_warning`, `world`.

**Changed** (whole module, with the local changes below): `cooperative`, `route_field`,
`crossing_demo`, `hazard_demo`, `navigation`, `maze_learning`.

**Trimmed** (a subset of upstream's top-level definitions, each one verbatim, under upstream's
module name and docstring, with a `# grl_snam.coph: trimmed ...` note and only the imports those
definitions need):

| Module | Kept | Why it is here |
|---|---|---|
| `diagnostics` | `snapshot`; `InstrumentedLearner`'s hooks as the `Instrumented` mixin | the runner records `snapshot` at every update |
| `cooperative_evaluation` | `SCENES`, `specification`, `CooperativeWorld` | the demos' worlds derive from `CooperativeWorld`; the tests use the scenes |
| `staggered_demo` | `sense`, `packet_effect`, `execute` | `execute` is the two-agent runner both demos call |
| `maze_family` | `NetworkWorld`, `NetworkLearner`, `learner_for` | the hazard demo's world and learner base |
| `evaluation` | `load`, `dump` | episode I/O |
| `cli` | `rollout`, `source_hashes`, `archive_sources` | the single-agent reference loop; manifest provenance |

**New** (GRL-SNAM code): `__init__.py` (the `UPSTREAM` pin) and `results.py`, which writes
`results.json`, `rows.json` and `REPORT.md` from a run's episodes. Its `doors_of`, `door_name`,
`path_length`, `door_events` and `metrics` are copied from upstream's `crossing_visuals.py`, so the
path, detour and saving arithmetic is upstream's.

**New for `grl-snam ariadne coph`** (GRL-SNAM code, roadmap §3.2, T3): `feed.py` runs an arm as
the demos' own `run` does, adding only the runner's read-only `boundary_callback` and
`delivery_callback`, or reads a run's episode file. Either way it turns the episode into plain
messages. `timeline.py` turns those messages into what the viewer draws: each agent's state at a
time, the floor image and the `.npz` log. Neither changes a vendored module. `timeline.py` needs
no torch: it reads `records.Config` only when first asked, and draws an agent's own field with a
numpy copy of `model.risk` (equal to it to 1e-12, `tests/test_coph_runfile.py`). `runfile.py`
packs a run (its messages, each floor's corridors and true field, the learning series) into one
`.npz` that plays back without torch, as GRL-SNAM's web page does.
`tests/test_coph_feed.py` checks that a live run's episode equals `crossing_demo.run`'s (apart
from wall-clock fields) and that its messages equal its replay's.

**New for the cars** (GRL-SNAM code, roadmap §3.3.2, T4 and C5): `allocation.py` allocates CoPH's
planar force to a car's steer and acceleration (the Ackermann allocation) and books the force the
car did not take. The golden pins it (G11), so the cars controller and libcvc's fleet driver
share it. It changes no vendored module.

**New for demo 2c** (GRL-SNAM code; libcvc workstream, "The researchers' ask, 2026-11-24"):
`coverage_demo.py` runs two robots that cover a floor while spills appear, on the hazard demo's
learners (`sharing.LedgerFieldLearner`) and the vendored maze router, unchanged. A planner above
CoPH picks each robot's goals (`layer`), or the goal is re-set each step to the nearest uncovered
floor (`vtask`). Its runner follows `staggered_demo.execute`'s boundaries, sensing, packet protocol
and update cadence, and adds goals that change, a spill field that changes and coverage messages.
`floor.py` holds the floor's cells and spills without torch, so that the viewer's page counts
coverage as the runner does. `feed.py` and `timeline.py` carry its goals, spills, cleanings and
coverage messages. None of this changes a vendored module. `grl-snam coph coverage` runs it.

**Demo 2c's topology ladder** (GRL-SNAM code; libcvc workstream, Dr. Bajaj's ask of 2026-12-03 and
Yi Wang's answers of 2026-12-09): `floor.py` adds four floors with walls, as slabs, the world's own
obstacle kind (`shapes.py`), which the robots sense and their safety layer keeps clear of as it does
the crossing demo's doors. `coverage_demo.py` takes the floor (`--floor`) and adds `coverage_frozen`,
whose learners run in the vendored `Learner`'s existing `mode="frozen"`. `coverage_reference.py`
plans full-knowledge coverage (greedy, and the min-max two-route travelling-salesman problem), and
`coverage_ladder.py` runs every floor and reports. None of this changes a vendored module.

**Demo 2c's episode series** (GRL-SNAM code; step 2 of the plan for Dr. Bajaj's ask, learning
across episodes): `coverage_series.py` runs episodes one after another, each starting
from one kind of state the episode before ended with. `coverage_demo.execute` takes a `carry`
(`carry_in`, `carry_out`): a learner's policy and damping, its route-field cells
(`TerrainLearner.local_cells`, each kept with its age), or the coverage layer's division of labour
(`Planner.set_prior`). It sets the attributes a learner already has, on a learner built as before,
so no vendored module changes. Without a `carry` an episode is as it was. The results are in
[`docs/coph-series/`](../../docs/coph-series/README.md).

**The hazard demo across episodes** (GRL-SNAM code; learning across episodes on the reference's
own task): `hazard_series.py` runs `hazard_demo`'s scenes one episode after another, nothing shared
between the robots, each robot's learner starting from the route-field cells it ended the episode
before with. `RouteMemory` subclasses `hazard_demo`'s field learner (`sharing.LEDGER_MODES["field"]`):
it sets `local_cells` and `local_model_anchors` at construction, and, when asked, keeps carried
cells out of `TerrainLearner.update`'s 256-cell eviction and remembers every cell fitted in the
episode. With nothing carried and neither switch it is the demo's learner unchanged (a test runs
both and compares). No vendored module changes. The results are in
[`docs/coph-hazard-series/`](../../docs/coph-hazard-series/README.md).

**Demo 2c with spills that recur** (GRL-SNAM code): `spill_sites.py` runs demo 2c's episodes in
series whose spills come at a few leak sites. After each learner update the runner notes the cells
of each robot's route field (`TerrainLearner.local_cells`) that read wet, and carries the places
they make into the robot's next episode, where the coverage layer acts on them. It reads the
learner's field and changes nothing in it: CoPH's router, controller and learner run as in every
other episode, and each episode's learner starts fresh. No vendored module changes. The results are
in [`docs/coph-spill-sites/`](../../docs/coph-spill-sites/README.md).

This is 25 of upstream's 120 modules. It is more than the roadmap's estimate of about 15 because
the demos call into `staggered_demo`, `cooperative_evaluation`, `maze_family`, `terrain_warning`,
`sharing` and `diagnostics` at run time. Of those, only the definitions the demos reach were kept.

## What was left out

Everything else in `coph_stagewise/`, in four groups:
- reporting and figures: `crossing_visuals`, `maze_visuals`, `visualize`, `terrain_warning_visuals`,
  `campaign_landscape_visuals` and every `*_report*` module;
- campaigns: `campaign*`, `physical_*`, `completion_*`, `routed_validation`;
- diagnostics and receiver experiments: `decision_*`, `attribution*`, `receiver_*` (including
  `receiver_fitting` and `receiver_summary`), `reconstruction_*`, `localized_receiver*`,
  `packet_feedback`, `model_prediction`, `continuations`, `scheduling`, `solver_diagnosis` and
  `decision_sensitive` (the only scipy users), among others;
- the other demos and scene generators: `maze_demo`, the `maze_family` generator,
  `staggered_demo`'s scenes, `terrain_warning_demo`, `complex_environments`, plus
  `additive_routing` and `route_decision`.

Some verbatim modules still name left-out modules inside branches that the demos' profile and
the default `Config` never reach. If one of those experiments is switched on, the branch raises
`ModuleNotFoundError`:
- `maze_learning` imports `additive_routing` when `route_integral_mode == 'additive_v1'`, and
  `route_decision` when `route_candidate_schema == 1`;
- `route_field.validate_context` imports `additive_routing` and `localized_receiver` (nothing in
  the package calls it);
- `cooperative.CooperativeLearner._field_fit` imports `receiver_fitting` when a
  `receiver_diagnostic_variant` attribute is set.

## Local changes

Every change carries a `grl_snam.coph:` comment in the code.

1. **`cooperative`: `CooperativeLearner` no longer subclasses `diagnostics.InstrumentedLearner`.**
   Its base is `learner.Learner`, so the core no longer loads the diagnostics suite. The hooks
   became the `diagnostics.Instrumented` mixin. An evaluation that wants them composes it first,
   for example `class X(Instrumented, CooperativeLearner)`; `tests/coph/test_navigation.py` does.
   The hooks only record replay calls, proposals and the raw damping proposal (with
   `current_budget=None`), and nothing in the demos reads them, so results are unchanged.
   - Because the mixin now sits above the learner, `Instrumented.update` calls
     `super().update(x)` when `force_invalid` is false: the maze and terrain learners'
     `update()` takes `x` only.
2. **`cooperative`: receiver modes other than legacy are refused.** `receiver_fit_mode` and
   `receiver_validation_mode` other than `'legacy'` raise `NotImplementedError`, because
   `receiver_fitting` and `localized_receiver` are not vendored. Every non-default solver,
   search and localization mode already requires `precision_bounded` fitting upstream, so this
   one check covers all of them.
3. **`cooperative`: `_receiver_acceptance` short-circuits.** It returns `(True, None, None)` when
   there is no receiver fit diagnostic, which is exactly what `receiver_fitting.acceptance` returns
   in that case. Legacy receivers always take this path, and `Learner.update` calls it on every
   update.
4. **`cooperative`: `evaluate_packet` removed.** It wrapped `packet_feedback.evaluate_receiver`, an
   evaluation module that is not vendored.
5. **`route_field`: `terrain_warning` is imported lazily.** `values()` imports `terrain_values`
   when called instead of at module load, so loading the core does not load the cooperative stack.
6. **`crossing_demo.main` ends with `results.crossing(out)`.** This writes `results.json`,
   `rows.json` and `REPORT.md`, and returns the summary. Upstream calls
   `crossing_visuals.report`, which writes the same tables plus figures and a GIF.
   `--render-only` rewrites those files from existing episodes.
7. **`hazard_demo`: `render()` removed, `main()` extended.**
   - `render()` is gone. It drew `crossing_visuals` GIFs and wrote `REPORT.md`; `results.hazard`
     writes `results.json` and the same excess-cost table.
   - `main()` takes `--steps` (default 1800, upstream's) and `--seeds` (default `[79000]`,
     upstream's). Each scene manifest lists one spec per seed, and the jobs run over seeds × arms.
   - `--render` calls `results.hazard`, and a run ends by calling it.
8. **`cli`: `source_hashes` and `archive_sources` cover this package.** They hash and archive
   `grl_snam/coph/*.py`. Upstream covers the whole CoPH-Stagewise tree. Manifest
   `source_hashes` keys are therefore bare file names.
9. **`crossing_demo` and `hazard_demo`: the worker pools are spawned.** `main()` passes
   `mp_context=get_context('spawn')` to `ProcessPoolExecutor`. Upstream uses the platform default,
   which is fork on Linux before Python 3.14. Forking a process that already runs threads can
   deadlock or crash the children. `tests/test_coph.py` runs the CLI in the pytest process, after
   torch and the Ariadne tests have started threads. On Linux CI the forked workers segfaulted in
   garbage collection (CVC-Lab/GRL-SNAM#167, cp312) or hung (main at 34d1f282, cp312).
   - Spawn is Windows' default, so the numbers gate below already ran with it.
   - The smoke pins hold under both start methods.
   - Spawned workers import numpy and torch after the CLI sets the thread variables, as
     upstream's recipe intends. Forked workers inherited the parent's torch instead.

10. **`navigation.guarded_control`: a demo may add another robot.** Three optional keys in the
    learner's navigation context, set by `coverage_demo` around each `action()` call and removed
    after it, so no stage entry, replay or packet ever holds them:
    - `moving_obstacles`: discs `(x, y, r)` added to the CBF projection's shapes;
    - `moving_guard`: discs the step guard also checks. Each must clear the swept step and the
      braking path after it, which runs straight along the velocity for the stopping distance.
      The geometry's discs must instead clear the stopping distance all round the step's end.
      That stricter check held two robots braking at the guard's distance whenever each command
      leaned slightly toward the other: demo 2c, seed 81006, `vtask_off`.
    - `target_offset`: `(dx, dy)` added to the routed target before the nominal command.
    None of them is ever routed around or stored in the geometry store. With none set (every other
    demo, the goldens and the C++ port's parity cases), the function is unchanged:
    `tests/test_coph_coverage.py::test_no_moving_disc_leaves_the_controller_as_it_was`. The C++ port
    in libcvc has no such hook; demo 2c is not one of its parity cases.

11. **`maze_learning.maze_route`: a demo may let the router take a clear waypoint when the snapped
    one is not.** The router takes a waypoint up to 0.65 m along its route, each one checked clear
    of the floor's edge and of reported geometry, and snaps it to a 0.1 m grid. It then checks the
    line to the snapped waypoint again, and if that fails it returns `unsafe_connector` and the
    controller brakes.
    - Beside a wall's end, the snap can move a clear waypoint so that the line to it passes within
      the 0.17 m clearance. A robot that has stopped there gets the same answer at every step.
    - In demo 2c's topology ladder (2026-12-11), that happened in 62 stalls: 48 of the 63 timeouts.
      Replaying the router at each one, the unsnapped waypoint was clear every time, and the robot
      was at least 0.20 m from any wall. With the fix, the walled floors ran again (2026-12-12): no
      stall began with no way on, and the timeouts fell to 29 (`docs/coph-ladder/router-fix/`).
    - With the optional navigation-context key `route_snap_fallback` set, a failed check tries the
      four corners of the waypoint's 0.1 m grid cell, nearest first, and then the waypoint itself.
      It takes the first one that passes both checks. If none does, the router still returns
      `unsafe_connector`.
    - `coverage_demo.FloorLearner` sets the key when it is built, so its stage entries (and so its
      replays and stage predictions) route the same way as the robot. The key is in no packet.
    - With the key unset (every other demo, the goldens and the C++ port's parity cases), the
      router is unchanged: it runs the same checks and returns the same result. Tests:
      `tests/test_coph_coverage_ladder.py::test_the_router_finds_a_way_on_beside_a_walls_end` and
      `::test_only_demo_2cs_learners_turn_on_the_snap_fallback`. The C++ port in libcvc has the
      same key, also off by default (transfix/libcvc#1857).
    - Upstream still snaps this way at main d7829ec (2026-12-05). If a re-sync brings an upstream
      fix, re-run demo 2c's ladder with it and drop this change if the stalls stay gone.

12. **`navigation.guarded_control`: a demo may have the step guard check a wall along the braking
    path.** As vendored, the step's end must clear each wall (a slab) by the 0.17 m clearance plus
    the stopping distance, all round. A robot already at the clearance then cannot move along the
    wall either, since every step it could take ends within that distance, and it brakes at every
    step.
    - In demo 2c's topology ladder (2026-12-12), the other robot pushed a robot to a wall's
      clearance, and the guard then held it there for good: 4 of the 29 timeouts, on the aisles
      and in the rooms (one 0.1703 m from the end of a doorway's wall, for 164 s).
    - With the optional navigation-context key `guard_brake_path` set, a wall must instead clear
      the swept step (as before) and the straight braking path after it, which runs along the
      velocity for the stopping distance. That is how change 10 checks another robot's disc. The
      robot may slide along a wall at the clearance, never come closer to it. The braking path is
      straight because the braking force and the damping both act along the velocity.
    - `coverage_demo.FloorLearner` sets the key when it is built, with `route_snap_fallback`, so its
      stage entries, replays and stage predictions guard the same way as the robot. The key is in
      no packet.
    - With the key unset (every other demo, the goldens and the C++ port's parity cases), the guard
      is unchanged. libcvc's `cvc::nav` has the same key, also off by default
      (transfix/libcvc#1930). Tests:
      `tests/test_coph_coverage_ladder.py::test_a_robot_at_a_walls_clearance_may_slide_along_it`
      and `::test_only_demo_2cs_learners_turn_on_the_snap_fallback`.
    - Upstream checks walls this way at main d7829ec (2026-12-05). If a re-sync brings an upstream
      change, re-run demo 2c's ladder with it and drop this change if the stalls stay gone.

13. **`maze_learning.maze_route`: a demo may let the router link a robot outside the corridor back
    to the network.** The router links the robot to a node only if the whole line to it stays
    within the corridor (0.85 m of a lane) less the 0.17 m clearance, and it checks its waypoint
    the same way. Demo 2c's floors have no outer walls: the lanes end 0.5 m inside the floor's
    edge, and nothing keeps a robot inside the corridor but its own route.
    - In demo 2c's topology ladder (2026-12-17, after changes 11 and 12), the other robot's disc
      pushed the cleaner (its step guard's projection) 0.17 m past the islands floor's top edge,
      0.67 m from the nearest lane. With no node it could link to, the router found no route at
      every step, and the cleaner braked from 75 s to the 300 s horizon (seed 81004, learning off).
    - With the optional navigation-context key `route_rejoin` set, a robot that links to no node
      and is past the corridor's edge (more than 0.65 m from the network) gets a second pass. It
      allows the robot's own distance from the network plus 0.03 m (the sampling's padding)
      instead of the corridor less the clearance, both for the links and for the route's later
      checks. So the robot heads back in and never further out. Walls are checked as before.
    - `coverage_demo.FloorLearner` sets the key when it is built, with the other two. The key is
      in no packet.
    - With the key unset (every other demo, the goldens and the C++ port's parity cases), the
      router is unchanged, and with it set it is unchanged for a robot inside the corridor. Tests:
      `tests/test_coph_coverage_ladder.py::test_a_robot_pushed_past_the_corridors_edge_routes_back_in`,
      `::test_a_robot_inside_the_corridor_routes_as_vendored` and
      `::test_only_demo_2cs_learners_turn_on_the_snap_fallback`. libcvc's `cvc::nav` has the same
      key, also off by default (transfix/libcvc#1930).
    - Upstream links the start this way at main d7829ec (2026-12-05). If a re-sync brings an
      upstream change, re-run demo 2c's ladder with it and drop this change if the stalls stay
      gone.

The entry point is `grl-snam coph crossing|hazard --out DIR [--seeds N] [--steps N] [--workers N]
[--summary-only]` in `grl_snam/cli.py`. `--seeds N` runs the first N seeds counted from the
demo's first seed: 76000 for crossing (default 2) and 79000 for hazard (default 1). The command
sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 unless they are already
set, as upstream's reproduction recipe does.

## Tests

`tests/coph/` holds the upstream tests that cover the copied modules. Each has `coph_stagewise`
renamed to `grl_snam.coph`.

| File | Change |
|---|---|
| `test_core`, `test_route_oracle`, `test_sharing` | none |
| `test_crossing` | `door_name` comes from `results` (copied from `crossing_visuals`) |
| `test_cooperative` | dropped `test_audits_do_not_change_learner_or_work_counters` and `test_cost_components_and_budget` (the cooperative evaluation suite); `test_rollback_and_audit_isolation` became `test_rollback`, without its `audit_receiver` half |
| `test_navigation` | dropped `test_summary_context_and_braking` (`receiver_summary`); the update-budget test composes `Instrumented` for `replay_calls` |
| `test_progress` | dropped `test_summary_context_and_braking`; imports `.test_navigation` |
| `test_stage_prediction` | dropped the four tests on `receiver_summary`, `model_prediction` and `stagewise_diagnostics`; `test_no_evaluator_imports` checks `stage_prediction` and `replay_budget` |
| `test_stage_blending` | dropped `test_logged_landscape_reproduces_blended_and_localized_force` (`maze_visuals`) |
| `test_maze` | `maze_demo`'s `specification`, `MazeWorld` and `configuration` copied in as fixtures; the landscape test became `test_exact_controller_gradients`, without its `maze_visuals` checks |
| `test_staggered_demo` | `complex_environments.scene` and `staggered_demo.specification` copied in as fixtures |
| `test_terrain_warning` | `terrain_warning_demo.specification` copied in as a fixture |

The other 31 upstream test files test modules that are not vendored. That includes
`test_maze_family`, which tests the maze generator.

`tests/test_coph.py` is GRL-SNAM's own test. It covers the CLI, short-horizon smokes of both
demos pinned to numbers that upstream's code produces at the same horizon, and the two
untanglings.

## The goldens

`grl_snam.tools.coph_golden` writes `coph_golden.json`, the golden for libcvc's C++ twin
(`NAV-COPH-ROADMAP.md` §3.4, §5). libcvc commits it in `src/cvc/tests/data`, and GRL-SNAM keeps
a copy in `tests/fixtures/coph_golden`. Every double is its raw bits, 16 hex digits.
`tests/test_coph_golden.py` regenerates the file and compares bytes, so a change to the records,
the configuration or the stage ledger fails there until the golden is regenerated with
`python -m grl_snam.tools.coph_golden --out tests/fixtures/coph_golden` and re-committed in
libcvc.

It holds the C1 cases:
- **G1, the configuration.** 74 `Config` and 5 `CommunicationConfig` cases: the profile, partial
  overrides, every refusal in `__post_init__` (the test checks the set against the source),
  cases where more than one check fails, and modes outside the demos' profile.
- **G4, the stage ledger.** The demos' own learner (`CrossingLearner`) along a scripted path of
  360 ticks, under three configurations. The file states the rules (`stage_rules`), and the test
  rebuilds every tick from them in plain Python.

The demos' learner is a `MazeLearner`, and its stage rule is not `Learner.advance`'s. It moves
along whichever axis left the inner box, by `size * (1 - overlap)`. It pools the readings of
every kept stage and never sets `Stage.anchors`, so `_field_fit`'s overlap continuity rows are
always empty in the demos. G4 pins that rule. The roadmap's C1 text describes `Learner.advance`.

C2 added G2, G3 and G11 (the plant, the potential and command, and the allocation).

C3's cases come from `grl_snam.tools.coph_golden_learner`: G5 (the field fit), G6 (the damping
fit), G7 (the replay) and G8 (the update), at three update snapshots of a scripted crossing run.
- **The run.** One `CrossingLearner` is driven by a script, not by its own controller: the exact
  flow at the world's damping (0.85) in plain Python, a carrot tracker east along the middle row to
  the door and back, and a rational risk bump on the demos' sensor lattice. After each update the
  script rounds what the update committed to multiples of 2^-24, so a snapshot's inputs are the
  same bytes on every OS. Generation checks every update's and every replay's decisions against
  copies nudged by 1e-12 relative, so no decision sits where a platform's last bits could flip it
  (`--no-check` skips that).
- **A snapshot** holds everything `update` reads (`learner_rules` lists it), and
  `coph_golden_learner.rebuild` turns it back into a learner; a test checks the rebuilt learner
  reproduces G5–G8.
- **The tests rebuild** G5, G6 and G8 from the rules in plain Python, and G7's cost from its own
  trace. G7's routed controller itself (the maze route, the CBF projection and the guard) is
  checked by rebuilding the learner and replaying with the vendored code.
- **What the run does not reach.** The replay barely depends on the policy here
  (|d cost / d policy| at most about 3e-3), so every update takes its first candidate, and no G8
  case halves or exhausts the budget. No replay control is projected or braked.

C4's cases come from `grl_snam.tools.coph_golden_packets`: G9 (exports) and G10 (assimilation),
on the same scripted run.
- **G9.** `export` at the three snapshots, with both block bootstraps' resample indices recorded
  from the learner's own generators and injected back (roadmap D8). The demos' learner exports
  twice over: `CooperativeLearner` anchors at four candidates around the agent, then
  `TerrainLearner` replaces them with the four riskiest supported readings and a second
  bootstrap; `MazeLearner` adds the geometry reports. G9 records both.
- **Bytes.** Every export bootstraps from 4 to 6 time blocks, so no covariance is pure round-off.
  Its entries' last bits still change their shortest repr, and so the JSON length. So G9 records
  each packet's *wire* form, with the anchors' values and gradients, the covariance, H and V_task
  rounded to 2^-24. `bytes()` is BIT on that, and the test pins export 0's JSON text in full.
- **G10.** A receiver (the last snapshot's learner as agent '1', its readings relabelled)
  assimilates 37 packets: the wire packets, an earlier export whose anchors are behind it (route
  evidence only), copies from 9 more senders (two are evicted at the cap of 8, oldest first) and
  malformed variants that reach every reason the three `assimilate` layers give. Then its field
  fit with the received packets, and its update, which accepts with 8 messages.
- **The tests rebuild** the bootstraps, anchors and covariances (G9) and the whitened
  Gauss–Newton step (G10) from the rules in plain numpy. They also rebuild the sender and the
  receiver from the file's inputs and check that the vendored code reproduces every case.

C5's case comes from `grl_snam.tools.coph_golden_episode`: G12, an episode of the demos' own runner
(`staggered_demo.execute`, arm `reciprocal_fixed`) with two `CrossingLearner` agents for 60 ticks.
- **The world** is `CrossingWorld` with a fixed rational sensor-noise pattern in place of numpy's
  draws, so the C++ senses the same readings at its own positions. The plant is the world's
  exact flow in torch, so positions are FLOAT64 at atol 1e-6, and every decision is BIT.
- **The episode.** Agent 1 senses the middle door at tick 33 and turns north. Agent 0 learns of
  the door from agent 1's packet at tick 40 and reroutes through the north row. Every update
  takes the other's packet and accepts.
- **Determinism.** Generation checks that no decision changes when the world's damping is
  nudged by 1e-9 relative each way (they hold at 1e-6 too).
- **The tests rebuild** each agent's positions from its forces with G2's closed form.

C5 part 2's case comes from `grl_snam.tools.coph_golden_cars`: G13, the same runner with two of the
cars controller's learners (`grl_snam.ariadne.coph_cars.CarLearner`, demo 2b) for 120 ticks on an
open field (`CooperativeWorld`: two disks and a risk patch between the agents), both starting at
0 s as a fleet of cars does.
- **What it adds to G12.** A car's learner is a bare `CooperativeLearner` whose stages follow it in
  any direction. It routes with the profile's own planner (`navigation.route`: A* through its
  sensor footprints on a 0.1 m grid), since a car's world has no surveyed network, and its packets
  have no maze or terrain layers. The C++ fleet driver (C5 part 2) runs this learner.
- **The episode.** Both cars reach their goals without a hit, each replanning 33 times. They plan
  frontier routes, follow cached waypoints, take the goal directly at the end, and project some
  controls around the disks. Packets arrive both eligible and unsupported, and each car rejects
  one update.
- **Determinism and tiers** as G12's: the sensor noise is G12's pattern, decisions are BIT and
  survive a 1e-9 nudge of the damping, and positions are FLOAT64 at atol 1e-6.
- **The tests rebuild** the positions from the forces, and check that every planned route steps
  between 8-neighbours of the grid.

## The numbers gate

At this commit the vendored demos must reproduce upstream's per-arm results: exactly on the same
OS and torch version; otherwise with the same goal and collision counts, a reciprocal saving
within 0.5 m and a worst-case excess within 0.5. The full demos take 20 to 30 minutes on a
many-core box, so PR CI runs the ported tests and the short smokes. The full gate runs by hand,
and the roadmap proposes it as a nightly.

```bash
grl-snam coph crossing --out gate/crossing --workers 8
grl-snam coph hazard --out gate/hazard --workers 12
```

**Measured 2026-11-12** at this commit, on Windows 11 with cvcpkg's Python 3.12.10, torch 2.8.0
(CPU) and numpy 2.4.6. That is the stack upstream's own reproduction ran on (2026-11-09,
`CoPH-Stagewise/results/{crossing,hazard}_reproduction/`).
- **Crossing** (23.6 min, 8 workers). 16/16 goals and 0 collisions. On both seeds the one-way
  saving is 13.4 m and the reciprocal saving is 27.1 m (oracle 14.0 and 28.0). Finish times are
  132.7 / 134.4 s with communication off and 92.0 / 92.5–93.0 s reciprocal.
- **Hazard** (17.8 min, 12 workers). 64/64 goals and 0 collisions. The carrier's worst-case
  excess cost:

  | none | field | occupancy_0p1 | occupancy_0p25 | occupancy_1 | decision | raw | no_learning |
  |---|---|---|---|---|---|---|---|
  | 68.1 | 4.6 | 12.3 | 14.9 | 25.3 | 25.3 | 4.6 | 4.6 |

- **Exact.** All 40 episode files (8 crossing, 32 hazard) equal upstream's reproduction field
  for field, apart from wall-clock timings. The crossing `rows.json` and its report tables match
  upstream's line for line.

The box was also running other builds, so the times are not benchmarks.

**Packet byte counts depend on the platform.** A packet's size is its compact JSON (decision
D9). The first export bootstraps from a single time block, so its 8 ensemble members are
identical and its covariance is pure round-off. Whether `np.cov` returns exact zeros (`0.0`, 3
characters) or ~1e-35 residues (about 22 characters) depends on numpy's summation order. On this
box the same 8 rows give 112 or 132 exact zeros, 380 bytes apart, depending only on that order.

Linux CI (cp311–cp313) measured the 50-step crossing smoke's `one_way_01` at 80,817–80,834
bytes, against 79,488 here, with the paths equal to 1e-6. So `tests/test_coph.py` pins the
packets' structure, not their bytes. The goldens (roadmap G9, where `bytes()` is BIT) count the
bytes of each export's wire form, rounded to 2^-24 (see The goldens).

## Re-syncing

1. Check out CoPH-Sense at the new commit. Diff the verbatim modules against it and copy them.
2. Re-extract the trimmed modules' kept definitions.
3. Re-apply the local changes above, then update the commit at the top of this file and in
   `__init__.py`.
4. Re-port any changed tests. Run `pytest tests/coph tests/test_coph.py` and the full gate, and
   compare the gate with upstream's own run of both demos at the new commit.
5. Regenerate the golden. If its bytes changed, commit it in libcvc too.
