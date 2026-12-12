# A planner on generated worlds

Scoped 2026-12-11, after B2 ([learning-validation.md](learning-validation.md) §13). Measured;
nothing trained.

B2's pre-registered reading (§13.10) named a planner as the next part to learn. Before anything
is learned, this page measures what the planners GRL-SNAM and libcvc already have add, on B2's own
test pairs, with the same drive and the same constant. What they leave is all a learned planner
could win on these worlds.

- §1–§2, **P0**: the headroom, measured on the 32,000 test pairs, on the seek drive and on libcvc's
  `sim_world`.
- §3: what a learned planner would learn that A* does not, and what P0 says each part is worth.
- §4: the bar a learned planner would have to pass, ready to pre-register. **P1** first finds the
  planner's best constant (B0's analogue); **P2**, the learned planner, is then scored against it.
- §5: libcvc's pieces: what exists, what is missing, and their sizes.
- §6, **P0 under fog**: the same planner on what the agent has seen, replanned as it sees more.
- §8, **P1 under fog**, pre-registered and not yet run: the planner's best constant when the map
  is not known, with a price on the cells the agent has not seen. Its pick is the reference for a
  learned planner under fog.

(B0–B6 name the coefficient net's experiments, so the planner's are P0–P2.)

**The answer, short.** A* with a 12 m standoff from walls, followed at the best constant, reaches
**91.8%** of the test pairs (B2's constant alone: 66.0%), +25.8 points [+24.2, +27.5]. Only 93.3%
of the pairs have a route at all, even one that brushes the penetration line. **So a learned
planner has at most 1.5 points left to win on these worlds**, the map known. libcvc's own
navigator on the same routes (`route_follower`) gets 90.4% (from 62.3%). The learned planner
should be tested where a planner that is not learned falls short: first with the map not known
(§4.3).

**Under fog (§6).** The same planner on what a 60 m sensor has shown the agent, replanned when the
route ahead is blocked, reaches **87.1%**: not knowing the map costs **4.65 points [4.03, 5.32]**.
With the 1.5 points the planner leaves on the map, a learned planner has about **6 points** to win
under fog, four times as many. Replanning more often wins none of them (+0.03). The losses are
detours into walls the agent had not yet seen, which use up the drive's 60 s. With a 30 m sensor
the cost doubles (8.7 points).

## 1. The question

B2 trained coefficient nets on five world families and found none that beats the best constant,
(1, 0.375, 0.0001), on the families' 500 test worlds (§13.6). That constant misses 10,890 of the
32,000 test pairs on the seek drive (66.0% clean reach). B2's `routes` analysis split the misses:

- 21% have no route at the robot's 3 m clearance: start and goal are in different free regions;
- of the rest, libcvc's `sim_world` (its carrot state machine with the wall-follow escape) reaches
  24% with the same constant. Neither drive reaches the other 76%. Those pairs need a route
  around what lies between start and goal, and neither drive plans one.

**P0 asks:** with the carrot on a route from a planner that is not learned, and the same drive and
constant, how much more clean reach is there, and what is left?

## 2. P0: the planners we have, on B2's test pairs

Run 2026-12-11 on `exp/planner-headroom`: the settings fixed in 4aa24cb before the run, the
scorer on `sim_world` in 9d0f1b8 (the runs' logs name 2d3b821 and 4ec250d, the same trees before a
rebase onto `main`). pycvc 4.0.15+cvc.1 (libcvc v4.0.15), as for B2.

### 2.1 The arms

Every arm is the seek drive at the best constant: 1000 ticks (60 s), arrival within 15 m, clean
reach as B2 scores it (arrived, and never past the penetration threshold). Only the carrot
changes.

| arm | the route | planned |
|---|---|---|
| `seek` | none: the carrot 36 m straight at the goal (B2's drive) | — |
| `astar` | `planner.BeliefRoutePlanner`: 8-connected A* without corner cuts on the grid where the SDF clears 3 m, string-pulled (libcvc's `grid_nav` `astar` and `simplify` run it, bit for bit) | once, at the start |
| `clearance` | `route.plan_clearance_route`: the same A* with its clearance surcharge, a 12 m standoff (6 cells) at 1.5 a cell, not string-pulled | once |
| `field` | the cost to go to the goal over the same grid (Dijkstra from the goal, the same moves), walked down from the agent's cell | every tick |
| `hybrid` | libcvc's `plan_vehicle_route`: Hybrid A* over the pose on the world's occupancy, one 3 m disc, nav's bicycle's turning radius (1.0 m), forward only, its default options (a comfort cost to 3 m beyond the disc, heuristic weight 1.5) | once |

- **The follower** is the same for every route arm (`planner_headroom.RouteCarrot` and
  `FieldCarrot`):
  - progress is the nearest route point ahead of the last one, within 36 m of route (`field`: the
    agent's own cell);
  - the carrot is the farthest of nine points, from 36 m along the route back to 4 m, that the
    agent can drive straight to. The SDF must stay above half the robot's radius (the penetration
    line) at 16 points of the segment. If none passes, the nearest is the carrot. It is never more
    than 36 m away;
  - within 36 m of route from the goal it is the seek carrot, so arrival is B2's.
- A pair with no route drives the seek carrot. `hybrid` uses a route only if it reaches the goal.
- **Checks:** `seek` gives B2's `best`, pair for pair, on all 32,000 pairs (the scoring stops
  otherwise). Every arm on a world drives in one batch, and one arm a world, drawn at random, is
  driven alone again and must match bit for bit.
- **Seen before the run:** the settings above were chosen before any test pair was driven. Smoke
  runs that checked and timed the script drove 7 of the 500 test worlds; no setting changed after
  them.
- **The comparisons** are paired differences per pair. The interval is the 95% percentile interval
  of B2's bootstrap without its seed level (each arm is one run): each draw resamples each
  family's 100 worlds, then each drawn world's 64 pairs (`b2_family_training.nested_boot`), 2000
  draws.

### 2.2 The answer

Clean reach %, the seek drive, 32,000 test pairs:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| `seek` (B2's best constant) | 66.0 | 87.7 | 30.0 | 67.5 | 72.5 | 72.1 |
| `astar` | 84.6 | 80.3 | 61.7 | 94.8 | 92.6 | 93.4 |
| **`clearance`** | **91.8** | **99.1** | **64.1** | **98.0** | **98.4** | **99.2** |
| `field` | 87.6 | 91.2 | 60.9 | 95.3 | 95.0 | 95.5 |
| `hybrid` | 82.2 | 85.9 | 57.8 | 88.4 | 88.5 | 90.3 |
| the best of the five, per pair | 92.5 | 100.0 | 64.9 | 98.6 | 99.2 | 99.8 |
| a route at 3 m (B2's test) | 92.7 | 99.8 | 65.9 | 98.6 | 99.3 | 99.7 |
| a route at 1.5 m (the penetration line) | 93.3 | 100.0 | 67.2 | 99.5 | 99.7 | 100.0 |

Each arm − `seek`, points [95% CI]; `*` excludes 0:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| `astar` | +18.6 [+17.0, +20.3]* | −7.4 [−9.1, −5.6]* | +31.6* | +27.3* | +20.0* | +21.4* |
| **`clearance`** | **+25.8 [+24.2, +27.5]*** | +11.4 [+10.0, +12.8]* | +34.0 [+29.3, +39.1]* | +30.5* | +25.9* | +27.2* |
| `field` | +21.6 [+20.1, +23.2]* | +3.5 [+2.0, +4.9]* | +30.8* | +27.8* | +22.4* | +23.4* |
| `hybrid` | +16.2 [+14.8, +17.5]* | −1.8 [−3.3, −0.4]* | +27.7* | +20.9* | +15.9* | +18.2* |

Between planners: `clearance` − `astar` +7.2 [+6.6, +7.8]*; `clearance` − `field` +4.2
[+3.7, +4.7]*; `clearance` − `hybrid` +9.6 [+8.8, +10.5]*; `field` − `astar` +3.0 [+2.5, +3.5]*.

- **A planner that is not learned adds 16–26 points, and the standoff route adds the most.** It
  reaches 91.8%, within a point of every pair that has a route at 3 m (92.7%).
- **No arm ever penetrates on the seek drive**: reach equals clean reach for all five. A pair a
  planner misses is a stall short of the goal.
- **A route along the walls can lose to no route at all, in the city.** There `astar` loses 983 of
  the pairs `seek` reaches and `hybrid` 497. On the pairs `astar` loses, the agent ends pressed
  against a wall (its edge a median 0.2 m from it), a median 173 m short. The string-pulled route
  runs along the 3 m line, inside the barrier's 7 m band (`d_hat`), and the drive stalls against the
  walls it is led along. The 12 m standoff keeps the route out of the band: `clearance` loses 101
  such pairs in all, 43 in the city.
- **Replanning every tick helps less than the standoff.** `field` plans the same shortest routes
  as `astar` but from wherever the agent is, every tick: +3.0 over `astar`, and 4.2 behind
  `clearance`, which plans once. With the map known, a route planned once with room to spare is
  enough.
- **Hybrid A* is the weakest route here.** Its comfort cost reaches only 3 m beyond the disc, so
  its routes also run inside the barrier's band. It plans for a car (a turning radius, a body), which
  the point drive does not need.

### 2.3 Where B2's misses went

B2's 10,890 missed pairs by §13.10's classes, and how many of each class each arm reaches:

| class (B2) | pairs | `astar` | `clearance` | `field` | `hybrid` |
|---|---|---|---|---|---|
| no route at 3 m | 2,304 | 18 | 19 | 19 | 13 |
| a route; `sim_world`'s escape reaches it | 2,049 | 1,820 | **2,022** (98.7%) | 1,896 | 1,592 |
| a route; neither drive reaches it | 6,537 | 5,654 | **6,319** (96.7%) | 5,736 | 4,501 |
| all | 10,890 | 7,492 | 8,360 | 7,651 | 6,106 |
| pairs `seek` reaches that the arm misses | | 1,544 | 101 | 742 | 928 |

The pairs B2 said need a planner are the ones a planner reaches: `clearance` gets 97% of them,
and 99% of those the escape could reach. Each of the 19 "no route" pairs a planner reaches has its
start or goal within 3 m of a wall, which B2's 3 m test counts as blocked; A* starts from the
nearest free cell, and all 19 have a route at 1.5 m.

### 2.4 What is left

`clearance` misses 2,631 pairs (8.2%):

- **2,154 have no route even at 1.5 m**, the penetration line: start and goal are in different
  free regions however close to a wall the robot may go. No clean drive reaches them. 2,102 of these
  are in `lakes` (water between start and goal).
- **131 have a route only between 1.5 m and 3 m** of the walls: gaps 3–6 m wide that the planner's
  3 m grid closes.
- **346 have a route at 3 m** that `clearance` did not complete. Only 4 of them have an A* route
  longer than the 1,080 m the drive covers in 60 s at full speed (their median is 469 m, against
  391 m for all routed pairs).

So **any planner, learned or not, can add at most 477 pairs, 1.5 points, over `clearance` on this
drive in 60 s** (by family: `city` 0.9, `lakes` 3.1, `open` 1.5, `shore` 1.3, `town` 0.7). Picking
the best of the five arms for each pair would add 0.7 of them. The other planners reach 135–178
pairs `clearance` misses, and `seek` reaches 101.

### 2.5 On libcvc's navigator

The same routes on libcvc's `sim_world` (B2's native scorer: the carrot state machine with its
wall-follow escape, nav's kinematic bicycle, 3000 ticks) through libcvc's `route_follower` (the
routes resampled every 2 m, each pose headed along the route, the follower's default options: the
carrot three arrival radii along the route, the farthest the agent can see). `seek` there is B2's
native `best`, reproduced pair for pair. `field` has no native arm: the follower takes a route, not
a field. Arrival is at the pair's own goal (§5 says why).

| arm | all | `city` | `lakes` | `open` | `shore` | `town` | − `seek` |
|---|---|---|---|---|---|---|---|
| `seek` (B2's native best) | 62.3 | 77.8 | 28.8 | 67.0 | 68.6 | 69.2 | |
| `astar` | 75.8 | 63.2 | 58.8 | 91.4 | 81.5 | 83.9 | +13.5 [+11.9, +15.2]* (`city` −14.5*) |
| **`clearance`** | **90.4** | **98.7** | **61.3** | **96.8** | **96.6** | **98.4** | **+28.1 [+26.6, +29.7]*** |
| `hybrid` | 74.1 | 69.8 | 55.2 | 85.6 | 78.8 | 81.3 | +11.9 [+10.5, +13.3]* (`city` −8.0*) |

- On libcvc's navigator the standoff route adds more (+28.1), and the bicycle with a route nearly
  matches the point drive with one (90.4% against 91.8%; without routes, 62.3% against 66.0%).
- It leaves 2.5 points under the 3 m ceiling.
- **On this navigator a route along the walls costs penetrations.** `astar` arrives on 85.1% of the
  pairs but 2,992 of those arrivals put the vehicle's centre in a blocked cell on the way (75.8%
  clean); `hybrid` 81.5% and 74.1%. `clearance` arrives on 91.7%, 90.4% clean (427). Of the 168
  pairs `seek` reaches cleanly and `clearance` does not, 127 arrive with a penetration. (The seek
  drive's arms never penetrate, §2.2.)
- The same pattern in the city: routes along the walls lose to no route, and the standoff route
  wins.

### 2.6 Caveats

- **The map is known.** Every planner here plans on the true grid of a static world. Under fog,
  where the agent plans on what it has seen and replans as it sees more, §6 measures it.
- **One setting per planner**, chosen before the run: the 3 m planning grid, the 12 m standoff at
  1.5 a cell, the 36 m carrot with its line-of-sight clip. P1 is the sweep. These numbers are
  each planner at one reasonable setting, not at its best.
- **The families are B0's** (§12.7): 600 m worlds on a 2 m grid, the relief invisible to the 2-D
  drive except through the water, no soft ground. The test pairs are 300–600 m apart.
- **The ceiling is a connectivity test on the grid**, at the cell's resolution (2 m), on the cells
  nearest the start and the goal. A pair "with no route at 1.5 m" might pass a gap narrower than a
  cell; no planner reached such a pair here.
- `hybrid` plans for nav's kinematic bicycle forward only; on the point drive its car constraints
  only cost it. Its reverse legs and cusps (the follower drives them on `sim_world`) were not used.

## 3. What a learned planner would learn that A* does not

A* returns the shortest route on its grid. Each thing below is something A* takes as a fixed
input. A learned planner could choose it from the world and from how the drive is doing. P0 says
what each was worth at one setting, and what is left for learning.

| what it would learn | what A* does | P0's measure | left for learning on these worlds |
|---|---|---|---|
| **cost shaping**: where the route should keep off walls, water's edge, narrow gaps; how much a detour is worth | a fixed surcharge (`clearance_cost`: standoff, γ) or none | the 12 m standoff: +7.2 over plain A*, and it turns the city from a loss (−7.4) into a gain (+11.4); +14.6 on `sim_world` | most of the 1.5 points (§2.4), and only what P1's best standoff and planning clearance do not take: the 131 pairs whose route runs between 1.5 and 3 m need a planner that goes close where it must and keeps off where it can |
| **waypoint spacing**: how far ahead the carrot goes, per stretch | the follower's fixed 36 m, clipped to what the agent sees | not varied | P1 sweeps it; a learned spacing is what remains after that |
| **when to replan** | once, or (the field) every tick | every tick: +3.0 over once, on the shortest routes; 4.2 behind the standoff route planned once | with the map known, little: the standoff route planned once leaves 1.1 points at 3 m. Under fog (§6), replanning every 0.6 s as well as when blocked adds +0.03 [−0.29, +0.33]: little there too |
| **what to assume about what it has not seen, and where to look** | under fog: unknown is free, so the route runs straight into the unknown | under fog at 60 m (§6): −4.65 points against the same planner on the map; at 30 m, −8.7 | under fog, up to 6.1 points at 60 m (§6.4), most of them detours into walls not yet seen |
| **which planner, per pair** | one planner for every pair | the best of the five per pair: +0.7 over `clearance` | ≤ 0.7, from choosing among these five |

On these worlds, with the map known, the planner's learnable part is small. A constant setting
(the standoff) already takes almost all of the 25.8 points; the learnable remainder is at most 1.5.
**The same holds for any other learner on this drive.** A coefficient net (B3's objective over the
leg included) that beats the constant on the seek drive without a planner is competing for
pairs a planner that is not learned already reaches.

## 4. The bar

A learned planner is scored against the planner that is not learned, at its best constant, as B2's
net was scored against the best constant. Beating the seek drive alone does not count: §2 shows
that any planner does that.

### 4.1 P1: the planner's best constant (B0's analogue)

Pre-register before it runs:

- **The setting grid** of the `clearance` arm: planning clearance {1.5, 2, 2.5, 3} m × standoff
  {0, 6, 12, 18, 24} m × the carrot {18, 36, 54} m, γ 1.5, planned once: 60 settings. Add the
  `field` arm at the best standoff if replanning is in question. (On these worlds 2 and 2.5 m give
  the same planning grid, §8.1, so 45 of the 60 settings are distinct.)
- **The pick:** the setting with the most clean reach on the families' validation worlds (the
  validation role, members 10000–10099; 20 a family drawn with seed 0, 64 pairs each, 6,400
  pairs). Ties go to the larger standoff.
- **Scored once** on the 32,000 test pairs: the pick − `clearance` (12 m), with §2.1's intervals.
  The pick is **R**, the reference for P2.
- Cost: about 60 × 100 worlds × 10 s, 17 CPU-hours (P0's seek scoring: 5 arms on 500 worlds in
  82 minutes on 20 processes, the box loaded).

### 4.2 P2: a learned planner

To pre-register once P1 has fixed R:

- **The learner** (one, named): for example a cost net (per cell, from the world's grid, SDF and
  water) whose output is `planner.astar`'s `cost` raster, with R's follower; or a per-pair choice
  among P1's settings. How it trains is the open decision. A* is not differentiable, so the choice is
  between a black-box search over a small model and imitation of the routes the drive completed on
  training pairs.
- **Worlds:** trained on the families' training role (B2's 1,000-world pool), picked on validation
  worlds (P1's), never a test world.
- **Arms:** `trained` (the pick), `untrained` (its initialisation, which must give R, as B2's nets
  started at the constant), R, `seek` (no planner), and the best of P0's arms per pair
  (descriptive).
- **The pass bar (primary):** `trained` − R, clean reach on the seek drive at the best constant,
  1000 ticks, the 32,000 test pairs. The interval is B2's three-level bootstrap (training seeds,
  then each family's worlds, then each world's pairs). It passes if the interval's lower end is
  above 0.
- **Also reported, no bar:** `trained` − `untrained`; per family; on `sim_world` through
  `route_follower`; on Austin's 8,192 fresh pairs (B2's test seeds 880000–880007), planning on
  Austin's grid.
- **Stated in advance:** `trained` − R cannot exceed R's misses with a route at 1.5 m, which is
  1.5 points before P1 and less after it. Paired comparisons between planner arms here have
  intervals about ±0.5 points. **If R leaves under 1 point, P2 is not run on these families**
  (the null would be built in), and the learned planner goes where §4.3 finds room.

### 4.3 Where a learned planner has room: P0 again, first under fog

A planner that is not learned is near the ceiling only because it sees the whole map. The next
measurement is P0 with the map not known:

- `BeliefRoutePlanner` already plans on a belief grid. `grl_snam.belief`'s sensing (libcvc's
  `sense_batch`) reveals the grid around the agent as it drives. The planner replans when what it
  believes changes the route. The drive's SDF stays the truth, so it still feels the walls it has
  not seen.
- Same pairs, drive and constant: `seek`, R planned on belief and replanned when the route is
  blocked, and R on the true map (P0's ceiling for the planner).
- What R on belief leaves under R on the true map is the room for "when to replan" and "where to
  look": the parts of planning that a constant setting cannot do.
- Size: a belief grid and a replan trigger in `planner_headroom.py` (~150 lines), the same
  scoring. If fog leaves several points, P1 and P2 are run there. If not, the plants come next
  (`sim_world`'s bicycle already leaves 2.5 points; the Humvee is untested).
- **Measured (§6):** at 60 m fog costs the planner 4.65 points [4.03, 5.32], above §6.1's 1 point.
  P1 and P2 under fog are next (§6.4). P1 under fog, and P2's bar under fog, are pre-registered in
  §8.

## 5. libcvc: what exists, what is missing

What this measurement used, and what P1, P2 and a deployed learned planner would need. Sizes are
estimates in lines of C++ (with the binding), the test apart.

| piece | in libcvc v4.0.15 | used here | missing | size |
|---|---|---|---|---|
| grid A*, per-cell cost, string-pull, clearance surcharge | `grid_nav.h`: `astar(…, cost)`, `simplify`, `clearance_cost`, bit for bit with `planner.py` | `astar`, `clearance` (through `nav_native`) | nothing: a learned cost raster goes straight into `astar`'s `cost` | 0 |
| Hybrid A* | `vehicle_route.h`: `plan_vehicle_route` (soft corridors, terrain costs) | `hybrid` | a per-cell cost raster (it takes corridors and slopes, not an arbitrary cost), only if P2 shapes Hybrid A* | ~60, test ~80 |
| a route follower on `sim_world` | `route_follower.h` (vehicle physics P9 R2): retargets the sim's goal to the farthest visible point along the route; pure pursuit on reverse legs and cusps | the native arms, unchanged, on the kinematic bicycle | nothing for generated worlds: it drove all 500 here | 0 |
| arrival at the mission's goal | `nav_stats` latches arrival when the sim reaches its current goal (`reached[i]`), and `retarget` moves that goal | arrival recomputed from the pair's own goal in Python (`native_drive`) | a mission goal per agent that nav_stats reports arrival and progress against, set by the host or the follower. On one test world nav_stats counted 3 (`astar`) and 2 (`clearance`) of 64 pairs as arrived that never came within 15 m of their goal | ~40, test ~60 |
| a grid path as follower poses | `route_follower::set` takes `vehicle_route` poses (x, y, heading, reverse) | converted in Python | a `poses_from_path` helper (headings along the path, forward) | ~20 |
| replanning a stuck route agent | none in C++. GRL-SNAM's `nav_native.VehicleRoutes` replans in Python and needs a physics plant: `nav_sim_world_route_vehicle` gives `None` on the kinematic bicycle | — | a route vehicle for the kinematic bicycle (`L / tan δ`, one disc) | ~20 |
| a cost-to-go follower (replans every tick) | none: `grid_nav` has the EDT and A*, no Dijkstra field from a goal | `field`, in Python | a goal's cost-to-go field and the carrot walk down it for `sim_world`. Only needed if P1 or §4.3 picks per-tick replanning | ~150, test ~120 |
| belief planning under fog | `belief_occupancy`, `sense_batch`, the agents' belief planes; `route_follower` already checks sight on each agent's own plane | — | nothing new in libcvc for §4.3's measurement (it runs in the torch drive) | 0 |

None of this blocks P1, P2 or §4.3: they run on the torch seek drive, as P0 did. The mission-goal
arrival is the one piece to fix before anyone reports a native arm with a follower from
nav_stats alone.

## 6. P0 under fog

§4.3's measurement: the `clearance` planner on what the agent has seen of the world, not on the
map. What it leaves under the same planner on the map is the room for "when to replan" and "where
to look".

### 6.1 The settings (fixed before the run)

Fixed in 3db6cf6, before any test pair was driven under fog. Smoke runs that checked and timed
the script drove 10 validation worlds, two a family (64 pairs each, drawn for the smoke), and none
of the 500 test worlds. 3db6cf6 said 14; the count is corrected here. The two descriptive arms
below were added after that smoke, and a second smoke drove them on five of the ten.

Same as P0 (§2.1): the seek drive at the best constant, 1000 ticks, B2's 32,000 test pairs, clean
reach, the same follower. Only the route changes.

| arm | the route | |
|---|---|---|
| `seek` | none (B2's drive) | must give B2's `best`, pair for pair |
| `clearance` | P0's, on the map: planned once on the true grid | must give P0's `pairs_seek.npz`, pair for pair |
| **`fog`** | the same planner on the agent's belief, replanned when the route ahead is blocked | **the measurement** |
| `fog_every10` | as `fog`, and also replanned every 10 ticks (0.6 s) | descriptive: replanning more often |
| `fog_30m` | as `fog`, with a 30 m sensor | descriptive: seeing less |

`fog` (`planner_headroom.FogCarrot`):

- **The belief.** Each pair has its own: `grl_snam.belief`'s log-odds occupancy (a hit +2.2, a
  miss −1.4, clamped at ±8), unknown everywhere at the start.
- **The sensor** is `sim_world`'s own (the one B2's native scorer drives with): 60 m, 240 rays all
  round, each ray stopped by the first wall, nothing seen behind it (libcvc's `sense_batch`). It
  senses the true walls (the cells where the SDF is below 0) every tick from where the agent is.
  Water stops a ray as a wall does.
- **The planning grid on belief** is P0's test on the believed walls (the belief's occupancy, unknown
  free): free where they clear 3 m. On the true walls it is P0's grid, checked on every world.
- **The route** is `route.plan_clearance_route` on that grid (the 12 m standoff at 1.5 a cell),
  from the agent to the goal. It is planned after the first sense. It is planned again, from where
  the agent is, whenever a cell of the route ahead of the follower's progress is blocked on the grid
  of the belief the agent has now. This is `BeliefRoutePlanner.route_valid`'s test on the route's
  cells. A route is not dropped for a shorter one.
- **No route on the belief:** the seek carrot, and a new plan every 10 ticks.
- **What stays the truth:** the drive's SDF (its barrier still feels the walls the agent has not
  seen), and the follower's line of sight to its carrot, at most 36 m away (inside the 60 m
  sensor).

**What is reported:**

- The levels per family.
- Each arm − `seek`, and `fog` − `clearance`, the primary number, with §2.1's interval (each
  family's worlds, then each world's pairs, 2000 draws).
- `fog_every10` − `fog` and `fog_30m` − `fog`, descriptive.
- What each arm leaves under the ceilings: a route at 3 m no longer than the drive covers in its
  time, and a route at 1.5 m.
- For the fog arms: the replans per pair; the share of the world seen; on the pairs `clearance`
  reaches and `fog` misses, the distance left and the distance driven.

**How it is read:**

- `clearance` − `fog` is what not knowing the map costs this planner at this sensor. A learned
  planner under fog could win that back, plus the 1.5 points that `clearance` leaves under the
  ceiling (§2.4).
- If its interval lies above 1 point (§4.2's bar for running P2), fog at 60 m is where P1 and P2
  are scoped next. If it lies below 1 point, fog at 60 m adds no room worth a learned planner. The
  descriptive arms then say whether more room is to be found by seeing less (`fog_30m`) or by
  replanning differently (`fog_every10`). An interval across 1 point is reported as it is.

### 6.2 The answer

Run 2026-12-11 from 3db6cf6, pycvc 4.0.15+cvc.1 (libcvc v4.0.15). `seek` gave B2's `best` and
`clearance` gave P0's `pairs_seek.npz`, pair for pair, on all 32,000 pairs. One arm a world, drawn
at random, was driven alone again and matched bit for bit.

Clean reach %, the seek drive, 32,000 test pairs:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| `seek` (B2's best constant) | 66.0 | 87.7 | 30.0 | 67.5 | 72.5 | 72.1 |
| `clearance` on the map (P0) | 91.8 | 99.1 | 64.1 | 98.0 | 98.4 | 99.2 |
| **`fog`** (60 m) | **87.1** | **95.8** | **55.7** | **93.8** | **94.4** | **95.9** |
| `fog_every10` | 87.2 | 97.4 | 55.2 | 93.3 | 94.2 | 95.7 |
| `fog_30m` | 83.0 | 92.2 | 50.2 | 89.8 | 90.7 | 92.3 |
| a route at 1.5 m (the ceiling, §2.4) | 93.3 | 100.0 | 67.2 | 99.5 | 99.7 | 100.0 |

Differences, points [95% CI]; `*` excludes 0:

| | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| **`fog` − `clearance`** | **−4.65 [−5.32, −4.03]*** | −3.3 [−4.0, −2.5]* | −8.4 [−10.6, −6.4]* | −4.3 [−5.9, −2.8]* | −4.0 [−5.7, −2.6]* | −3.3 [−4.4, −2.4]* |
| `fog` − `seek` | +21.2 [+19.8, +22.5]* | +8.1* | +25.7* | +26.3* | +21.9* | +23.9* |
| `fog_every10` − `fog` | +0.03 [−0.29, +0.33] | +1.5 [+0.7, +2.4]* | −0.5 [−1.2, +0.2] | −0.5 [−1.1, +0.2] | −0.2 [−0.9, +0.5] | −0.2 [−0.9, +0.4] |
| `fog_30m` − `fog` | −4.09 [−4.61, −3.60]* | −3.7* | −5.5* | −4.0* | −3.7* | −3.6* |
| `fog_30m` − `clearance` | −8.74 [−9.70, −7.89]* | −6.9* | −13.9* | −8.2* | −7.7* | −6.9* |

What each arm leaves under the ceiling at 1.5 m, points:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| `clearance` on the map | 1.5 | 0.9 | 3.1 | 1.5 | 1.3 | 0.7 |
| **`fog`** | **6.1** | 4.2 | 11.5 | 5.7 | 5.3 | 4.1 |
| `fog_every10` | 6.1 | 2.6 | 11.9 | 6.2 | 5.5 | 4.3 |
| `fog_30m` | 10.2 | 7.8 | 17.0 | 9.7 | 9.0 | 7.7 |

- **Not knowing the map costs the planner 4.65 points.** The interval lies above 1 point, so by
  §6.1's reading fog at 60 m is where P1 and P2 are scoped next. Under fog a learned planner has
  up to 6.1 points to win, four times the 1.5 it has on the map.
- **The planner still earns most of its gain under fog:** +21.2 over `seek`, against +25.8 on the
  map.
- **Replanning more often takes none of it overall.** Replanning every 0.6 s as well as when
  blocked adds +0.03. It helps in the city (+1.5).
  - A replan prices the standoff with every wall seen so far, so it moves the route off walls seen
    beside it. The "blocked" trigger ignores those walls.
  - That is probably the city's gain: routes near walls stall there, as on the map (§2.2).
  - Elsewhere it changes nothing measurable.
- **Seeing less costs as much again.** At 30 m the cost doubles, to 8.7 points.
- **`lakes` costs the most** (−8.4). Its lost pairs were replanned a median 23 times and drove
  94% of the distance. These are detours along shores the agent finds only by driving to them.
  - On 13% of the `lakes` pairs, the belief at some point had no route at all (a median 513 ticks
    without one).
  - Nearly all of these pairs have no route on the map either (852 of the 862 have none even at
    1.5 m), and `clearance` reaches none of them. They cost nothing.

### 6.3 How fog loses

`fog` misses 1,638 pairs that `clearance` reaches on the map and reaches 150 that it misses (net
1,488 pairs, 4.65 points).

- **The lost pairs run out of time; they do not stall.**
  - 78% of them drove at least 80% of the 1,080 m that full speed covers in 60 s; under 1% drove
    less than half. On `clearance`'s arrivals the drive averages 97% of full speed (median).
  - They ended a median 164 m from the goal.
  - They were replanned a median 19 times, against 4 on the pairs `fog` reaches. The route on belief
    runs into one unseen wall after another, and each replan is a new detour.
- **They are the long pairs.** On them `clearance` needed a median 529 ticks, against 395 over all
  its arrivals, so they have the least slack for a detour.
- **Where both arrive, the detour is small:** `fog` drives a median 3% farther than `clearance`
  (90th percentile 38%); `fog_30m` 14% (57%).
- **The agent sees little of its world.** By the end it has seen a median 15% of it (30 m: 8%). Its
  first route is close to the straight line (median 398 m; the pairs are 300–600 m apart).
- **The city is the exception.** Its lost pairs were replanned a median 5 times and drove 79% of
  the distance, ending 63 m from the goal. That is closer and slower than elsewhere. It fits P0's
  city loss (routes near walls, §2.2) better than a detour.

### 6.4 What it means for a learned planner

- **Under fog at 60 m there are about 6 points to win** (§6.2). Most are time spent on detours
  into walls the agent had not seen.
- **They are not in when to replan.** Replanning when blocked or every 0.6 s gives the same reach.
  A replan is only as good as the belief it plans on, and the optimistic belief sends the route
  straight into the unknown every time.
- **They are in what the planner assumes about the cells it has not seen, and so where it goes to
  look.** Examples are a price on unknown cells next to water or walls already seen, or a choice
  between the ways round what it has found.
  - A learned version is a raster, as in §4.2: the learner prices cells, unknown ones included, and
    the price goes into `planner.astar`'s `cost`.
  - The constant to beat is the same raster without learning: a fixed price on unknown cells. Zero,
    the optimistic belief, is the arm measured here.
- **Next:**
  - **P1 under fog:** §4.1's grid with a constant price on unknown cells added, the sensor at 60 m,
    picked on validation worlds. Its pick is R under fog. Pre-registered in §8.
  - **P2:** scored against that R, with §4.2's bar (§8.5).
  - Neither is run here.

### 6.5 Caveats

- **One sensor model.** Noiseless rays on the 2 m grid, all round. A ray stops at the first wall
  cell, so every seen cell is exactly the truth; the belief is wrong only where the agent has not
  looked. Water stops a ray as a wall does, where a camera would see across it.
- **Only the optimistic belief** (unknown is free) was measured. A pessimistic one, or a constant
  price on unknown cells, is P1's to measure.
- **The follower's line of sight is the truth.** Its carrot is at most 36 m away, which is inside
  the 60 m sensor but 6 m past the 30 m one.
- **60 s.** The lost pairs ran out of time. With more ticks `fog` would reach more of them; that
  was not measured.
- **The seek drive only.** `sim_world` under fog was not measured. libcvc's `route_follower`
  already checks sight on each agent's own belief plane (§5), so it would need nothing new.
- **The descriptive arms** (`fog_every10`, `fog_30m`) were added after a smoke on validation
  worlds, before any test pair was driven (§6.1).

## 7. Files and commands

| file (`learning-validation/planner/`) | what |
|---|---|
| `planner_seek.json`, `planner_seek.txt` | §2.2–§2.4: levels, each arm − `seek` with intervals (per family), B2's classes, the ceiling, the losses |
| `planner_native.json`, `planner_native.txt` | §2.5, the same on `sim_world` |
| `pairs_seek.npz`, `pairs_native.npz` | per pair, in `b2/pairs.npz`'s order: each arm's clean reach and reach (`[arms, 32000]`, uint8), whether it has a route at 3 m, and each planned arm's route length (m) |
| `ceiling.json`, `ceiling.npz` | §2.4: which pairs have a route at 3, 2 and 1.5 m |
| `planner_fog.json`, `planner_fog.txt` | §6: levels, each arm − `seek`, the fog arms against `clearance` and each other (per family), what each leaves under the ceilings, and the fog arms' replans, sight and losses |
| `pairs_fog.npz` | §6, per pair in `b2/pairs.npz`'s order: each arm's clean reach and reach (`seek`, `clearance`, `fog`, `fog_every10`, `fog_30m`), and per fog arm its replans, plans without a route, ticks without one, first route (m), share of the world seen, distance left and driven (m), and ticks to the goal |

```bash
# pycvc with libcvc v4.0.15 from the cvcpkg catalog, torch (CPU), scipy; B2's world cache
F=experiments/families; X=experiments/learning_proof/planner_headroom.py
SPLITS="--split $F/open.split.json --split $F/lakes.split.json --split $F/town.split.json --split $F/city.split.json --split $F/shore.split.json"

# P0: 20 chunks a scorer (25 worlds each); the pairs come from b2/pairs.npz and are checked against it
python $X score $SPLITS --scorer seek --chunk $k --chunks 20 --cache $CACHE --out seek/$k.npz
python $X score $SPLITS --scorer native --chunk $k --chunks 20 --cache $CACHE --out native/$k.npz
python $X report seek --pair clearance astar --pair clearance field --pair clearance hybrid \
  --pair field astar --json planner_seek.json --pairs-out pairs_seek.npz
python $X report native --pair clearance astar --pair clearance hybrid --json planner_native.json \
  --pairs-out pairs_native.npz
python $X ceiling $SPLITS --cache $CACHE --json ceiling.json --npz ceiling.npz

# §6, under fog: the same chunks; clearance is checked against P0's pairs_seek.npz
python $X score $SPLITS --arms seek,clearance,fog,fog_every10,fog_30m --chunk $k --chunks 20 \
  --cache $CACHE --out fog/$k.npz
python $X report fog --pair fog clearance --pair fog_every10 fog --pair fog_30m fog \
  --pair fog_every10 clearance --pair fog_30m clearance \
  --ceiling docs/learning-validation/planner/ceiling.npz --json planner_fog.json --pairs-out pairs_fog.npz
```

A seek chunk drives five arms on 25 worlds in one batch per world (about 50 s a world on an idle
core); a native chunk drives four `sim_world`s a world on one thread. The scoring took 82 minutes
(seek) and 45 minutes (native) on 20 processes each, on a box under other load. The routes
are planned with `nav_native` (libcvc's `grid_nav`) when pycvc has it, and with `planner.py`'s
numpy otherwise, which gives the same routes more slowly. The fog run drove five arms a world, the
three fog arms sensing every tick through libcvc's `sense_batch` (which the fog arms need). It
took 2 h 37 min on 20 processes on a loaded box, about 6 minutes a world per process.

## 8. P1 under fog: the planner's best constant when the map is not known

Pre-registered 2026-12-11. This section was pushed before any of its settings drove a validation
or a test pair, and nothing is trained. It is §4.1's P1 (not run) under §6's fog.

§6 found that not knowing the map costs `clearance` 4.65 points, and that replanning more often
wins none of them back. P1 under fog asks how much of them the planner's best constant setting
wins back. It adds one knob, a constant price on the cells the agent has not seen. Its pick is
**R under fog** ("R" in this section): the reference a learned planner under fog is scored against
(§8.5).

### 8.1 The setting grid

Each setting is `fog` (§6.1) with four constants changed:

| knob | values | `fog`'s |
|---|---|---|
| planning clearance: the planning grid is free where the believed walls clear it | 1.5, 2, 3 m | 3 m |
| standoff (`clearance_cost`'s `d_safe`, at γ 1.5 a cell) | 0, 6, 12, 18, 24 m | 12 m |
| carrot: how far along the route the follower looks | 18, 36, 54 m | 36 m |
| price on a cell the agent has not seen | 0, 0.5, 1, 2 | 0 |

3 × 5 × 3 × 4 = **180 settings**, and `fog` is one of them. One setting serves all five
families.

- **Planning clearance.** §4.1 lists 1.5, 2, 2.5 and 3 m. On all 100 validation worlds of §8.2:
  - the cells that do not clear 1.5 m are the wall cells themselves;
  - those that do not clear 2 m are the wall cells and their four neighbours, and so are those
    that do not clear 2.5 m;
  - 3 m adds the diagonals, the 3 × 3 that §6.1 uses.

  So 2.5 m is the same grid as 2 m, and it is left out. On the belief, the planning grid is the
  believed walls grown by that neighbourhood: none, the four neighbours, or the 3 × 3. The scorer
  checks on every world that the true walls give the map's grid at the setting's clearance, as
  §6.1's does at 3 m, and stops otherwise. The replan trigger (§6.1: a cell of the route ahead is
  blocked) tests the same grid. The drive does not change. The robot is still 3 m, with the same
  barrier and the same penetration line (1.5 m). Below 3 m the planner may route through gaps that
  the drive has to squeeze through.
- **Standoff:** `d_safe` is the standoff over the 2 m cell: 0, 3, 6, 9, 12 cells. As in P0, it is
  measured from the planning grid's blocked cells, on the believed walls (unknown free). At 0 the
  route is plain A*, not string-pulled.
- **Carrot** (L): the follower's nine candidates at L, 8L/9, …, L/9 along the route, its cap at
  L, and its seek carrot at L (when the belief has no route, and within L of the goal along the
  route). 36 m is P0's and §6's. The progress window stays 36 m and the line-of-sight test 16
  points. At 54 m the carrot is still inside the 60 m sensor.
- **The price on unseen cells** (p) is the new knob. It is added to `planner.astar`'s cost raster,
  through `route.plan_clearance_route`, on every cell the row's sensor has not yet seen
  (`sense_batch`'s `seen` plane), on top of the standoff surcharge.
  - A move into a seen free cell costs 1 grid step (√2 diagonally); a move into an unseen cell
    costs 1 + p (√2 + p).
  - At p = 1, a straight line through what the agent has not seen costs twice as much as the same
    line through what it has seen; at p = 2, three times.
  - p = 0 is §6's optimistic belief.
  - The price never forbids a cell, and the route still runs to the goal through the unknown. A
    positive price makes the planner prefer ways it has seen to be open over a shorter line into
    what it has not seen.
- **Unchanged from §6.1:**
  - the sensor: `sim_world`'s, 60 m, 240 rays all round;
  - the belief: log-odds, unknown everywhere at the start;
  - the replan trigger, and a new plan every 10 ticks while the belief has no route;
  - the drive: the seek drive at the best constant, 1000 ticks, arrival within 15 m, clean reach;
  - what stays the truth: the drive's SDF and the follower's line of sight.

### 8.2 The pick

- **Worlds and pairs:** the families' validation role (members 10000–10099). From each family, 20
  worlds are drawn with seed 0 (`worlds.sample_worlds`). On each world, 64 pairs are drawn with
  seed 0 (`worlds.world_pairs`, 300–600 m apart, as B2 draws them). That is 100 worlds and 6,400
  pairs, and every setting drives the same pairs. Each world also drives `seek` and `clearance` on
  the map as references; they are not candidates.
- **The pick is the setting with the most clean reach** over the 6,400 pairs. Ties go to the
  larger standoff, then to the lower price, then to the larger planning clearance, then to the
  carrot nearer 36 m, then to the shorter carrot. The pick is **R**.
- **Checks:** a world's settings drive in batches (the beliefs take about 35 MB a setting a
  world). On each world, one setting drawn at random is driven alone again and must match bit for
  bit (§2.1).
- **R is recorded first.** R and every setting's validation reach are committed and pushed before
  any test pair is driven under P1.
- **Seen before:**
  - Validation worlds have been driven before, by B0 (constants) and by B2 (its picks).
  - Five of these 100 were driven by §6.1's smoke: `3b50fe577e9e` (`open`), `2703e77a460e`
    (`lakes`), `3f7940a2ec4d` (`town`), `8302769eaaa6` (`city`) and `46b7bcdd77f3` (`shore`). The
    smoke drew other pairs (seed 4242) and drove `seek`, `clearance` and `fog` on them. The second
    smoke (the descriptive arms) drove the other five.
  - No setting here was chosen from those drives.
  - The first three knobs are §4.1's, written before any fog run. The prices were chosen after
    §6's test results, which showed where fog loses (§6.3). No price was tried on any pair.

### 8.3 Scored once on the test pairs

On B2's 32,000 test pairs, the seek drive at the best constant, 1000 ticks:

| arm | the route | |
|---|---|---|
| `seek` | none (B2's drive) | must give B2's `best`, pair for pair |
| `clearance` | P0's, on the map | must give P0's `pairs_seek.npz`, pair for pair |
| `fog` | §6's | must give §6's `pairs_fog.npz`, pair for pair |
| **R** | P1's pick, under fog | **the measurement** |
| `R0` | R's clearance, standoff and carrot at price 0; driven only if R's price is not 0 | descriptive: the price's share |
| `R_map` | R's clearance, standoff and carrot on the true map, planned once | descriptive |

If R is `fog`'s own setting (3 m, 12 m, 36 m, price 0), then R is `fog` and R − `fog` is 0 by
definition. No test pair is then driven for P1, and P2's bar is against `fog`.

**What is reported:**

- All 180 settings' validation reach, per family, and each knob's values with the other three at
  R's. The pick's validation reach is the most of 180 on 6,400 pairs, so it overstates R; only
  the test numbers are results.
- The test levels, per family.
- **R − `fog`, the primary number**, with §2.1's interval (each family's 100 worlds, then each
  drawn world's 64 pairs, 2000 draws, seed 0), and per family.
- R − `clearance` (on the map) and R − `seek`. Where `R0` was driven, `R0` − `fog` (the planner's
  setting) and R − `R0` (the price). `R_map` − `clearance` (R's setting with the map known).
  These are descriptive.
- What R leaves under §6.1's ceilings: a route at 3 m no longer than the drive covers in its time,
  and a route at 1.5 m.
- For R, §6.3's analysis: the replans, the share of the world seen, and on the pairs that
  `clearance` reaches and R misses, the distance left and the distance driven.

**How it is read:**

- R − `fog` is how much of fog's cost (4.65 points) the planner's best constant wins back. It
  has no bar. R is the reference whatever it gives.
- The room left for a learned planner under fog is what R leaves under the route ceiling at
  1.5 m (`fog` leaves 6.1 points). **If R leaves under 1 point, P2 is not run under fog**: the null
  would be built in, as in §4.2.
- If R's price is above 0 and R − `R0` lies above 0, a price on unseen cells is worth something
  even as one constant. A learned cost raster (§8.5) would set that price cell by cell.

### 8.4 The cost

- **What a fog setting costs.** §6's run took 5.7 minutes a world per process for five arms (the
  chunks of 25 worlds took 2 h 23 min to 2 h 37 min, on 20 processes, the box loaded). Three of
  the five were fog arms. P0's five arms without fog took 3.3 minutes a world, about 0.65 an
  arm. So one fog setting is about 1.5 minutes a world on a loaded box. On a quieter box, §6.1's
  smoke drove `seek`, `clearance` and `fog` in about 25 s a world.
- **The validation sweep:** 180 settings × 100 worlds × 1.5 minutes is about **450 CPU-hours**:
  about 23 hours on 20 processes on a loaded box, or about 6 at the smoke's pace.
  - The estimate is at price 0. A price above 0 makes A*'s straight-line heuristic looser, so a
    replan expands more cells. That cost has not been measured.
- **The test scoring:** at most three fog arms (`fog`, R, `R0`) and three arms without fog, as in
  §6's run: about 2.5 hours on 20 processes.
- **The code, before the sweep** (in `planner_headroom.py`, about 150 lines and their tests):
  - the four knobs on `FogCarrot` and `RouteCarrot`;
  - the price as an extra cost raster in `route.plan_clearance_route`;
  - `Grid.blocked_of` at the three clearances, with the per-world check;
  - `score` on the validation pairs above, the settings in batches;
  - a pick step that writes R.

  The code is committed and pushed before the sweep, and the sweep runs from that commit.

### 8.5 P2 under fog: the bar

As §4.2, with R under fog as R:

- **The learner** prices cells from what the agent has seen: the believed walls, the cells seen
  free, the cells not seen, and its pair. Its output goes into `planner.astar`'s cost raster. It
  uses R's sensor, trigger, retry and follower, and R's clearance and carrot. It may not read the
  true map; a learner that does is not under fog. Which learner it is, and how it trains, are
  P2's to pre-register.
- **Worlds:** trained on the families' training role, picked on P1's validation worlds, never on
  a test world.
- **Arms:** `trained`; `untrained` (its initialisation, which must give R pair for pair: for a
  cost raster, R's standoff surcharge and R's constant price on every unseen cell); R; `fog`;
  `seek`.
- **The pass bar (primary): `trained` − R.** Clean reach on the seek drive at the best constant,
  1000 ticks, under R's fog, on the 32,000 test pairs. The interval is B2's three-level bootstrap
  (training seeds, then each family's worlds, then each world's pairs). It passes if the
  interval's lower end is above 0.
  - Because `untrained` gives R, a pass beats both the untrained arm and the best constant.
  - A learner that cannot start at R scores its own `untrained` as well. It passes only if both
    `trained` − R and `trained` − `untrained` have lower ends above 0.
- **Also reported, no bar:** `trained` − `fog`, per family, and what `trained` leaves under the
  1.5 m ceiling.
- **Stated in advance:** `trained` − R cannot exceed what R leaves under the route ceiling at
  1.5 m (6.1 points at `fog`'s setting).
