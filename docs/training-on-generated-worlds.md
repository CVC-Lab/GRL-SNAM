# Training on generated worlds

`grl-snam train` has trained the coefficient net on one map: one `nav_sdf.npz`, with its held-out
pairs drawn from blocks of the same map. On Austin South the held-out gain that leaves is a small
shift of the heads' mean, which a constant policy matches ([learning-validation.md](learning-validation.md)
§8–§10). A held-out pair on the training map is not a new place to drive. This page is the
plumbing for the other test: train on many generated worlds, pick on other worlds, and score on
worlds (and whole families of worlds) the run never saw.

It uses libcvc's world identity ([`docs/roadmap/WORLD_IDENTITY.md`](https://github.com/transfix/libcvc/blob/master/docs/roadmap/WORLD_IDENTITY.md)
in libcvc):

| | what it is | here |
|---|---|---|
| **spec** | the JSON that says what to build: the generator, its output version, every parameter, the seed, the inputs by content | made by a family, or read from a registry |
| **id** | the SHA-256 of the spec's canonical bytes | names a world in a split, a history, a checkpoint, an arms table |
| **digest** | a SHA-256 over the built world's layers | proves the world built here is the one named; recorded beside the id |
| **family** | a base spec, ranged parameters and a seed range; member `i` is a spec | the worlds a run draws from |
| **split** | which worlds play which role: index ranges of the family, world ids, or a sealed manifest | `--worlds SPLIT.json --role ...` |

The same id gives the same world on Linux, Windows, macOS and wasm (libcvc's WI2), so a world named
in a history is the world anyone else makes from it.

**Needs** a pycvc with the world identity: `pycvc.world_spec`, the families and splits
(`world_split_members`) and `nav_world_grid`. `grl_snam.worlds.available()` says whether this one
has them. Without them the commands below refuse, and the tests that make worlds skip.

## How a world becomes a training scene

- The world is made from its spec (`pycvc.generate_world_from_spec`); its id is checked against the
  name it was asked for, and its digest kept.
- The navigator's grid of it (`pycvc.nav_world_grid`): 2 m samples (`--world-cell-m`) over its
  terrain, with what a car cannot drive through blocked (buildings and the other meshes a
  navigator avoids, hard ground, deep water) and the edge walled.
- The SDF of that grid in the sim frame, **20 m per sim unit**: the world keeps its size in metres,
  and the robot is its real size (a 3 m radius, 18 m/s), as on Austin since §9. Nothing is rescaled
  to fit the sim.
- The working region is the grid less 50 m at each edge. A pair's start is a free sample in it; its
  goal is 300–600 m away (`--pair-m`, Austin's legs), free, and in the region. Arrival is within
  15 m (`--reach-m`).
- Each world is made once and kept by its id: in memory (`--world-keep`, 32) and on disk
  (`--world-cache`, default `$XDG_CACHE_HOME/grl-snam/worlds`; `none` turns it off). A 1 km world
  took about 3.5 s to make (generate, grid, SDF) on a busy 32-core box, and is read back from the
  cache in a fraction of that.
- A world's pairs are drawn from the seed and its id, so the same world has the same pairs in every
  split and every run.

## A family and a split

A family file (`cvc.world_family/1`), and a second family whose worlds the test holds out whole:

```json
{"format": "cvc.world_family/1",
 "generator": {"name": "generated_world", "version": 2},
 "base": {"half_m": 500, "trees": 200, "rocks": 40, "water_level_m": -4},
 "ranges": {"buildings": {"int": [80, 240]}, "amp_m": {"step": [10, 40, 5]}},
 "seeds": [1, 99999]}
```

```json
{"format": "cvc.world_family/1",
 "generator": {"name": "generated_world", "version": 2},
 "base": {"half_m": 500, "buildings": 20, "trees": 300, "rocks": 80},
 "ranges": {"amp_m": {"step": [40, 70, 10]}},
 "seeds": [1, 99999]}
```

libcvc's `cvc terrain` names them and writes the registry of the second family's worlds:

```bash
cvc terrain family city.family.json --id                    # the family's id
cvc terrain family hills.family.json --range 1..4           # "<index> <world id>" a line
cvc terrain family hills.family.json --range 1..4 --specs > worlds.jsonl
```

A split of the first family, whose test role adds four worlds of the second by id:

```json
{"format": "cvc.world_split/1", "family": "<city family id>",
 "roles": {"train": [[1, 9999]], "validation": [[10000, 10099]],
           "test": [[20000, 20007], "<hills world 1>", "<hills world 2>", "<hills world 3>",
                    "<hills world 4>"]}}
```

```bash
cvc terrain split split.json                                   # its id and each role's size
cvc terrain split split.json --family city.family.json --role test
```

GRL-SNAM reads the split with the files beside it: every `cvc.world_family/1` file there
(`--family` adds others) and `worlds.jsonl` (`--registry` names others). A world listed by id needs
its spec in a registry. It counts as a family's world when that family's member at the spec's seed
has its id, which is how the report knows the four test worlds belong to the second family. libcvc
refuses a split whose roles share a world.

## Training

```bash
grl-snam train --worlds split.json --role train --validation-role validation \
  -o run/coef_sdf.pt --steps 1500 --seed 0 --threads 4 --device cpu \
  --history run/history.jsonl --checkpoint-every 100 --val-worlds 8 --val-pairs 512
```

- Each step draws one world of the `train` role, by the run's seed. The draw uses its own generator,
  so the torch draws are the single-map trainer's. Every world the steps will draw is made before
  the first step. A row's leg (`--leg-ticks`) continues on its own world the next time that world
  is drawn.
- Held-out pairs come only from the `validation` role's worlds: `--val-worlds` of them, drawn with
  `--val-seed` (0 = all), `--val-pairs` pairs over them. `<out>.best_heldout.pt` is the checkpoint
  with the best pick (`--pick`, clean reach) on those worlds.
- The history header (`worlds`) and every checkpoint's `meta["worlds"]` record the split id, the
  family id, each role with its world ids (the training role's: the worlds its steps draw, of
  `count`), each world's family and digest, the grid's spacing, the pair distances and the arrival
  radius. Each step record names its world (`"world": "<short id>"`), and each checkpoint record has
  the validation worlds' own numbers (`per_world`).
- **Several splits** (`--worlds A.split.json --worlds B.split.json ...`, one a family) are read as
  one role (`worlds.SplitSet`): the training role is each split's in turn, `--val-worlds` is drawn
  from each split's validation role, and a world's spec comes from its own family's split. The
  history's `split` and `family` are then lists. `arms-eval --worlds` takes several the same way.
- `--train-worlds N` trains on the first `N` worlds of each split's role: a fixed pool, made once,
  that the steps draw from.
- The validation worlds drive in one batch: each world's rows sample its own field
  (`sdf_nav.StackedSDFField`) and go through the net in a call of their own (`sdf_nav.RowBlocks`),
  so each pair drives as on its world alone, bit for bit.
- `--init-bias A,B,G` starts the net's output bias there (default (1, 3, 4)); `--state-inputs`
  adds the drive's state to its inputs (progress, speed, progress rate, time on the leg:
  `sdf_nav.STATE_FEATS`). A state net drives only in torch: it has no `.cvcnav`, so `sim_world`
  cannot score it. The checkpoint's `meta["coef"]` records the layout and the start bias.
- `--val-frac` is refused with `--worlds`: these runs are held out by world, never by block.
- `SDF_NPZ` and `--worlds` are one or the other. Training on one npz is unchanged, bit for bit.

## Scoring

```bash
grl-snam arms-eval --cases worlds,objective-worlds --worlds split.json --role test \
  --data-world $AUSTIN --pairs-per-world 64 \
  --arm trained=run/coef_sdf.best_heldout.pt --arm untrained=run/coef_sdf.step000000.pt \
  --arm constant=const:hist=run/history.jsonl --label seed0 --out run/worlds.arms.json
```

- `worlds`: the seek drive, per pair: reach, clean reach, penetration, the gap left, the closest
  clearance, the arrivers' time. `objective-worlds`: the trainer's objective per pair.
- Every arm drives the same pairs. A unit is `<short world id>:<k>`, and the case records each
  world's id, family, kind and digest, and whether its pairs were drawn or came from a manifest.
- `--data-world` adds a data world: a city bundle on this machine (Austin South:
  `AUSTIN=<prefix>/share/cvc-scenes/austin_south` after `cvcpkg install cy-pca/scene-austin-south`),
  scored on its `nav_sdf.npz` and named by its bundle's content hash (libcvc's `city_bundle_hash`). It is for a real-world test, and is never a training world: `train` refuses
  one.
- A sealed test set (a role written `"sealed:<digest>"`, or `--sealed DIGEST`) is opened from its
  sealed store, once per campaign (`--sealed-store DIR --campaign NAME`; libcvc logs every open and
  refuses a second without `--again`). A manifest entry may carry its own pairs
  (`payload.pairs`, `[sx, sy, gx, gy]` in metres).
- `--max-worlds` scores a sample of a large role; the intervals below are only as wide as the
  worlds scored allow.

## The report

```bash
grl-snam learn-report run/history.jsonl --arms run/worlds.arms.json --json run/report.json
grl-snam learn-report seed*/history.jsonl --arms seed0.arms.json ... --by-world
```

On a world case every interval resamples worlds, then pairs within them (and the runs, with one
table per run). Pairs on one world are not independent draws of the task, so an interval over
pairs alone is as narrow as if every world were the same. With one world it is the plain bootstrap,
draw for draw. Each claim's evidence breaks the difference down per family (with its own nested
interval) and per world. The text lists each family and each world in no family (a data world);
`--by-world` lists every world.

## Run collections: the episodes in libcvc's reader

libcvc's run-collection reader (libcvc `docs/NAV_LAB.md`, Run collections) opens many episodes and
trainings as one table, each episode keyed by the world it ran on, with the world's parameters as
columns (`world.amp_m`, `world.buildings`, ...). Its scrubber replays an episode from its run log.
`experiments/learning_proof/b2_family_training.py` writes both formats, from the same drive that
scores:

- **`score --run-log DIR`** also writes a `cvc.nav.run_log/v1` (`DIR/<short id>.cvcrun`) for each
  world of a log sample.
  - The sample: `--log-worlds` of each family's worlds of the role (default 4), drawn with
    `--log-seed` (`worlds.sample_worlds`, in the role's order).
  - Each log has the first `--log-pairs` pairs (default 16) as agents, and the arms
    `--log-arm` names, side by side. The default is the best constant, and seed 0's pick and
    own-mean constant of each net.
  - Every tick holds each agent's pose in metres, its goal, arrival, its footprint, and the
    drive's telemetry: the coefficients it drove with (`tel.alpha`, `tel.beta`, `tel.gamma`),
    its clearance (`tel.clear_m`) and whether it was past the penetration threshold
    (`tel.pen`).
  - The header names the world as libcvc's generated-world node does: `world.id`,
    `world.spec`, `world.digest`, with its family, member, split and role. The seed is the pair
    seed, exact.
  - The log is recorded from the scoring drive itself (`sdf_eval.seek_drive`'s `on_tick`), so
    its outcomes are the scores'. `--only-logged` scores only the sample's worlds, and `--check
    DIR` stops unless every number is the same bits as the chunks in `DIR`.
- **`runs-index --out DIR`** writes the collection:
  - `DIR/index.jsonl` (`cvc.nav.runs/1`) has a training per run, its history copied to
    `DIR/trainings/`, and an episode per scorer, world, pair and arm of the score chunks. Each
    episode has its metrics, the world's id, family, member and role, the arm's net, kind,
    training and checkpoint, and, where a run log holds it, the log and its arm and agent.
  - The pairing keys are the world, the pair seed, the pair and the scorer, so a contrast pairs
    a net with the constant on the same pairs of one scorer.
  - The family files are copied to `DIR/families/`, so the reader resolves every world id to its
    spec.
  - `--all` lists every scored world; without it, the logged worlds only. `--arm` patterns pick
    the arms (default: the best constant, each net's picks and own-mean constants).

```bash
X=experiments/learning_proof/b2_family_training.py
python $X score $SPLITS --scorer seek --chunk 0 --chunks 1 --cache $CACHE --arm ... \
  --run-log col/logs --only-logged --check score/seek --out col/score/seek/0.npz
python $X runs-index $SPLITS --seek score/seek --native score/native --logs col/logs --runs runs \
  --out col
cvc nav runs ls col          # libcvc's CLI; pycvc.nav_runs_episodes(["col"], "...") in Python
```

The run log reader is in every pycvc since the run log (4.0.15 included), and the tests read the
logs back with it. The collection reader (`pycvc.nav_runs_*`, `cvc nav runs`) is libcvc's RC1. No
release carries it yet, so `tests/test_nav_runs.py` checks the index with it only when the pycvc
has it, and skips that part otherwise.

## The scrub pages

A generated world's record in a deploy keeps its id and digest (the generated_world node publishes
`world.id` and `world.digest`). The Scrub window shows both, short, and the world check compares
digests: the same digest is the same world, and a navigator's grid that differs is only another
build's rasterization of it. When the digests differ, or a report from before them has none, the
check compares field by field as before and says what differs.

## Not here yet

This is the plumbing. The headroom per family is measured: on five families (in
`experiments/families/`) the best fixed constant is the same for all of them, and a constant per
family adds nothing over it ([learning-validation.md](learning-validation.md) §12). The power on
Austin is §11. Multi-world training against that constant, with a net that reads the drive's
state, is §13 (B2). What a planner adds on B2's test pairs, and the bar a learned one would have to
pass, is [planner-on-generated-worlds.md](planner-on-generated-worlds.md).
