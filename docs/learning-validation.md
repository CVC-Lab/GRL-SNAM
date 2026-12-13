# Does base GRL-SNAM's policy learn? The learning check for `coef_sdf`, and E1 (planted dissipation)

Measured 2026-11-13 on `feat/learning-proof-base` (off `main` at dbf1603). Every number below has
its file in [`learning-validation/`](learning-validation/) and its command in §7.

**§8 (2026-11-14) finds why the retrain diverged, fixes it, and runs the measure again.** §§0–7
describe the trainer before that fix.

**§9 (2026-11-14) finds that the sim was not in world units on Austin (a 270 m/s robot), simulates
it at its real size with an objective that is the task, and runs the measure again.** The held-out
task curve now rises on every seed, by less than the test pairs can resolve.

**§10 recentres the objective's reg term on constants chosen on training pairs (`--reg-centre`).**
Held-out reach rises by 4 or 12 points, every seed. On Austin that is the centre's gain; on
held-out city scenes the undamped-centre net beats every constant, its centre included.

**§11 (2026-12-08, B1) scores the same checkpoints on 8,192 fresh Austin test pairs.** #182's
seek-drive gain is +0.24 points [−0.07, +0.55]: a third of the 1024-pair estimate, and still
not separable from zero. The five seeds gain on the same pairs, so resolving it takes more pairs,
not more seeds. On `sim_world` the same nets gain +1.76 [+1.07, +2.42]*, and +0.97* over a
constant at their own mean.

**Training on generated worlds** ([training-on-generated-worlds.md](training-on-generated-worlds.md)):
`grl-snam train --worlds SPLIT.json` trains on libcvc's generated worlds named by id and picks on
other worlds; `arms-eval --cases worlds` and `learn-report` score and report held out by world and
by family, with Austin as a data world. That page has the commands.

**§12 (2026-12-08), B0: no headroom per world family.** On five kinds of generated world (open
country, lakes, a town, a city, a shore), every family's best constant is the same,
(1, 0.375, 0.0001). A constant chosen per family adds −0.1 [−1.3, +0.2] points over it on
held-out worlds. A coefficient net that learns which kind of world it is in can at best match
that constant on the seek drive; the claim that the net learns has to move to another part.

**§13 (2026-12-10), B2: the first training on the world families, a null.** Nets that read their
clearance and their progress through the leg, trained on the five families from the best constant,
do not beat it on 500 test worlds: the pick − the constant is +0.11 points [−0.23, +0.45]. Every
run's pick is step 0. What training makes loses 12–17 points, because the objective's short
windows pay for a stiffer spring and late damping that the 60 s drive does not want. On
`sim_world` and on Austin it is the same. Of the pairs the constant misses, most with a route
need a planner; the escape comes second, and first in the city.

**The planner (2026-12-11, P0: [planner-on-generated-worlds.md](planner-on-generated-worlds.md)).**
On B2's test pairs, A* with a 12 m standoff, followed at the best constant, reaches 91.8% (the
constant alone 66.0%), and only 93.3% of the pairs have a route at all. A learned planner has at
most 1.5 points left there with the map known; that page has the bar it would have to pass.

**§14 (2026-12-11), B3: a net trained on the whole leg beats the best constant.** The same nets and
worlds as B2, trained on an objective scored over each pair's whole 60 s drive (a clean arrival, or
the distance left), followed by evolution strategies, since the gradient through a whole leg is
chaotic. The state net's pick beats the best constant by +5.62 points [+5.07, +6.18] on the 500
test worlds (every seed, every family) and by +5.09 [+4.11, +6.07] on Austin. A constant at its own
mean loses to the best, so the gain is in how it changes its coefficients within a leg: a softer
pull while it makes progress, a harder pull and a weaker barrier when it stalls. The 5-input net
gains +2.2. The objective was the lever.

## 0. The answer

**A null, and on held-out scenes a negative.**

- **The published policy is an untrained net.** `grl-snam-weights`' `coef_sdf.pt` is
  `grl-snam train` at seed 0 for 200 steps on the CPU, reproduced here bit for bit. On every
  scorer it is indistinguishable from its own step-0 net and from a constant net, for example
  Austin reach −0.2 points [−0.5, +0.2] against untrained.
- **The retrain does not descend its own loss.** Five seeds of 4000 steps each:
  - every optimizer step clipped (the pre-clip gradient norm runs from 7 to 7·10¹³);
  - three seeds end with a higher training loss than they started with;
  - on held-out pairs, the held-out picks' training loss is *higher* than the untrained net's:
    +0.75 [+0.25, +1.35].
- **The task-metric gains on Austin are a mean shift, not learning.**
  - The held-out picks reach more held-out Austin pairs than the untrained net:
    +0.8 points [+0.2, +1.6] on the policy's own plant, and +2.2 [+0.9, +3.8] on libcvc's
    navigator (`sim_world`).
  - They pay with clearance: −1.8 m [−2.6, −0.9].
  - A constant net at each pick's own mean coefficients does just as well: −0.3 [−0.8, +0.2] and
    +0.0 [−0.9, +0.9]. Training moved the mean of α (the wall barrier's gain) down. It did not
    learn to use what the net sees.
- **On held-out scenes it is worse.** On eight procedural city scenes the picks reach fewer goals
  than the untrained net, −2.7 points [−5.5, −0.2]. libcvc's `sim_world` gives the same reach set
  as the torch drive.
- **E1 stops at its ceiling.** The best scalar damping per region, fitted straight to the
  generator's windows through the trainer's own surrogate, is 93–97% below the planted
  `γ/M_o`. Pinning the true γ makes that fit's loss 4.9–11× worse. The surrogate cannot see the
  planted latent, so no net trained through it can.
- **The one learner here that beats a constant is coef-train's bicycle path** (§3.8), a different
  trainer.
  - On held-out draws of its own training city it penetrates less than a constant at its own mean
    coefficients: −0.40 [−0.86, −0.03] (blind) and −0.46 [−0.91, −0.11] (μ).
  - Its reach gain over the untrained seed (+3.2) is the mean's.

Do not republish `grl-snam-weights` on these runs: no arm is better than what ships, and what ships
is the untrained net.

## 1. What was asked

The question (2026-11-10): do the learners learn, or accumulate noise? "Proved" means three
things on held-out data, each against an untrained (seed-init) arm and a constant arm:

1. the per-term losses;
2. the task metric, with paired-seed confidence intervals;
3. the recovery error of a planted latent.

A checkpoint is never selected on training loss alone.

This note runs that check on base GRL-SNAM's public policy, the self-supervised SDF `CoefMLP`
behind `grl-snam-weights`' `coef_sdf.pt` (`grl-snam train`, `grl_snam/tools/train.py`), which the
GRL-SNAM demos drive. E1 plants a latent (a damping that changes with position) in the stagewise
generator and asks whether `train_coef_energy` recovers it.

## 2. What was run

### 2.1 Code and machine

- **Code** (this branch):
  - `grl-snam train` gains #165's learning instruments: `--history`, `--checkpoint-every`, and the
    held-out split `--val-frac`, which keeps `<out>.best_heldout.pt`.
  - `grl_snam/tools/sdf_eval.py`: the held-out split, held-out pairs, the objective's terms and
    the seek drive.
  - E1's generator flag, the checkpoint logging and `train_coef_energy --planted`.
  - The scripts in `experiments/learning_proof/`.
- **Machine:** one Linux workstation (32 cores, GTX 1650).
  - **Training ran on the CPU, one thread per seed, by measurement.** A step costs 75 ms on one
    core and 176 ms on the GTX 1650. A batch of 128 through a 28-step rollout is launch-bound on
    the GPU.
  - The published weights were trained on the CPU too. A CUDA run of the same seed gives
    different weights (max |Δw| 0.013), so only the CPU reproduces them.
- **Python:** torch 2.13 (cu130) for training. The `grl-snam-cp312` cvcpkg closure (torch 2.8
  CPU, pycvc 3.7.13+cvc.2) for the native scorers.
- **Scene:** the `austin_south` SDF (`cy-pca/scene-austin-south`, `nav_sdf.npz`: 1024², ±1500 m,
  1 normalized unit = 300 m).

### 2.2 Provenance: the published policy is a 200-step CPU run

`train_sdf(nav_sdf.npz, steps=200, seed=0, device="cpu")` writes a state dict equal, tensor for
tensor, to the published `coef_sdf.pt` (sha256 `afb691c1…`).

- With `--history` and `--checkpoint-every` on, the weights are the same again: the instruments
  observe and do not change the run.
- At step 200 its coefficients on Austin are (α, β, γ) = (1.08, 3.06, 3.97), against
  (1.01–1.09, 2.93–3.17, 3.89–4.09) for the five seeds' untrained nets.

### 2.3 The retrain

- **Recipe:** `grl-snam train`'s own (batch 128, lr 3·10⁻⁴, horizon 28, `nsub` 1, goals 1–2
  units away). Loss = goal + 3·col + 0.1·reg, unchanged.
- **Seeds:** 0–4.
- **Budget: 4000 steps.** That is 20× the published 200, and 2.7× the CLI default of 1500.
  - It costs ~7.5 min a seed on one core (112 ms a step with the instruments).
  - With a checkpoint every 100 steps (41 in all), the held-out curve shows any plateau or
    divergence well past the default.
  - The held-out pick covers the case where later is worse.
  - Seen afterwards: the curves stop trending by ~1000 steps and wander from there (§3.1). A
    longer budget would not change the verdict while every step clips (§3.2).
- **Held-out split** (`--val-frac 0.25 --val-seed 0`):
  - 16 of 64 blocks of 375 m are held out: blocks 0, 2, 4, 9, 14, 16, 26, 30, 31, 37, 38, 41, 46,
    47, 54 and 61.
  - That is 109,868 of the 399,238 free start points. Training starts only outside them.
  - Each checkpoint scores 512 fixed pairs started inside them (`--val-pairs 512`, seed 0): the
    objective's terms, and the seek drive (200 ticks, arrival within 15 m).
  - The pick is the checkpoint with the highest held-out reach, step 0 included.

### 2.4 Arms

| arm | what | per seed |
|---|---|---|
| `published` | `grl-snam-weights` `coef_sdf.pt` | — |
| `trained` | the held-out pick `coef_sdf.best_heldout.pt`: steps 2100, 0, 1000, 3900, 3700 | yes |
| `untrained` | the run's step 0, `coef_sdf.step000000.pt` | yes |
| `final` | the run's step 4000, no pick (what the pick bought) | yes |
| `constant` | output layer zeroed, each coefficient the published policy's mean on the Austin test drive: (1.080, 3.058, 3.974) | — |
| `constant_trained` | the same, at each pick's own mean on that drive | yes |

Seed 1's pick is step 0: no checkpoint beat its untrained net on the pick pairs, so its trained
arm *is* its untrained arm.

### 2.5 Scorers and statistics

- **Austin, seek drive** (`sdf_eval.seek_drive`):
  - 1024 test pairs started in the held-out blocks, drawn with seed 777, so the pick's pairs are
    not reused.
  - The point plant the policy trained on, at its inference settings (`nsub` 3).
  - The deployed navigator's carrot, without its wall-follow escape: this scores the policy, not
    the escape machinery.
  - 200 ticks; arrival within 15 m; penetration = clearance below −0.5 rr.
- **Austin, `sim_world`:** the same 1024 pairs as agents of one libcvc `sim_world` per arm.
  - It drives each arm's exported `.cvcnav` on nav's kinematic bicycle, with the map known.
  - This is the deployed navigator (carrot FSM, wall-follow escape, park at arrival), as
    `grl-snam capture --plant kinematic` drives it. 600 ticks.
- **City:** `scorecard_eval`'s corpus, eight procedural city scenes (seeds 0–7) × 64 agents.
  - The vectorized Swarm, and the same scenes on libcvc's `sim_world`
    (`nav_native.sim_world_from_swarm`).
  - Geometry the policy never saw, in another frame. One unit is one agent.
- **Statistics:** each comparison is paired by unit.
  - The 95% CI is a two-level percentile bootstrap (10,000 draws), resampling the training seeds
    and the units, so it carries training-seed variance.
  - Path length and time to goal are compared only on units both arms reached.
  - `*` marks a CI that excludes 0.

## 3. Results

### 3.1 What training moved: the held-out curves

![learning curves](learning-validation/curves.png)

| seed | pick | train loss, first → last 100 steps | held-out loss, step 0 → pick → 4000 | held-out reach %, step 0 → pick → 4000 | held-out end gap m, step 0 → pick → 4000 | α, step 0 → pick | trunk ‖Δθ‖/‖θ‖ at 4000 |
|---|---|---|---|---|---|---|---|
| 0 | 2100 | 3.79 → 3.57 | 3.12 → 3.45 → 2.95 | 6.1 → 8.0 → 6.2 | 224 → 207 → 222 | 1.02 → 0.85 | 0.160 |
| 1 | 0 | 3.71 → 3.53 | 3.13 → 3.13 → 2.92 | 5.7 → 5.7 → 5.7 | 230 → 230 → 237 | 1.04 → 1.04 | 0.114 |
| 2 | 1000 | 3.74 → 4.25 | 3.10 → 4.01 → 3.66 | 6.1 → 7.8 → 6.8 | 226 → 202 → 213 | 1.10 → 0.85 | 0.163 |
| 3 | 3900 | 3.82 → 5.68 | 3.23 → 5.14 → 4.96 | 5.9 → 8.2 → 7.6 | 226 → 199 → 202 | 1.08 → 0.63 | 0.224 |
| 4 | 3700 | 3.53 → 4.56 | 2.91 → 3.69 → 3.98 | 6.1 → 6.8 → 6.8 | 231 → 213 → 211 | 1.03 → 0.69 | 0.206 |

- **No seed improves the held-out objective and the held-out task together.**
  - Seeds 0 and 1 end with a lower held-out loss and the same reach.
  - Seeds 2–4 gain reach and end gap as their held-out (and training) loss climbs. The goal term
    falls, the collision term rises more.
  - The pick on reach chooses checkpoints whose held-out loss is above step 0's.
- **The seeds go different ways.** α rises for seed 1 and falls to 0.63 for seed 3. The weights
  keep moving (trunk ‖Δθ‖/‖θ‖ 0.11–0.22).
- **The held-out terms sit below the training ones** (goal 0.95 against 1.15 at step 0). Held-out
  goals are in free space, while training goals may fall inside buildings. There is no overfitting
  gap to read: nothing was fitted that generalizes.

Per-seed tables every 100 steps: `learning_curves.py` (§7); all numbers in `curves.json`.

### 3.2 The gradient: every step clips

On all five seeds, 100% of the optimizer steps had a pre-clip gradient norm above the clip (5.0).

- Over seed 0's 4000 steps: min 14, median 6.5·10⁴, 90th percentile 1.4·10⁷, max 2.0·10¹².
- Over all five seeds: min 7, max 7·10¹³; the per-seed medians run from 4.3·10⁴ to 3.4·10⁵.
- Adam therefore follows the direction of whichever samples explode on a step, not the batch's
  objective. That fits training that does not lower its own loss.
- **The likely source is the IPC barrier.** `sdf_nav._ipc_dbdd` grows as `d_hat²/d` as clearance
  `d → 0`. The training rollout is `nsub = 1`, so an agent can step to the wall in one step
  (`vmax·dt` = 0.054 units, against rr = 0.01).

This is the first thing to fix before another retrain (§5). §8.1 finds the source: the barrier
is half of it, and clamping it does not help.

### 3.3 Held-out per-term losses against untrained and constant

The training objective's terms per test pair (`objective.json`):

| term | published | trained | untrained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| loss | 3.053 | 3.874 | 3.125 | 3.681 | 3.083 | 3.568 |
| goal | 0.973 | 0.896 | 0.958 | 0.927 | 0.963 | 0.908 |
| col | 0.693 | 0.977 | 0.721 | 0.904 | 0.706 | 0.881 |
| reg | 0.016 | 0.466 | 0.029 | 0.403 | 0.010 | 0.188 |

| term | trained − untrained | trained − constant | trained − published | trained − constant_trained | final − untrained | published − untrained |
|---|---|---|---|---|---|---|
| loss | +0.749 [+0.253, +1.346]* | +0.791 [+0.283, +1.454]* | +0.821 [+0.310, +1.488]* | +0.306 [+0.004, +0.771]* | +0.556 [−0.035, +1.180] | −0.072 [−0.163, +0.028] |
| goal | −0.062 [−0.103, −0.024]* | −0.067 [−0.119, −0.021]* | −0.077 [−0.130, −0.030]* | −0.012 [−0.034, +0.005] | −0.031 [−0.087, +0.026] | +0.015 [−0.006, +0.033] |
| col | +0.256 [+0.091, +0.448]* | +0.271 [+0.101, +0.487]* | +0.284 [+0.114, +0.501]* | +0.096 [+0.001, +0.243]* | +0.183 [−0.022, +0.395] | −0.029 [−0.063, +0.011] |
| reg | +0.437 [+0.043, +1.038]* | +0.455 [+0.046, +1.076]* | +0.449 [+0.040, +1.070]* | +0.278 [+0.018, +0.743]* | +0.373 [+0.093, +0.812]* | −0.013 [−0.033, +0.005] |

**Criterion 1 fails.** On held-out pairs, the trained arm's own objective is worse than
untrained, constant and published. Its goal-term gain (−0.06) is a constant's (−0.01 against
`constant_trained`).

### 3.4 The task metric on Austin's held-out pairs (the policy's plant)

`arms.json`, scorer `austin` (1024 pairs):

| metric | published | trained | untrained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| reach % | 6.2 [4.8, 7.7] | 7.2 [5.6, 8.9] | 6.4 [5.0, 8.0] | 6.8 [5.2, 8.5] | 6.2 [4.8, 7.8] | 7.5 [5.8, 9.3] |
| penetration ticks | 0.00 | 0.05 [0.00, 0.19] | 0.00 | 0.04 [0.00, 0.22] | 0.00 | 0.00 |
| min clearance m | 11.29 | 9.24 | 11.06 | 10.01 | 11.23 | 9.39 |
| end gap m | 227.0 | 212.1 | 224.7 | 217.2 | 228.3 | 211.3 |

| metric | trained − untrained | trained − constant | trained − published | trained − constant_trained | final − untrained | published − untrained |
|---|---|---|---|---|---|---|
| reach (points) | +0.8 [+0.2, +1.6]* | +1.0 [+0.3, +1.8]* | +1.0 [+0.3, +1.8]* | −0.3 [−0.8, +0.2] | +0.4 [−0.4, +1.3] | −0.2 [−0.5, +0.2] |
| penetration ticks | +0.05 [+0.00, +0.19]* | +0.05 [+0.00, +0.19]* | +0.05 [+0.00, +0.19]* | +0.04 [+0.00, +0.19] | +0.04 [+0.00, +0.22] | 0.00 |
| path m (both arrived) | −3.6 [−7.1, −0.9]* | −4.0 [−7.1, −1.5]* | −3.7 [−7.0, −1.1]* | +1.0 [−1.7, +4.0] | −3.8 [−7.5, −0.7]* | −0.2 [−2.0, +1.4] |
| min clearance m | −1.82 [−2.64, −0.87]* | −1.98 [−2.92, −0.95]* | −2.05 [−2.98, −1.01]* | −0.14 [−0.31, −0.04]* | −1.06 [−2.29, +0.22] | +0.23 [−0.10, +0.50] |
| time to goal s (both arrived) | −0.39 [−0.81, −0.04]* | −0.40 [−0.95, +0.10] | −0.32 [−0.88, +0.18] | +0.06 [−0.08, +0.19] | −0.16 [−0.62, +0.22] | −0.07 [−0.28, +0.10] |
| end gap m | −12.7 [−19.9, −5.6]* | −16.2 [−25.1, −7.8]* | −14.9 [−23.8, −5.9]* | +0.8 [−3.4, +5.5] | −7.6 [−16.7, +1.4] | +2.2 [−1.5, +5.7] |

Per-seed trained − untrained reach: +0.6, 0.0, +1.1, +1.6, +0.7 points.

- **The picks reach more pairs and arrive sooner, by trading clearance.** The barrier is weaker,
  so agents pass closer to buildings and through gaps. Penetration appears where there was none.
- **A constant at the pick's own mean does all of it.** Every task metric against
  `constant_trained` is within its CI of 0, except clearance, where the trained net is 0.14 m
  closer still.
- **Reach is low for every arm** (6–8% within 15 m in 200 ticks). Most 300–600 m pairs have a
  building between start and goal, and a reactive policy without the escape stalls there.

### 3.5 Austin on libcvc's navigator (`sim_world`, kinematic bicycle, 600 ticks)

`arms_austin_native.json`, the same 1024 pairs, every arm's `.cvcnav` driven by the deployed
navigator:

| metric | published | trained | untrained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| reach % | 12.0 [10.1, 14.1] | 14.2 [11.9, 16.6] | 12.0 [10.0, 14.0] | 13.8 [11.6, 16.2] | 11.7 [9.8, 13.7] | 14.2 [11.8, 16.5] |
| min clearance m | 9.40 | 7.70 | 9.23 | 8.13 | 9.34 | 8.16 |

| metric | trained − untrained | trained − constant | trained − published | trained − constant_trained | final − untrained | published − untrained |
|---|---|---|---|---|---|---|
| reach (points) | +2.2 [+0.9, +3.8]* | +2.5 [+0.9, +4.1]* | +2.2 [+0.7, +3.8]* | +0.0 [−0.9, +0.9] | +1.9 [+0.3, +3.5]* | +0.0 [−0.9, +1.0] |
| penetration ticks | +0.00 [−0.01, +0.02] | +0.01 [+0.00, +0.02]* | +0.01 [−0.00, +0.02] | −0.00 [−0.02, +0.01] | −0.00 [−0.01, +0.01] | −0.00 [−0.02, +0.00] |
| min clearance m | −1.53 [−2.42, −0.65]* | −1.64 [−2.64, −0.73]* | −1.71 [−2.72, −0.79]* | −0.46 [−1.12, +0.05] | −1.10 [−2.20, −0.01]* | +0.17 [−0.16, +0.49] |
| time to goal s (both arrived) | −0.90 [−2.02, −0.03]* | −1.10 [−2.44, +0.11] | −1.23 [−2.45, −0.12]* | +0.52 [−0.12, +1.24] | −0.58 [−1.80, +0.56] | +0.17 [−0.54, +0.92] |
| end gap m | −11.7 [−27.3, +0.6] | −11.9 [−27.7, +1.6] | −1.4 [−15.2, +14.6] | +0.1 [−14.9, +16.1] | −20.6 [−39.3, −4.9]* | −10.3 [−27.9, +3.4] |

- **The deployed navigator doubles everyone's reach** (12–14% against 6–7%): the escape and 600
  ticks do that.
- **The verdict is unchanged.** Trained beats untrained, constant and published, and ties a
  constant at its own mean exactly.
- Path length is left out of the table: `sim_world`'s collector counts the whole run, not
  start-to-arrival. It is in the JSON.

### 3.6 Held-out scenes: the procedural city

`arms.json`, scorers `city` (torch Swarm) and `native` (`sim_world`); 8 scenes × 64 agents:

| metric | published | trained | untrained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| reach % | 86.9 [84.0, 89.6] | 84.5 [81.2, 87.7] | 87.2 [84.3, 89.9] | 83.2 [78.2, 87.3] | 86.9 [84.0, 89.6] | 86.4 [83.6, 89.1] |
| min clearance m | 7.82 | 7.69 | 7.80 | 7.70 | 7.81 | 7.73 |
| time to goal s | 9.29 | 8.91 | 9.33 | 8.89 | 9.30 | 9.17 |

| metric (torch) | trained − untrained | trained − constant | trained − published | trained − constant_trained | final − untrained | published − untrained |
|---|---|---|---|---|---|---|
| reach (points) | −2.7 [−5.5, −0.2]* | −2.4 [−5.0, −0.1]* | −2.4 [−5.0, +0.0] | −2.0 [−4.5, +0.1] | −4.0 [−8.8, −0.4]* | −0.3 [−1.6, +1.0] |
| min clearance m | −0.11 [−0.16, −0.05]* | −0.12 [−0.17, −0.06]* | −0.13 [−0.18, −0.07]* | −0.04 [−0.07, −0.02]* | −0.10 [−0.17, −0.02]* | +0.02 [+0.01, +0.04]* |
| time to goal s (both arrived) | −0.18 [−0.32, −0.06]* | −0.18 [−0.35, −0.03]* | −0.19 [−0.36, −0.05]* | −0.05 [−0.11, −0.01]* | −0.06 [−0.22, +0.10] | +0.03 [−0.06, +0.10] |
| end gap m | +46.8 [+1.1, +106.2]* | +68.0 [+3.3, +137.7]* | +66.5 [+1.7, +136.5]* | +4.7 [−0.9, +11.9] | +35.1 [+5.3, +67.6]* | −19.7 [−61.5, +2.4] |

Per-seed trained − untrained reach: −4.7, 0.0, 0.0, −5.9, −2.9 points.

- **On held-out geometry the picks are worse.** They arrive a little sooner when they arrive, and
  fail more often. The failures end far away (end gap +47 m).
- **libcvc's `sim_world` gives the same reach set and arrival times** for every arm (its parity
  contract with the Swarm). Its reach rows are identical to these; clearance differs by its own
  definition (`native` in `arms.json`).
- **`scorecard_eval`'s own rows agree** (`scorecard/*.json`, its CLI on each checkpoint):

| arm | arrival | path ratio | penetration % | mean time to goal s |
|---|---|---|---|---|
| published | 0.869 | 1.075 | 0 | 9.29 |
| constant | 0.869 | 1.064 | 0 | 9.30 |
| trained, seeds 0–4 | 0.820, 0.865, 0.869, 0.824, 0.846 | 1.061, 1.070, 1.076, 1.082, 1.043 | 0 | 8.72, 9.26, 9.09, 8.42, 9.03 |
| untrained, seeds 0–4 | 0.867, 0.865, 0.869, 0.883, 0.875 | 1.076, 1.070, 1.067, 1.065, 1.060 | 0 | 9.28, 9.26, 9.25, 9.35, 9.49 |

### 3.7 The heads across scenes

Each head's mean, the spread (standard deviation) of its per-scene means across scenes (Austin: 16
held-out blocks; city: 8 scenes), and the mean within-scene spread. For seeded arms these are
means over the seeds:

| arm | α mean / across / within (Austin) | β (Austin) | γ (Austin) | α (city) | β (city) | γ (city) |
|---|---|---|---|---|---|---|
| published | 1.080 / 0.008 / 0.017 | 3.058 / 0.029 / 0.057 | 3.974 / 0.013 / 0.026 | 1.095 / 0.001 / 0.012 | 3.021 / 0.007 / 0.062 | 4.001 / 0.003 / 0.027 |
| trained | 0.899 / 0.027 / 0.067 | 3.246 / 0.035 / 0.089 | 3.900 / 0.018 / 0.044 | 0.806 / 0.009 / 0.081 | 3.346 / 0.013 / 0.107 | 3.851 / 0.007 / 0.064 |
| untrained | 1.054 / 0.007 / 0.015 | 3.055 / 0.012 / 0.027 | 3.962 / 0.006 / 0.014 | 1.055 / 0.002 / 0.019 | 3.070 / 0.004 / 0.031 | 3.968 / 0.003 / 0.027 |
| final | 0.921 / 0.026 / 0.065 | 3.048 / 0.046 / 0.111 | 3.950 / 0.014 / 0.033 | 0.838 / 0.009 / 0.086 | 3.098 / 0.015 / 0.140 | 3.916 / 0.005 / 0.055 |

(Austin: the per-pair means over the seek drive. City: at each agent's start. The constant arms
have zero spread by construction.)

- **Training widens the heads about 4×.** The net starts to vary α with what it sees.
- **That variation buys nothing.** The trained arm ties or trails `constant_trained` on every
  task metric (§3.4–3.6), and on held-out loss it is worse (+0.31, §3.3).
- **The mean moves much more than the spread.** α's mean falls by 0.16 on Austin and 0.25 on the
  city, 6× and 28× its spread across scenes. That shift is what the gains come from.

### 3.8 coef-train's bicycle path (`coef_eval --compare-mu`)

`coef_eval` fine-tunes a different trainer (`coef_train.train_bicycle`): the kinematic bicycle on
the procedural city with an ice band, with a margin-shortfall loss normalized to O(1), w_coll 3,
for 120 steps. It scores against the untrained seed net.

`coef_eval --compare-mu --seeds 5` (`coef_eval_compare_mu.txt`, one draw of 192 agents):

| arm | reach | penetration | clearance | raw penetration per seed |
|---|---|---|---|---|
| seed (untrained) | 15.1% | 0.54 | 0.335 | |
| blind (5-feature) | 16.5% | 0.22 | 0.581 | 0.0, 0.53, 0.03, 0.0, 0.56 |
| mu-ahead (6-feature) | 16.0% | 0.11 | 0.590 | 0.0, 0.08, 0.46, 0.03, 0.0 |

`experiments/learning_proof/coef_eval_paired.py` (`coef_eval_paired.json`) trains the same arms
over the same 5 seeds, then scores each agent on three draws (192 agents each, seeds 4242–4244).
It adds a constant net at each trained net's own mean coefficients on that drive:

| arm | reach | penetration | clearance | mean (α, β, γ) over the 5 seeds' drives |
|---|---|---|---|---|
| seed (untrained) | 16.5% | 1.04 | 0.338 | (0.99, 3.05, 4.07) |
| blind (5-feature) | 19.7% | 0.49 | 0.571 | α 65–78, β 0.46–13.8, γ 0.024–0.071 |
| its constant_trained | 19.3% | 0.88 | 0.374 | |
| mu-ahead (6-feature) | 19.1% | 0.37 | 0.578 | α 70–88, β 0.45–1.96, γ 0.021–0.051 |
| its constant_trained | 19.0% | 0.84 | 0.376 | |

| arm | metric | trained − seed | trained − constant_trained |
|---|---|---|---|
| blind | reach (points) | +3.2 [+1.4, +5.0]* | +0.4 [−0.7, +1.4] |
| blind | penetration | −0.55 [−1.12, −0.03]* | −0.40 [−0.86, −0.03]* |
| blind | clearance | +0.23 [+0.07, +0.40]* | +0.20 [+0.03, +0.36]* |
| mu-ahead | reach (points) | +2.6 [+0.2, +4.8]* | +0.1 [−1.7, +1.5] |
| mu-ahead | penetration | −0.66 [−1.21, −0.19]* | −0.46 [−0.91, −0.11]* |
| mu-ahead | clearance | +0.24 [+0.10, +0.40]* | +0.20 [+0.06, +0.36]* |

- **This trainer learns something a constant does not**, on held-out draws of the world it trained
  on.
  - It moves the coefficients far from the bias regime: a strong barrier, almost no damping.
  - Its reach gain is the mean's: it ties a constant at its own mean.
  - Its safety gain is not: it penetrates less and keeps more clearance than that constant.
- **The μ feature is a wash, as `coef_eval` says.**
- **What it is not:**
  - It is not `coef_sdf`'s trainer, and not a held-out-scene result: the draws are new, the city
    is the one it trained on.
  - Penetration stays bimodal across seeds (raw column above).

### 3.9 Verdict

| criterion | result |
|---|---|
| 1. held-out per-term losses vs untrained and constant | **fails**: the picks' held-out objective is worse than untrained, constant and published (§3.3) |
| 2. task metric, paired-seed CIs | **null**: on Austin the picks beat untrained/constant/published only as a constant at their own mean does (§3.4, §3.5); on held-out city scenes they are worse (§3.6). (coef-train's bicycle path does beat a constant on safety, on its own city: §3.8) |
| 3. planted latent | **not reached**: E1 stops at the ceiling (§4) |
| selection never on training loss | held, and it mattered: the held-out pick chose checkpoints with a higher held-out loss than step 0, and step 0 on one seed |

## 4. E1, planted dissipation

### 4.1 The exercise

- **Generator** (`scripts/spline_stagewise6.py`):
  - `HyperelasticRingSystem(gamma_o_regions=[(x_lo, x_hi, γ), …])` looks the translational
    damping up at the ring centre's x.
  - The contact friction, a hard-coded 0.1, is now `fric_mu` (default 0.1). The dataset's Case-2
    perturbation already set `fric_mu` and logged it, but the step never read it; now it does.
- **Logging:** `make_checkpoint` (`scripts/stagewise_dataset.py`) logs `gamma_o_true`, the γ the
  step integrated with.
- **Data** (`experiments/learning_proof/e1_generate.py`): two datasets on the same 40 obstacle
  fields (Case 1, seeds 20261113+i), with `fric_mu = 0`.
  - `planted`: γ = 2.5 for x < 4.5 and 6.0 beyond. Truth γ/M_o = 1.667 and 4.0, ratio 2.4.
  - `control`: γ = 4.0 everywhere (truth 2.667 in both regions, ratio 1.0).
  - 37 and 38 of 40 episodes reach the goal.
  - The centre moves at ~0.35 in the low-damping region and ~0.17 in the high one.
- **Trainer:** `train_coef_energy --planted planted.json --val-frac … --w_friction 0`. It logs
  `heldout.planted.<region>.{truth, mean, rel_err, n, truth_logged}` and the ratio:
  - for the untrained net (a new `init` record, and `init.pt`);
  - and for every epoch.
- **Pass:**
  - |γ̂ − γ_r/M_o| / (γ_r/M_o) ≤ 20% in each region;
  - γ̂_hi/γ̂_lo within 15% of 2.4;
  - the control's ratio within 1 ± 0.1;
  - the untrained net fails all three.

### 4.2 The ceiling: the best scalar γ per region, fitted directly

`experiments/learning_proof/e1_ceiling.py` (`e1/ceiling.json`):

- It draws 20,000 windows per dataset with the trainer's own sampler (`ShortRollouts`).
- It keeps those whose centre starts and ends in one region.
- It fits by L-BFGS through the trainer's integrator (`integrate_surrogate_v2`) and loss
  (traj + vel MSE). There are three fits:
  - `shared`: γ per region, one α and one β;
  - `free`: α, β and γ per region;
  - `pinned`: γ fixed at the truth.

| dataset | fit | γ̂ lo (truth) | err | γ̂ hi (truth) | err | ratio (truth) | α, β | loss |
|---|---|---|---|---|---|---|---|---|
| planted | shared | 0.103 (1.667) | 94% | 0.268 (4.0) | 93% | 2.61 (2.4) | 0.003, 0.030 | 1.93e-4 |
| planted | free | 0.174 | 90% | 0.158 | 96% | 0.91 | — | 1.90e-4 |
| planted | pinned | 1.667 | 0 | 4.0 | 0 | 2.4 | 0.043, 0.404 | 9.41e-4 (4.9×) |
| control | shared | 0.077 (2.667) | 97% | 0.101 (2.667) | 96% | 1.31 (1.0) | 0.001, 0.014 | 8.11e-5 |
| control | free | 0.042 | 98% | 0.152 | 94% | 3.61 | — | 8.03e-5 |
| control | pinned | 2.667 | 0 | 2.667 | 0 | 1.0 | 0.050, 0.399 | 9.23e-4 (11.4×) |

Windows in-region: planted 5709 lo / 14208 hi; control 8067 / 11856. The moving windows alone
(|v0| > 0.05) give the same fits to within ~0.01.

- **The ceiling fails all three criteria.** The relative errors are 90–98% against ≤ 20%. The
  planted ratio passes only in the shared fit, and the free fit misses it by 62%. The control's
  ratio is 1.31 or 3.61 against 1 ± 0.1.
- **E1 stops here, as specified.** No net trained through this surrogate can recover what the
  surrogate's own best fit cannot.

### 4.3 Why the surrogate cannot see γ

- **The drive is mis-specified, and that dominates.**
  - The surrogate drives the centre with a goal spring toward the stage exit.
  - The generator drives it with its stage force field (goal, radial, tangential, flow, boundary
    terms, summed over the ring).
  - At cruise, drive and damping cancel, so the centre moves at near-constant velocity.
  - The surrogate cannot reproduce that drive. Its best fit sets every force near zero (α ≈
    0.003, β ≈ 0.03, γ ≈ 0.1–0.27): constant-velocity extrapolation.
  - Any true-sized γ decelerates the centre with nothing to balance it, which is why pinning it
    costs 5–11× in loss.
- **The windows' timing is off (secondary).**
  - A window integrates H steps of `dt' = dt_mult·dt` against a target K = round(H·dt_mult) base
    steps away, so the two durations differ by 4.0% on average (90th percentile 8.4%, max 25%).
  - Its v0 is the forward difference from t0, i.e. the velocity after step t0+1.

### 4.4 Pipeline check of `--planted` (not the E1 test)

To confirm the logging end to end on the real data: one seed, two epochs, on `planted`,
`--val-frac 0.25 --val-samples 1024 --w_friction 0` (`e1/pipeline_history.jsonl`).

| record | γ̂ lo (1.667) | err | γ̂ hi (4.0) | err | ratio (2.4) | γ head spread across held-out episodes |
|---|---|---|---|---|---|---|
| init (untrained) | 0.588 | 65% | 0.622 | 84% | 1.06 | 0.020 |
| epoch 0 | 2.622 | 57% | 2.573 | 36% | 0.98 | 0.063 |
| epoch 1 | 2.328 | 40% | 2.453 | 39% | 1.05 | 0.281 |

- **The untrained net fails all three**, as required of it.
- **Training moves γ̂ to one average value**, with no regional dependence (ratio ≈ 1), as the
  ceiling predicts. The control dataset was not trained.

## 5. What this means

- **There is no evidence that `grl-snam train` learns anything a constant would not.**
  - Its gains on Austin come from lowering one coefficient's mean, paid in clearance.
  - They reverse on held-out scenes.
  - Its own held-out objective gets worse.
- **The published weights are the untrained net.** Keep them. A republish on these runs would
  ship noise.
- **What would give the next retrain a chance:**
  - **Bound the gradient first.**
    - Clamp the barrier's force and derivative, as `train_coef_energy`'s `ipc_piecewise` does
      (`max_grad`), or train with `nsub > 1` so agents cannot step to the wall.
    - Then check that the history's `grad_norm.clipped_frac` falls well below 1.
  - **Train toward the task.**
    - The objective scores the squared distance 28 steps (1.7 s) into a 1–2 unit leg. Arrival
      needs ~60–100 steps, and through buildings it needs the escape.
    - coef-train's bicycle path, with the O(1)-normalized margin-shortfall loss, is the one trainer
      here whose net does better than a constant at its own mean (§3.8). Its clearance term is
      what transfers.
  - **Score every pick against a constant at its own mean**, not only against the untrained net.
    Here that control erased every gain.
  - **Use more seeds and pairs for the pick.** Picks on 512 pairs chose noise-level maxima (6.8–8.2%
    against 5.7–6.1% at step 0). The fresh test pairs show the winner's curse: the picks gained
    +1.3 points on their own pairs and +0.8 on fresh ones.
- **For E1, before training anything:**
  - give the surrogate the generator's own drive (or a drive class that contains it);
  - align the window timing;
  - rerun the ceiling.
  - `--planted`, the generator flag and the logging are in place for that.

## 6. Caveats

- **Austin's held-out blocks are held out from the retrain only.** The published policy trained
  on all of Austin, so its Austin rows are not held out; it ties the untrained net anyway.
- **The city is in another frame.**
  - The policy was trained at 1 unit = 300 m; its `d_hat` and rr are in units.
  - The city scorer applies it to the city's frame, as `scorecard_eval` always has.
  - That makes the city a transfer test, not a second Austin.
- **The torch seek drive has no escape; the `sim_world` scorer has it.** They agree on the
  verdict.
- **Arrival is within 15 m** (`grl-snam capture`'s plant radius), not the navigator's 150 m
  `reach_tol`. On 300–600 m pairs, 150 m would count most stalls as arrivals.
- **The stagewise generator does not repeat bit for bit.** Two runs of the same seed drift apart
  (by 3·10⁻³ in the centre's position within 25 steps), on one thread too.
  - The E1 datasets are the ones generated; regenerating them gives statistically equivalent, not
    identical, episodes.
  - The test of `fric_mu` therefore checks one step's friction force, not a trajectory.
- **`stagewise_dataset.py`'s `main()` writes every episode's checkpoints to one shared file**
  (`<out>/episodes/stagewise_checkpoints.jsonl`), so its manifest's records all read the last
  episode. `e1_generate.py` writes each episode to its own directory. `main()` is unchanged here.
- **Not tested:** the Jolt and dynamic plants, other cities, longer legs.

## 7. Files and commands

### Files (`docs/learning-validation/`)

| file | what |
|---|---|
| `retrain/seed{0..4}.history.jsonl.gz` | the five training histories (`grl_snam.coef_train_history/v1`) |
| (cvcpkg) `grl-snam-learning-checkpoints` | every checkpoint the histories name, 41 a seed: `share/grl-snam-learning-checkpoints/retrain/seed{0..4}/`, each checked by sha256 against the file the history was written with |
| `curves.json`, `curves.png` | §3.1, from the histories |
| `objective.json` | §3.3 |
| `arms.json` | §3.4, §3.6, §3.7: scorers `austin`, `city`, `native` |
| `arms_austin_native.json` | §3.5 |
| `scorecard/*.json` | §3.6, `scorecard_eval --json` per checkpoint |
| `coef_eval_compare_mu.txt`, `coef_eval_paired.json` | §3.8 |
| `e1/planted.json`, `e1/control.json` | the planted specs |
| `e1/ceiling.json` | §4.2 |
| `e1/pipeline_history.jsonl` | §4.4 |

The picks' sha256 (not committed; `grl-snam train` on the CPU regenerates them bit for bit):

| seed | sha256 |
|---|---|
| 0 | `a9196234…` |
| 1 | `1b762d9c…` |
| 2 | `64a5dcd8…` |
| 3 | `1e00db26…` |
| 4 | `c9c94838…` |

### Commands

`SDF=<prefix>/share/cvc-scenes/austin_south/nav_sdf.npz` (`cvcpkg install cy-pca/scene-austin-south`),
`PUB=cvcpkg/recipes/grl-snam-weights/payload/coef_sdf.pt`, run from the repository root with
`PYTHONPATH=.`.

```bash
# 2.2: the published policy, reproduced (the trainer before §8's fix and §9's frame and objective)
python -c "from grl_snam.tools.train import train_sdf; train_sdf('$SDF', 'repro.pt', steps=200, seed=0, threads=1, device='cpu', bptt_window=0, col_grad=False, metres_per_unit=0, objective='end-distance')"

# 2.3: the retrain, one seed (s = 0..4), each in its own directory runs/retrain/seed$s
grl-snam train $SDF -o coef_sdf.pt --steps 4000 --seed $s --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 --val-ticks 200 \
  --bptt-window 0 --no-col-grad --metres-per-unit 0 --objective end-distance --pick reach

# 3.1
python experiments/learning_proof/learning_curves.py runs/retrain/seed*/history.jsonl --json curves.json --png curves.png

# the claims, on the committed histories (gzipped histories read as they are)
grl-snam learn-report docs/learning-validation/retrain/seed*.history.jsonl.gz
grl-snam ariadne learn docs/learning-validation/retrain/seed*.history.jsonl.gz

# every checkpoint of a run, deployed (checkpoint k beside step 0): the checkpoints from cvcpkg.org
cvcpkg install grl-snam-learning-checkpoints --prefix <prefix>
grl-snam ariadne scrub docs/learning-validation/retrain/seed0.history.jsonl.gz \
  --blobs <prefix>/share/grl-snam-learning-checkpoints/retrain/seed0

# 3.4, 3.6, 3.7 (writes arms.constant.pt / arms.constant_trained<k>.pt beside arms.json)
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB --out arms.json
python experiments/learning_proof/arms_table.py arms.json

# 3.5 (needs a pycvc with sim_world: the grl-snam-cp312 closure)
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --out arms_austin_native.json --no-city --austin-native

# 3.3
python experiments/learning_proof/objective_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --constants arms.json --out objective.json

# 3.6, scorecard_eval's own rows (one per checkpoint)
python -m grl_snam.tools.scorecard_eval --checkpoint <arm.pt> --json <arm>.json

# 3.8
python -m grl_snam.tools.coef_eval --compare-mu --seeds 5
python experiments/learning_proof/coef_eval_paired.py --seeds 5 --out coef_eval_paired.json

# 4.1-4.4
python experiments/learning_proof/e1_generate.py --out runs/e1/data --episodes 40 --workers 8
python experiments/learning_proof/e1_ceiling.py runs/e1/data/planted runs/e1/data/control --out ceiling.json
python -m grl_snam.train_coef_energy --root runs/e1/data/planted --epochs 2 --bs 64 --lr 3e-4 --workers 2 \
  --outdir ck --val-frac 0.25 --val-seed 0 --val-samples 1024 --history history.jsonl \
  --planted runs/e1/data/planted/planted.json --w_friction 0
```

## 8. Addendum, 2026-11-14: why the retrain diverged, the fix, and the measure again

Measured 2026-11-14 on `fix/sdf-trainer-divergence` (off `main` at be76e3c). Every number in this
section has its file in [`learning-validation/fixed/`](learning-validation/fixed/) and its command
in §8.9. §§0–7 above describe the trainer before the fix and are unchanged, except that §7's
commands now name the flags that reproduce it.

### 8.0 The answer

**The trainer is fixed: it now descends its own objective, on held-out pairs, on every seed, and
beats a constant at its own mean. It does not reach more goals: on Austin the objective it
optimizes prefers clearance to reach. On the task metric this is still not the rising curve.**

- **Why it diverged: two faults** (§8.1).
  - **The backward ran through all 28 rollout steps, and on Austin those steps are chaotic.**
    - Austin's SDF is normalized at 1 unit = 300 m. The physics constants were set where
      1 unit = 20 m.
    - So in units, Austin's robot radius is one SDF cell, one step crosses 5.5 cells, and 99% of
      the map lies inside the barrier band.
    - An agent near a wall bounces among buildings like a billiard ball. Within 15 m of a wall
      one step's Jacobian has norm ~15, and the gradient grows ~1.65× per step of backward:
      median norm 7.8·10⁴ at 28 steps, 2.2 at 7.
    - On the procedural city the same objective's gradient is 0.22 and never clips.
    - Neither of §5's first guesses fixes it: clamping the barrier, or substepping.
  - **The collision term had no gradient.** `sdf_rollout` detaches the clearance, so `3·col` was
    a constant to the optimizer. A clean gradient of the rest weakens the barrier and the loss
    rises (§8.2).
- **The fix** (§8.2), now `grl-snam train`'s default:
  - truncate the backward every 7 steps, and give the collision term its gradient;
  - no forward value changes;
  - `--bptt-window 0 --no-col-grad` still reproduces the published `coef_sdf.pt` bit for bit;
  - `tests/test_sdf_train_divergence.py` fails on `main`.
- **The retrain now learns its objective** (§8.3, five seeds of 4000 steps).
  - 13–16% of steps clip, against 100%.
  - The training loss falls on every seed (3.23–3.54 → 2.77–2.79); before, three of five rose.
  - The held-out objective falls on every seed (2.91–3.23 → 2.27–2.30).
  - The seeds agree: a stronger barrier, a weaker goal spring, more damping.
- **Criterion 1 passes on the loss** (§8.4). On 5120 held-out pairs the trained net's objective
  is below every arm's:
  - untrained: −0.81 [−0.92, −0.69];
  - constant: −0.77 [−0.84, −0.69];
  - published: −0.73 [−0.81, −0.66];
  - a constant at the trained net's own mean coefficients: −0.16 [−0.21, −0.12].

  The collision term passes too. The goal and reg terms get worse: that is the trade the
  objective makes.
- **The net uses what it sees** (§8.5, §8.6).
  - On Austin's held-out pairs it reaches more than a constant at its own mean: +0.7 [+0.3, +1.2]
    points on its plant, +1.4 [+0.6, +2.2] on libcvc's navigator. #172's picks only tied that
    control.
  - On coef's ice-band city it penetrates 92% less than any other arm.
- **Criterion 2 still fails, now in the other direction** (§8.5, §8.6).
  - It reaches fewer held-out goals than the untrained net: Austin −1.2 [−1.8, −0.6] and
    −1.7 [−2.7, −0.7]; city scorecard −3.4 [−4.7, −2.2].
  - In exchange it keeps 5.7 m more clearance on Austin.
  - The reach pick is step 0 on every seed.
  - The objective's collision margin is 0.02 units: 6 m on Austin, 0.4 m in the city. The task
    curve needs an objective that is the task in metres (§8.8).
- **Do not republish `grl-snam-weights` on these runs.** The final nets reach fewer goals than
  what ships, and the picks are the untrained nets.

### 8.1 Where the gradient blew up

`gradient_source.json` (`experiments/learning_proof/gradient_source.py`): the objective's gradient
at the untrained net, on 40 fixed batches of 128 Austin pairs.

**The frame.** The physics constants are in normalized units: `d_hat` 0.35, `vmax` 0.9, `dt` 0.06,
goals 1–2 units away. They were set on the procedural city, where 1 unit is 20 m. Austin's SDF is
normalized at 1 unit = 300 m, so in units its buildings, its robot radius and its SDF cells are 15×
smaller:

| | procedural city | Austin |
|---|---|---|
| metres per unit | 20 | 300 |
| SDF cell, units | 0.105 | 0.0098 |
| rr, units (cells) | 0.15 (1.4) | 0.010 (1.0) |
| one step at `vmax`, in cells | 0.5 | 5.5 |
| share of the map within `d_hat` of geometry | 42% | 99% |
| full-BPTT gradient norm, median (max) | 0.22 (0.26) | 5.9·10⁴ (2.7·10¹⁰) |
| batches above the clip (5) | 0% | 100% |

**The mechanism: the rollout is chaotic near walls.** One rollout step's Jacobian
`d(o′, v′)/d(o, v)` (spectral norm, median over the 16,384 states the untrained net's rollouts
visit), by the agent's clearance `d` in units:

| clearance | share of states | full | without the wall normal's turn | without the barrier's curvature | without either |
|---|---|---|---|---|---|
| d < 0 (inside geometry) | 1% | 37.5 | 1.00 | 37.5 | 1.00 |
| 0 < d < rr (within 3 m) | 3% | 84 | 67 | 28 | 1.00 |
| rr < d < 0.05 (3–15 m) | 49% | 14.8 | 7.6 | 9.7 | 1.02 |
| 0.05 < d < `d_hat` | 45% | 2.2 | 1.9 | 1.3 | 1.02 |
| d > `d_hat` | 2% | 1.02 | 1.02 | 1.02 | 1.02 |

- Half the states lie within 15 m of a wall, where one step stretches a perturbation about 15×.
- Two things do it, about equally:
  - the barrier's curvature `b″(d)`;
  - the wall normal, which turns from one SDF cell to the next while one step crosses 5.5 cells.

  With both switched off in the backward, every band is 1.0.
- An agent bouncing among convex buildings is a dispersing billiard: nearby trajectories separate
  exponentially. So does the derivative of the end position with respect to the coefficients, as
  the horizon grows. The gradient is huge because the map is chaotic, not because one constant is
  badly chosen.

**The window decides it.** The gradient norm per batch as the backward is cut every k steps,
with the collision term's gradient on:

| backward window (steps) | 28 (full) | 14 | 7 | 4 | 2 |
|---|---|---|---|---|---|
| total, median | 7.8·10⁴ | 57 | 2.2 | 0.99 | 0.42 |
| total, max | 2.7·10¹⁰ | 3.4·10⁵ | 84 | 2.5 | 0.69 |
| batches above the clip | 100% | 100% | 23% | 0% | 0% |
| goal term, median | 5.9·10⁴ | 21 | 0.14 | 0.089 | 0.052 |
| 3·col term, median | 5.1·10³ | 18 | 2.2 | 1.07 | 0.47 |

From 7 to 28 steps the median grows about 1.65× per added step.

**The other candidates are not it.**
- **The barrier's singularity as d → 0** (§3.2's guess) is part of it, not the cause. Clamping
  the barrier as `ipc_piecewise` does (`max_grad` 200) binds only within ~0.2 m of the robot
  radius. At full BPTT it leaves the median at 2.9·10⁴, and 100% of batches clip.
- **Substepping** (`nsub` 3, the inference setting): median 318, and 95% of batches still clip.
  The stretching is in the dynamics, not only in the integrator.
- **The learning rate:** the norm is 7.8·10⁴ at step 0, before any update.
- **The softplus head:** its derivative is at most 1. The blow-up is upstream of it: the
  derivative of the goal term with respect to each pair's own (α, β, γ) has a median of 0.31 and
  a maximum of 3.7·10¹² over 5,120 pairs. In 80% of the batches, the pair that dominates has
  penetrated a wall.

**The second fault: the collision term had no gradient.** `sdf_rollout` accumulates the minimum
clearance from `d.detach()`, so `col` was a constant to the optimizer. Its gradient norm is 0 in
every batch (`window.before_fix.col`). The objective said "goal + 3 col"; the gradient said
"goal".

### 8.2 The fix, and what each half does

- **`grl-snam train --bptt-window 7`** (the default): `sdf_eval.loss_terms` rolls out in windows
  of 7 steps and detaches the state between them. Seven is coef-train's own window for the same
  surrogate.
- **`--col-grad`** (the default): `sdf_rollout(clr_grad=True)` keeps the clearance's gradient,
  through the step that came closest to a wall.
- **Neither changes a value.** The objective and its held-out twins are the same numbers (the
  history's `obj_*`, `arms-eval --cases objective-sdf`).
- **`--bptt-window 0 --no-col-grad` is the trainer before the fix.** At seed 0, for 200 steps,
  it reproduces the published `coef_sdf.pt` bit for bit (checked again on this branch).
- **`--grad-terms-every N`** records each weighted term's gradient norm in the history
  (`grad_norm.terms.<term>`). It adds backward passes, and the update is the same.
- **`tests/test_sdf_train_divergence.py`**: a 96² field in Austin's frame (1 unit = 300 m, 3 m
  cells, buildings on ~40% of it).
  - On `main`, the trainer's median pre-clip norm there is 864, and every step clips.
  - The test bounds the median at 50 and the clipped share at 50%. It checks that the collision
    term's gradient is nonzero and that no objective value moves.

**What each half does alone** (seed 0, 1500 steps, the same split; `pilot/`):

| variant | steps clipped | training loss, first → last 100 | held-out objective, 0 → 1500 | held-out reach %, 0 → 1500 | α at 1500 |
|---|---|---|---|---|---|
| before the fix | 100% | 3.79 → 3.67 | 3.12 → 3.04 | 6.1 → 6.1 | 1.03 |
| truncation only | 3% | 3.96 → 5.40 | 3.12 → 4.66 | 6.1 → 8.0 | 0.47 |
| collision gradient only | 100% | 3.72 → 2.97 | 3.12 → 2.40 | 6.1 → 4.9 | 1.64 |
| both (the fix) | 16% | 3.54 → 2.75 | 3.12 → 2.31 | 6.1 → 5.1 | 1.20 |

- **The missing collision gradient is why the loss did not fall.**
  - Truncation alone gives a clean gradient of the goal and reg terms only. The optimizer lowers
    the goal term the one way it can: it weakens the barrier (α 1.02 → 0.47), and the collision term climbs.
  - That is §3.4's reach-for-clearance trade, now done efficiently: held-out reach rises to 8%
    while the loss rises.
- **The chaotic backward is why every step clipped.** The collision gradient alone does lower
  the loss, under 100% clipping: Adam's averaging keeps its consistent direction and washes out
  the goal term's random one. But α is still climbing at step 1500.
- **With both, all of the loss's terms are seen, the gradient is bounded, and the run settles by
  step ~400.**

### 8.3 The retrain: it now descends its own objective

The same recipe as §2.3 (seeds 0–4, 4000 steps, CPU, the same held-out split, 512 pick pairs,
the pick on held-out reach), with the fix and `--grad-terms-every 10`.

![learning curves after the fix](learning-validation/fixed/curves.png)

| seed | pick | training loss, first → last 100 steps | held-out loss, step 0 → 500 → 4000 | held-out reach %, 0 → 4000 | held-out min clearance m, 0 → 4000 | (α, β, γ), 0 → 4000 | α spread, 0 → 4000 | trunk ‖Δθ‖/‖θ‖ at 4000 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 3.54 → 2.79 | 3.12 → 2.29 → 2.30 | 6.1 → 5.1 | 10.6 → 17.0 | (1.02, 3.06, 3.99) → (1.18, 1.84, 4.26) | 0.024 → 0.111 | 0.324 |
| 1 | 0 | 3.51 → 2.78 | 3.13 → 2.30 → 2.29 | 5.7 → 5.1 | 11.0 → 17.4 | (1.04, 3.04, 3.94) → (1.30, 1.94, 4.39) | 0.018 → 0.126 | 0.388 |
| 2 | 0 | 3.49 → 2.78 | 3.10 → 2.30 → 2.30 | 6.1 → 5.1 | 11.0 → 16.6 | (1.10, 3.11, 3.93) → (1.18, 1.86, 4.28) | 0.012 → 0.049 | 0.319 |
| 3 | 0 | 3.51 → 2.78 | 3.23 → 2.28 → 2.29 | 5.9 → 5.3 | 10.6 → 16.3 | (1.08, 3.21, 3.86) → (1.25, 2.07, 4.34) | 0.022 → 0.131 | 0.335 |
| 4 | 0 | 3.23 → 2.77 | 2.91 → 2.29 → 2.27 | 6.1 → 5.3 | 11.6 → 17.2 | (1.03, 2.86, 4.09) → (1.33, 2.00, 4.35) | 0.025 → 0.120 | 0.312 |

- **Every seed descends its training loss and its held-out loss**, where before three of five
  rose. Most of the fall is in the first 400 steps, and the curves are flat after ~500.
- **The gradient is bounded.**
  - 13–16% of steps clip (before: 100%).
  - The median pre-clip norm is 1.1–1.3 (before: 4.3·10⁴–3.4·10⁵).
  - The worst step's norm is 1.3–3.2·10³ (before: 1.9·10¹²–6.8·10¹³).
  - Per term, the median norms at the end are: goal 0.26–0.32, 3·col 1.0–1.3, 0.1·reg 0.47–0.54.
    The collision term carries most of the gradient.
- **The seeds agree.** All five move the same way: a stronger barrier (α 1.0 → 1.2–1.3), a
  weaker goal spring (β 3.0 → 1.8–2.1), more damping (γ 3.9–4.1 → 4.3–4.4). Before the fix, α
  went up on one seed and down to 0.63 on another.
- **The net varies its heads more with what it sees.** α's spread on the probe batch grows 4–7×
  (0.012–0.025 → 0.05–0.13). The weights keep moving after the held-out curves stop (trunk
  ‖Δθ‖/‖θ‖ 0.31–0.39 at 4000, still rising).
- **The objective's terms trade.** On held-out pairs, `col` falls (0.64–0.76 → 0.27–0.30) and
  `goal` rises (0.94–1.00 → 1.29–1.34): agents keep 6 m more clearance (10.6–11.6 → 16.3–17.4
  m) and end further from the goal. `reg` rises (to 1.1–1.5) as β leaves 3.
- **The pick is step 0 on every seed.** No checkpoint reached more held-out pairs than the
  untrained net: held-out reach falls from 5.7–6.1% to 4.9–5.5% within 300 steps, and stays
  there. So the `trained` arm below *is* the `untrained` arm, seed for seed. The `final` arm
  (step 4000) is what training made, and `constant_final`, a constant net at each final net's
  own mean coefficients on the Austin test drive, is its control.

### 8.4 Held-out per-term losses, against every arm

`objective.json` (`objective_arms.py`): the training objective's terms on §3.3's 1024 test pairs,
started in the held-out blocks, for each of the five seeds (5120 paired units).

| term | published | untrained | final | constant | constant_final |
|---|---|---|---|---|---|
| loss | 3.053 | 3.125 | 2.318 | 3.083 | 2.483 |
| goal | 0.973 | 0.958 | 1.319 | 0.963 | 1.143 |
| col | 0.693 | 0.721 | 0.289 | 0.706 | 0.432 |
| reg | 0.016 | 0.029 | 1.322 | 0.010 | 0.426 |

| term | final − untrained | final − constant | final − constant_final |
|---|---|---|---|
| loss | **−0.807 [−0.915, −0.694]*** | **−0.765 [−0.842, −0.688]*** | **−0.164 [−0.210, −0.120]*** |
| goal | +0.361 [+0.330, +0.390]* | +0.356 [+0.326, +0.385]* | +0.176 [+0.157, +0.195]* |
| col | **−0.432 [−0.470, −0.389]*** | **−0.417 [−0.446, −0.389]*** | **−0.143 [−0.160, −0.128]*** |
| reg | +1.293 [+1.151, +1.413]* | +1.312 [+1.190, +1.416]* | +0.896 [+0.823, +0.965]* |

- **Criterion 1 passes on the loss.**
  - The trained net's held-out objective is below the untrained, constant and published nets'.
    Against published: −0.73 [−0.81, −0.66] in `learn-report`.
  - It is also below a constant net at its own mean coefficients: −0.16 at its means on the
    Austin test drive (here), and −0.04 [−0.06, −0.02] at its means on the probe batch
    (`arms-eval`'s `constant_final`, §8.7).
  - The collision term passes against every arm.
- **The goal and reg terms get worse.**
  - That is the trade the objective makes: a weighted sum that is lower overall, paid in goal
    distance and in distance from the bias regime.
  - Before the fix it was the reverse: goal better, collision worse, total worse (§3.3).

### 8.5 The task metric on Austin's held-out pairs

`arms_austin_native.json` (the seek drive, scorer `austin`, and libcvc's `sim_world`, scorer
`austin_native`): the same 1024 test pairs as §3.4–3.5, started in the held-out blocks and drawn
with seed 777, so the pick's pairs are not reused. The arms are §2.4's, plus `constant_final`.
`trained` is `untrained` on every seed (the picks are all step 0), so its rows are left out.

**The seek drive** (the policy's own plant, 200 ticks):

| metric | published | untrained | final | constant | constant_final |
|---|---|---|---|---|---|
| reach % | 6.2 [4.8, 7.7] | 6.4 [5.0, 8.0] | 5.3 [3.9, 6.7] | 6.2 [4.8, 7.8] | 4.5 [3.3, 5.9] |
| min clearance m | 11.29 | 11.06 | 16.75 | 11.23 | 15.55 |
| time to goal s (both arrived) | 4.32 | 4.41 | 5.29 | 4.36 | 5.85 |
| end gap m | 227.0 | 224.7 | 262.7 | 228.3 | 254.2 |

| metric | final − untrained | final − constant | final − constant_final | published − untrained |
|---|---|---|---|---|
| reach (points) | −1.2 [−1.8, −0.6]* | −1.0 [−1.6, −0.5]* | **+0.7 [+0.3, +1.2]*** | −0.2 [−0.5, +0.2] |
| penetration ticks | 0.00 | 0.00 | 0.00 | 0.00 |
| path m (both arrived) | +2.3 [−0.5, +5.3] | +1.7 [−0.7, +4.1] | −1.4 [−2.3, −0.5]* | −0.2 [−2.0, +1.4] |
| min clearance m | +5.69 [+5.33, +6.06]* | +5.52 [+5.15, +5.89]* | **+1.19 [+1.02, +1.37]*** | +0.23 [−0.10, +0.50] |
| time to goal s (both arrived) | +1.03 [+0.79, +1.24]* | +1.01 [+0.87, +1.16]* | **−0.77 [−0.96, −0.60]*** | −0.07 [−0.28, +0.10] |
| end gap m | +37.9 [+32.4, +43.5]* | +34.4 [+26.9, +40.9]* | +8.5 [+5.3, +11.8]* | +2.2 [−1.5, +5.7] |

**libcvc's navigator** (`sim_world`, the kinematic bicycle with the escape, 600 ticks):

| metric | published | untrained | final | constant | constant_final |
|---|---|---|---|---|---|
| reach % | 12.0 [10.1, 14.1] | 12.0 [10.0, 14.0] | 10.3 [8.6, 12.1] | 11.7 [9.8, 13.7] | 8.9 [7.3, 10.6] |
| min clearance m | 9.40 | 9.23 | 10.99 | 9.34 | 11.25 |

| metric | final − untrained | final − constant | final − constant_final |
|---|---|---|---|
| reach (points) | −1.7 [−2.7, −0.7]* | −1.4 [−2.6, −0.3]* | **+1.4 [+0.6, +2.2]*** |
| penetration ticks | −0.00 [−0.01, +0.00] | +0.00 [+0.00, +0.01] | +0.00 [−0.00, +0.00] |
| min clearance m | +1.76 [+1.35, +2.17]* | +1.65 [+1.24, +2.08]* | −0.26 [−0.54, +0.02] |
| time to goal s (both arrived) | +1.00 [+0.11, +1.95]* | +1.13 [+0.30, +2.02]* | **−1.80 [−2.54, −1.10]*** |

- **Against a constant at its own mean, the trained net wins, for the first time.**
  - On both plants it reaches more pairs than `constant_final`: +0.7 and +1.4 points.
  - It arrives sooner: −0.8 s and −1.8 s.
  - On its own plant it also keeps 1.2 m more clearance.
  - This is the control that erased every gain in §3.4–3.6. The net now uses what it sees: its
    coefficients vary with the situation, and that variation is worth something.
- **Against the untrained net, it reaches fewer pairs.**
  - −1.2 points on the seek drive, −1.7 on `sim_world`.
  - In exchange it keeps 5.7 m (seek drive) and 1.8 m (`sim_world`) more clearance, and arrives
    about 1 s later.
  - The mean it moved to (stronger barrier, weaker goal spring, more damping) costs more reach
    than the state dependence buys back.
  - That is what the objective asks for on Austin (§8.3): `3·col`'s margin and temperature are
    0.02 units, 6 m on Austin and 0.4 m in the city. So the collision term carries most of the
    gradient, and the optimum keeps its distance.
- No arm penetrates on either plant.
- `published − untrained` is unchanged from §3.4–3.5: the published net is still the untrained
  one.

### 8.6 Held-out scenes and other plants

**The procedural city** (`arms.json`, scorers `city` and `native`; 8 scenes × 64 agents, the
transfer test of §3.6):

| metric | published | untrained | final | constant | constant_final |
|---|---|---|---|---|---|
| reach % | 86.9 | 87.2 | 85.0 | 86.9 | 87.0 |
| min clearance m | 7.82 | 7.80 | 7.95 | 7.81 | 7.87 |
| time to goal s | 9.29 | 9.33 | 10.06 | 9.30 | 9.68 |

| metric (torch) | final − untrained | final − constant | final − constant_final |
|---|---|---|---|
| reach (points) | −2.2 [−4.4, +0.0] | −1.9 [−4.3, +0.5] | −2.0 [−3.7, −0.5]* |
| min clearance m | +0.15 [+0.11, +0.19]* | +0.14 [+0.10, +0.18]* | +0.08 [+0.05, +0.11]* |
| time to goal s (both arrived) | +1.19 [+0.93, +1.47]* | +1.19 [+0.92, +1.47]* | +0.73 [+0.51, +0.97]* |
| path m (both arrived) | −2.3 [−2.8, −1.8]* | −2.3 [−2.7, −1.8]* | −0.9 [−1.2, −0.7]* |

- `sim_world` gives the same reach set (`native` in `arms.json`).
- **On geometry in another frame, the net is more cautious than on Austin.** It raises α to 1.53
  there, against 1.25 on Austin. It arrives later and slightly less often, on shorter paths.
- **Here even `constant_final` reaches more.** Its constants are the net's Austin means, so this
  is the state dependence failing to transfer to a frame 15× smaller, not the mean.

**`arms-eval`'s task cases** (`report/seed*.arms.json.gz`; 20 paired seeds per run, pooled over
the five runs):

| case: metric | untrained | final | constant | constant_final | published | final − untrained |
|---|---|---|---|---|---|---|
| coef (ice-band city): reach | 0.162 | 0.136 | 0.162 | 0.041 | 0.160 | −0.026 [−0.035, −0.018]* |
| coef: penetration | 1.427 | **0.114** | 1.428 | 1.377 | 1.386 | **−1.31 [−1.55, −1.09]*** |
| coef: clearance | 0.321 | 0.710 | 0.320 | 0.332 | 0.324 | |
| scorecard (city scenes): arrival | 0.871 | 0.836 | 0.869 | 0.832 | 0.869 | −0.034 [−0.047, −0.022]* |
| scorecard: path ratio | 1.059 | 1.022 | 1.059 | 0.967 | 1.059 | |
| scorecard: time to goal s | 9.07 | 9.76 | 9.05 | 10.10 | 9.05 | |

- **On coef's ice-band city the trained net almost stops penetrating**: 0.11 against 1.38–1.43
  for every other arm, `constant_final` included (−1.26 [−1.46, −1.07]).
  - It keeps twice the clearance there and loses 2.6 points of reach.
  - It reaches 9.5 points more than `constant_final`, whose weak goal spring (β 1.8–2.1 on the
    probe) stalls on that plant.
- **`scorecard_eval`'s own rows** (`scorecard/*.json`, one per checkpoint, 8 scenes × 64 agents):
  - final arrivals 0.838–0.857, against 0.865–0.883 for the untrained nets;
  - path ratio 1.00–1.04, against 1.06–1.08;
  - no penetration anywhere.
- No arm penetrates on the `city`, `native` or `scorecard` scorers.

### 8.7 `learn-report`

`report/report_trained.txt` and `report/report_final.txt`: `grl-snam learn-report` on the five
histories, with each run's `arms-eval` table (`objective-sdf`, `coef`, `scorecard`; arms trained,
untrained, final, constant, `constant_final`, published). It is run twice: once on the pick
(`trained`), and once with `--trained final`.

| family | the pick (`trained`) | `--trained final` |
|---|---|---|
| loss, along the run (last evaluation against step 0, CI over the 5 seeds) | `obj_loss` passes: +0.81 [+0.71, +0.89]; `obj_col` passes: +0.43 [+0.40, +0.46]; `obj_goal` (−0.36) and `obj_reg` (−1.31) fail; `fitness` (reach) fails: −0.8 points [−0.9, −0.6] | the same (the history's claims do not depend on the arm) |
| loss, against the arms (`objective-sdf`, 5120 pairs) | every claim fails: the pick *is* the untrained net | loss passes against all five arms, `constant_final` included (−0.043 [−0.063, −0.022]); col passes against all five; goal fails against all five; reg fails against four and ties `constant_final` |
| selection | on held-out data: passes; after step 0: fails (every pick is step 0) | the same |
| task (`coef`, `scorecard`) | fails | `coef` penetration passes against all five arms; `coef` reach passes against `constant_final` only; `scorecard` arrival fails against all five; penetration is 0 for every arm, so nothing to beat |
| total | 11 pass, 36 fail | 19 pass, 28 fail |

### 8.8 Verdict, and what is next

| criterion | before the fix (§3.9) | after the fix |
|---|---|---|
| the trainer descends its own loss | no: every step clipped; 3 of 5 seeds ended higher | **yes**, on every seed, training and held-out, with 13–16% of steps clipped |
| 1. held-out per-term losses vs untrained and constant | **fails** | **passes on the total loss and the collision term**, against untrained, constant, published and a constant at the trained net's own mean; goal and reg get worse, the trade the objective makes |
| 2. task metric, paired CIs | **null** on Austin; worse on the city | **fails against untrained**: fewer held-out goals on Austin (−1.2*, −1.7*) and in the city (−2.2, −3.4*), for more clearance (+5.7 m on Austin) and 92% less penetration on coef's ice-band city. **Beats a constant at its own mean** on Austin reach (+0.7*, +1.4*), where #172's picks only tied it |
| 3. planted latent | not reached (§4) | not rerun (§4 unchanged) |
| selection never on training loss | held | held; every pick is step 0, because held-out reach falls in the first 300 steps |

- **The trainer is fixed.** It does what its objective asks, the same way on every seed, with a
  bounded gradient. Its net uses what it sees: it beats a constant at its own mean on its
  objective and on Austin's reach.
- **The objective is not the task on Austin.** Its collision margin and softplus temperature are
  0.02 units: 6 m on Austin, 0.4 m in the city. On Austin the collision term carries about 4× the
  goal term's gradient (§8.3), and the optimum gives up reach for clearance. The held-out pick is
  on reach, which the objective does not reward, so it picks step 0.
- **What the rising held-out task curve needs next:**
  - an objective that is the task in metres: the collision margin and temperature in world
    units, so that Austin and the city ask for the same clearance, and a goal term that rewards
    arrival;
  - a pick on a held-out fitness the objective also serves, such as reach with a penetration
    bound;
  - then this measure again (§8.9). It now takes under an hour on this box: about 7 minutes of
    training per seed on one core, and 28 minutes for `sdf_arms.py` with the city.
- **Do not republish `grl-snam-weights` on these runs.** The final nets reach fewer held-out
  Austin goals than the net that ships (−1.0 points against `constant`, which ties `published`).
  The picks are the untrained nets.

### 8.9 Files and commands

| file (`learning-validation/fixed/`) | what |
|---|---|
| `gradient_source.json` | §8.1 |
| `pilot/{base,w7,col,w7col}.history.jsonl.gz` | §8.2: before the fix, truncation only, collision gradient only, both |
| `retrain/seed{0..4}.history.jsonl.gz` | §8.3, with `grad_norm.terms` every 10 steps |
| (cvcpkg) `grl-snam-learning-checkpoints` | §8.3's checkpoints, 41 a seed: `share/grl-snam-learning-checkpoints/fixed/retrain/seed{0..4}/` (`grl-snam ariadne scrub fixed/retrain/seed$s.history.jsonl.gz --blobs <that>/seed$s`) |
| `curves.json`, `curves.png` | §8.3 |
| `objective.json` | §8.4 |
| `arms_austin_native.json` | §8.5 (scorers `austin`, `austin_native`) |
| `arms.json` | §8.5 (`austin`), §8.6 (`city`, `native`), and the heads' spread |
| `scorecard/*.json` | §8.6, `scorecard_eval --json` per checkpoint |
| `report/seed{0..4}.arms.json.gz` | `arms-eval` per run (§8.6, §8.7) |
| `report/report_{trained,final}.{txt,json.gz}` | §8.7 |

`SDF` and `PUB` as in §7, from the repository root with `PYTHONPATH=.`; `$s` = 0..4, each run in
its own directory `runs/retrain/seed$s`. §9 made a 20 m sim frame, the task objective and the clean-reach pick
the trainer's defaults; `--metres-per-unit 0 --objective end-distance --pick reach` below is §8's
trainer.

```bash
# 8.1
python experiments/learning_proof/gradient_source.py --sdf $SDF --out gradient_source.json

# 8.2, seed 0, 1500 steps, one directory per variant; append nothing (both), --no-col-grad (truncation
# only), --bptt-window 0 (collision gradient only) or --bptt-window 0 --no-col-grad (before the fix)
grl-snam train $SDF -o coef_sdf.pt --steps 1500 --seed 0 --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 --val-ticks 200 \
  --grad-terms-every 10 --metres-per-unit 0 --objective end-distance --pick reach

# 8.3
grl-snam train $SDF -o coef_sdf.pt --steps 4000 --seed $s --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 --val-ticks 200 \
  --grad-terms-every 10 --metres-per-unit 0 --objective end-distance --pick reach
python experiments/learning_proof/learning_curves.py runs/retrain/seed*/history.jsonl --json curves.json --png curves.png

# 8.5, 8.6 (sim_world needs the grl-snam-cp312 closure, as §7)
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --out arms.json --constant-final
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --out arms_austin_native.json --no-city --austin-native --constant-final
python experiments/learning_proof/arms_table.py arms_austin_native.json

# 8.4
python experiments/learning_proof/objective_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --constants arms.json --out objective.json

# 8.6, scorecard_eval's rows: published, and trained$s, untrained$s, final$s (coef_sdf.pt) per seed
python -m grl_snam.tools.scorecard_eval --checkpoint <arm.pt> --json <arm>.json

# 8.7; CF = alpha,beta,gamma: the head means of the history's last checkpoint record
R=runs/retrain/seed$s
grl-snam arms-eval --cases objective-sdf,coef,scorecard --sdf $SDF --split-history $R/history.jsonl \
  --arm trained=$R/coef_sdf.best_heldout.pt --arm untrained=$R/coef_sdf.step000000.pt \
  --arm final=$R/coef_sdf.pt --arm constant=const:hist=$R/history.jsonl --arm constant_final=const:$CF \
  --arm published=$PUB --label seed$s --out seed$s.arms.json
grl-snam learn-report runs/retrain/seed*/history.jsonl --arms seed0.arms.json ... --arms seed4.arms.json \
  --json report_trained.json
grl-snam learn-report runs/retrain/seed*/history.jsonl --arms seed0.arms.json ... --arms seed4.arms.json \
  --trained final --json report_final.json
```

## 9. Addendum, 2026-11-14: the sim in world units, an objective that is the task, and the measure again

Measured 2026-11-14 at a6c3199 (`feat/sdf-objective-in-metres`, on §8's c564270). Every number in
this section has its file in [`learning-validation/world-units/`](learning-validation/world-units/)
and its command in §9.10. §§0–8 are unchanged, except that their commands now name the flags that
give the trainer they describe.

### 9.0 The answer

**The held-out task curve now rises, on every seed. The rise is small: on independent test pairs
its interval includes zero, and on the policy's own plant a constant at the trained net's mean does
as well. A weak positive, not yet a net that beats a constant.**

- **The sim was not in world units** (§9.1).
  - The physics constants are numbers in sim units, tuned where one unit is 20 m.
  - Austin's `nav_sdf.npz` is 300 m per unit, so §§2–8 trained and scored a robot that drove at
    270 m/s, with a 105 m barrier band and a 540 m seek carrot.
  - Austin's geometry stays as it is, in metres. The sim now runs in a 20 m unit, the one the
    constants and libcvc's carrot machine are tuned in.
  - At its real size the untrained net reaches 28.6% of Austin's held-out test pairs, not 6.4%.
    The same pairs, a different robot: the reach numbers of §§3–8 and of §9 are not comparable.
- **The objective is the task** (§9.2).
  - Each step follows the seek drive's carrot rule.
  - The goal term is the share of the possible progress toward arrival that was not made.
  - The collision margin is in metres.
  - Each batch row drives a whole leg across optimizer steps.
  - The pick is held-out reach with no penetration tick.
- **The retrain learns its objective, and held-out reach rises** (§9.4). Five seeds of 4000
  steps:
  - no step clips;
  - the held-out objective falls 0.71–0.80 → 0.33–0.34;
  - held-out clean reach rises 26.2–26.6% → 27.0–27.1% on every seed;
  - every pick comes after step 0 (steps 700–2300), where §8's were all step 0;
  - `learn-report`: +0.70 points [+0.59, +0.86] along the run.
- **Criterion 1 passes** (§9.5): the held-out objective is below every arm's, including a
  constant at the trained net's own mean: −0.16 [−0.18, −0.15].
- **Criterion 2: a null on Austin, against untrained** (§9.6). On 1024 independent test pairs the
  picks reach more than untrained on every seed and both plants, but neither interval excludes
  zero:
  - the policy's own plant (seek drive): +0.6 [−0.2, +1.4];
  - libcvc's navigator (`sim_world`): +1.5 [−0.2, +3.2].
- **On the seek drive the gain is the mean.** A constant at the picks' own mean coefficients
  matches it: +0.0 [−0.4, +0.4]. On `sim_world` the same comparison is +1.3 [−0.3, +2.9].
- **No arm penetrates on Austin, on either plant.**
- **On other scenes it no longer loses, and on one it wins** (§9.7).
  - The procedural city ties untrained, −0.8 [−3.1, +1.4], where §8 lost 2–3 points.
  - On coef's ice-band city the final nets reach more and penetrate less than every arm,
    `constant_final` included: reach +1.3 [+0.8, +1.9], penetration −1.16 [−1.43, −0.91] against
    untrained. It is the first reach claim in this document that passes against every arm,
    untrained included.
- **The room is small** (§9.6).
  - The best constant in a sweep reaches 32.5% of the test pairs (α 4, β 1.5, γ 2), against the
    untrained net's 28.6%.
  - 71% of the legs never arrive, however long the drive: reach is the same at 600 and 2000
    ticks. The seek drive is a potential field with no escape, and the 36 constants swept top out
    at 32.5%. `sim_world`, whose carrot machine wall-follows out of a stall, reaches 53%.
- **Do not republish `grl-snam-weights` on these runs** without Joe's go-ahead and a clearer win.
  The Austin gains are within the noise, and a checkpoint in the 20 m frame changes what the demos
  read (§9.9).

### 9.1 The sim was not in world units

`grl-snam train`'s physics constants are numbers in sim units: rr 0.15, `d_hat` 0.35, `vmax`
0.9, the seek carrot 1.8, the collision margin 0.02. They were tuned where one unit is 20 m: the
procedural city, and `grl_snam.tools.austin`'s story, which reads Austin at `scale=0.05` for this
reason. libcvc's carrot machine (`sim_world`, `drive.cpp` `carrot_step`) hard-codes its own the
same way: a 1.8 carrot, a 0.15 stall test, a 1.6 wall-follow carrot, a 2.0 escape.

`grl-snam sdf` frames a map at about 10 units across its region, so Austin's `nav_sdf.npz` is
300 m per unit. Read in that frame, the same numbers are another robot:

| | 20 m per unit (city, the Austin story) | 300 m per unit (Austin's npz, §§2–8) |
|---|---|---|
| robot radius rr | 3 m | 3 m (the trainer took it in metres) |
| top speed `vmax` | 18 m/s | 270 m/s |
| barrier band `d_hat` | 7 m | 105 m |
| seek carrot | 36 m | 540 m |
| collision margin and temperature (end-distance objective) | 0.4 m | 6 m |
| one step at `vmax`, in 2.9 m SDF cells | 0.37 | 5.5 |
| `sim_world`'s stall test (moved < 0.15 in 40 ticks) | 3 m | 45 m |

§8.1's chaos (a step crossing 5.5 cells) and §8.5's margin (6 m) are two faces of this. The fix
is not to resize Austin, whose geometry stays in metres: it is to simulate it in the unit the
constants mean.

### 9.2 The change

- **The sim frame** (`grl-snam train --metres-per-unit 20`, the default). The field is read in a
  frame of 20 m per unit (`sdf_eval.in_frame`: φ times 15, normals and bounds unchanged; the same
  geometry in metres).
  - Training starts, goals and held-out pairs are drawn in the npz's frame exactly as before and
    multiplied by 15, so a held-out pair is the same place: §8's split and test pairs, bit for
    bit.
  - The checkpoint's `meta["scale"]` is the sim frame's, `meta["sdf_scale"]` the npz's. A
    consumer reads the npz in `meta["scale"]` (`sdf_eval.load_scene(scale=)`,
    `sdf_nav.load_sdf_planes`; the demos and `capture` do).
  - `--metres-per-unit 0` is the npz's own frame.
- **The objective** (`--objective task`, the default; `sdf_eval.loss_terms`).
  - Each step the seek drive's rule: the carrot `min(36 m, d)` toward the goal, the coefficients
    at it.
  - `goal`: the share of the progress toward arrival that was possible and not made,
    `1 − (r₀ − r_T) / min(r₀, vmax·dt·horizon)`, with `r` the distance left to within 15 m of the
    goal. O(1); 0 is arrival, or every step at full speed toward it. Each window's progress
    carries that window's gradient.
  - `col`: the softplus of the rollout's minimum clearance, margin and temperature in metres
    (`--col-margin-m 0.4 --col-temp-m 0.4`: the city's 0.02 units).
  - `reg`: as before, averaged over the steps. `loss = goal + 3 col + 0.1 reg`, as before.
  - `--leg-ticks 1000`: each batch row drives one leg, start to goal, across optimizer steps, 28
    steps a step from where it stopped and at its speed then, and is redrawn when it arrives or
    after 1000 ticks. A 300–600 m leg at 18 m/s takes 17–33 s; a fresh draw's 28 steps (1.7 s)
    see its first 30 m, these see the whole of it, stalls behind buildings included.
  - With a constant policy the task objective has one value in any sim frame
    (`tests/test_sdf_train_frame.py`); the end-distance objective's goal term scales with the
    square of the frame.
- **The pick** (`--pick clean-reach`, the default): the checkpoint with the most held-out pairs
  reached with no penetration tick. The history records `clean_reach` and `pen_frac` beside
  `reach`.
- **The held-out drive** (`--val-ticks 1000`, the default): 60 s, room for a detour on a 600 m
  leg at 18 m/s.
- **The trainer before stays reachable.** `--metres-per-unit 0 --objective end-distance --pick
  reach --val-ticks 200` is §8's trainer. With `--bptt-window 0 --no-col-grad` it reproduces the
  published `coef_sdf.pt` bit for bit (seed 0, 200 steps, CPU, checked on this branch).
- **The scorers drive every arm in the runs' frame.** `sdf_arms.py` and `objective_arms.py` take
  the physics from the runs' `coef_sdf.pt`, not from `--published`. `arms-eval --cases
  objective-sdf --meta-from trained` scores every arm in the trained arm's frame and objective;
  without it, arms trained under different settings are still refused. On §8's runs the new
  path takes the same settings and draws the same test pairs, bit for bit (checked).
- **`tests/test_sdf_train_frame.py` fails on §8's branch**: there the trainer's robot drives at
  270 m/s on Austin's frame.

### 9.3 What each piece does: pilots and the drive's length

Seed 0, the same split. Held-out reach is on the run's 512 pick pairs; test reach is on §8.5's
1024 test pairs (seed 777) with a 1000-tick seek drive; the untrained net reaches 26.4% and 28.6%
(`pilot/`).

| variant | steps | held-out clean reach %, 0 → end | test reach % at the end | what moved |
|---|---|---|---|---|
| fresh pairs each step, 0.4 m margin | 1500 | 26.4 → 27.0 (flat from step 200) | 29.4 | clearance 2.95 → 3.88 m; `3·col` carries ~3× the goal term's gradient |
| fresh pairs, margin at the penetration bound (−1.5 m) | 866 | 26.4 → 26.2 | 29.1 (step 800) | almost nothing: median gradient norm 0.007 |
| persistent legs, 0.4 m margin (the default) | 1500 | 26.4 → 27.1, rising until step ~700 | 29.2 | clearance 2.95 → 3.35 m, time to goal +0.5 s |

- **With a margin at the penetration bound the collision term is ~0 everywhere**, since no arm
  penetrates. The goal term alone then barely moves the net.
- **Fresh pairs see only the first 30 m of a 300–600 m leg**, where few agents are near a stall.
  Their held-out reach stops at step 200.
- **Persistent legs keep rising longer**, and make the training states the drive's own.
- A 112-step horizon (120 m of a leg) cost 25 s a step on this box at the time, and was stopped.
- The `fresh` pilot's heads in its history were read at the goal itself, an input the net no
  longer sees; the probe now reads them at the seek carrot.

**The drive's length** (`pilot/budget.json`, the untrained net, the 1024 test pairs):

| drive | 200 ticks | 600 | 1000 | 1500 | 2000 | 3000 |
|---|---|---|---|---|---|---|
| seek drive, 20 m frame | 0.0% | 28.1% | 28.6% | | 28.6% | |
| `sim_world`, 20 m frame | | 29.2% | | 46.7% | | 52.8% |
| seek drive, npz frame (§8) | 6.7% | | | | | |

A 300–600 m leg at 18 m/s takes 17–33 s. The held-out drive is now 1000 ticks (60 s), and
`sim_world`, whose wall-follow escape takes time, runs 3000 (`sdf_arms.py`'s default: 3× the
seek drive).

**The room: a constant sweep** (`pilot/ceiling.json`): 36 constant nets on the test pairs, α ∈ {0.5,
1, 2, 4}, β ∈ {1.5, 3, 6}, γ ∈ {2, 4, 8}.

- A stronger barrier and less damping reach more. The best, (4, 1.5, 2), reaches 32.5%, against
  28.6% for (1, 3, 4).
- γ = 8 with β = 1.5 stalls (12.6–12.9%).
- No constant penetrates.

### 9.4 The retrain

The recipe of §8.3 (seeds 0–4, 4000 steps, CPU, the same split, 512 pick pairs), with the new
defaults: the 20 m frame, the task objective, persistent legs, and the clean-reach pick on a
1000-tick drive.

![learning curves in world units](learning-validation/world-units/curves.png)

| seed | pick | training loss, first → last 100 steps | held-out loss, 0 → 500 → 4000 | held-out clean reach %, 0 → pick → 4000 | held-out min clearance m, 0 → 4000 | (α, β, γ) on the probe, 0 → 4000 | α spread, 0 → 4000 | trunk ‖Δθ‖/‖θ‖ at 4000 |
|---|---|---|---|---|---|---|---|---|
| 0 | 700 | 1.87 → 1.20 | 0.80 → 0.38 → 0.33 | 26.4 → 27.1 → 27.0 | 2.95 → 3.35 | (1.01, 3.03, 4.01) → (1.09, 2.93, 4.03) | 0.022 → 0.233 | 0.68 |
| 1 | 1600 | 1.87 → 1.22 | 0.78 → 0.38 → 0.33 | 26.6 → 27.1 → 27.1 | 2.95 → 3.35 | (1.04, 3.08, 3.97) → (1.05, 2.97, 4.01) | 0.028 → 0.236 | 0.67 |
| 2 | 2300 | 1.91 → 1.20 | 0.76 → 0.39 → 0.34 | 26.2 → 27.1 → 27.0 | 2.97 → 3.35 | (1.10, 3.12, 3.98) → (1.08, 2.96, 4.02) | 0.012 → 0.253 | 0.72 |
| 3 | 1700 | 1.91 → 1.18 | 0.78 → 0.38 → 0.33 | 26.6 → 27.1 → 27.1 | 2.95 → 3.35 | (1.08, 3.24, 3.82) → (1.10, 2.95, 4.03) | 0.022 → 0.248 | 0.72 |
| 4 | 1900 | 1.76 → 1.20 | 0.71 → 0.38 → 0.33 | 26.2 → 27.1 → 27.1 | 2.98 → 3.36 | (1.01, 2.87, 4.09) → (1.13, 2.94, 4.02) | 0.033 → 0.276 | 0.76 |

- **Every seed descends its training loss and its held-out loss, and no step clips.**
  - The median pre-clip norm is 0.54–0.75 and the worst step's 1.7–46. §8: 13–16% clipped.
  - Per term, at the end: goal 0.45–0.60, `3·col` 0.68–1.82, `0.1·reg` 0.70–0.90.
- **Held-out clean reach rises on every seed**, by 0.5–0.9 points, most of it by step 800. Every
  pick is after step 0.
  - Every pick reaches 139 of the 512 pairs (27.1%), against 134–136 at step 0.
  - No held-out drive penetrates at any checkpoint, so clean reach is reach.
- **The objective's terms.**
  - `col` falls 0.21–0.24 → 0.07: clearance +0.4 m.
  - `goal` rises slightly, 0.085–0.095 → 0.097: arrival is 0.4–0.5 s later.
  - `reg` rises to 0.23–0.26.
- **The net varies its heads with what it sees.**
  - On the probe the means barely move, while α's spread grows 8–21× (0.012–0.033 → 0.23–0.28).
  - On Austin's test drive the means move further, to (1.60–1.64, 2.48–2.51, 4.07–4.09), with α
    varying 0.15 between held-out blocks and 0.21–0.26 within them.
  - That direction (a stronger barrier, a weaker spring) is the constant sweep's. γ moves the other
    way.
- In the training curves the goal term sits near 0.78: persistent legs include the rows stalled in
  traps. Held out, from rest at a leg's start, it is ~0.1.

### 9.5 Held-out per-term losses, against every arm

`objective.json`: the task objective's terms on the 1024 test pairs, in the 20 m frame, every arm
included (5120 paired units).

| term | published | untrained | trained | final | constant | constant_trained | constant_final |
|---|---|---|---|---|---|---|---|
| loss | 0.808 | 0.847 | 0.382 | 0.365 | 0.813 | 0.544 | 0.548 |
| goal | 0.095 | 0.094 | 0.105 | 0.102 | 0.094 | 0.115 | 0.114 |
| col | 0.237 | 0.250 | 0.081 | 0.079 | 0.239 | 0.122 | 0.124 |
| reg | 0.016 | 0.036 | 0.348 | 0.253 | 0.012 | 0.636 | 0.609 |

| term | trained − untrained | trained − constant | trained − constant_trained | final − constant_final |
|---|---|---|---|---|
| loss | **−0.465 [−0.535, −0.398]*** | **−0.431 [−0.494, −0.370]*** | **−0.163 [−0.180, −0.146]*** | **−0.183 [−0.201, −0.166]*** |
| goal | +0.011 [+0.007, +0.014]* | +0.011 [+0.009, +0.012]* | **−0.010 [−0.011, −0.009]*** | **−0.012 [−0.013, −0.011]*** |
| col | **−0.169 [−0.193, −0.146]*** | **−0.158 [−0.180, −0.137]*** | **−0.041 [−0.047, −0.035]*** | **−0.045 [−0.052, −0.039]*** |
| reg | +0.311 [+0.258, +0.373]* | +0.336 [+0.299, +0.380]* | **−0.288 [−0.312, −0.262]*** | **−0.356 [−0.377, −0.335]*** |

- **Criterion 1 passes**, against every arm. The picks' held-out objective is below the untrained,
  constant and published nets', and below a constant at their own mean coefficients on the
  Austin drive (−0.16).
- **Against that constant every term passes.** The state dependence lowers the goal, collision
  and reg terms at once. It is not a trade among them.
- Against the untrained net the goal term is worse by 0.011, the price of +0.4 m of clearance.

### 9.6 The task on Austin's held-out pairs

`arms_austin_native.json`: §8.5's 1024 test pairs (the same places, bit for bit), driven in the
20 m frame, pooled over the five seeds. `constant` is a constant net at the published net's mean
on this drive; `constant_trained` and `constant_final` are at each pick's and each final net's
own.

**The seek drive** (the policy's own plant, 1000 ticks):

| metric | published | untrained | trained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| reach % | 28.7 [26.0, 31.5] | 28.6 [25.8, 31.3] | 29.2 [26.4, 31.9] | 29.2 [26.4, 31.9] | 28.6 [25.9, 31.4] | 29.2 [26.4, 31.9] |
| min clearance m | 3.35 | 3.33 | 3.71 | 3.71 | 3.35 | 3.55 |
| time to goal s (both arrived) | 23.28 | 23.29 | 23.89 | 23.88 | 23.29 | 23.84 |
| end gap m | 212.6 | 212.6 | 210.8 | 210.8 | 213.0 | 211.6 |

| metric | trained − untrained | trained − constant | trained − constant_trained | trained − published |
|---|---|---|---|---|
| reach (points) | +0.6 [−0.2, +1.4] | +0.6 [−0.2, +1.4] | +0.0 [−0.4, +0.4] | +0.5 [−0.4, +1.4] |
| penetration ticks | 0.00 | 0.00 | 0.00 | 0.00 |
| min clearance m | +0.38 [+0.36, +0.39]* | +0.36 [+0.35, +0.37]* | +0.16 [+0.15, +0.17]* | +0.36 [+0.35, +0.37]* |
| time to goal s (both arrived) | +0.37 [+0.26, +0.50]* | +0.37 [+0.28, +0.48]* | −0.00 [−0.04, +0.04] | +0.38 [+0.28, +0.49]* |
| end gap m | −1.8 [−4.5, +0.8] | −2.2 [−4.8, +0.4] | −0.8 [−2.2, +0.5] | −1.7 [−4.4, +0.9] |

Per seed, trained − untrained reach: +0.6, +0.5, +0.5, +0.6, +0.8.

**libcvc's navigator** (`sim_world`, the kinematic bicycle with the wall-follow escape, 3000
ticks):

| metric | published | untrained | trained | final | constant | constant_trained |
|---|---|---|---|---|---|---|
| reach % | 51.1 [47.9, 54.1] | 53.1 [50.1, 56.0] | 54.6 [51.6, 57.5] | 54.4 [51.3, 57.4] | 51.9 [48.7, 54.8] | 53.3 [50.3, 56.3] |
| min clearance m | 4.28 | 4.10 | 4.23 | 3.62 | 4.29 | 4.52 |
| time to goal s (both arrived) | 45.98 | 47.41 | 50.86 | 50.19 | 46.00 | 49.24 |

| metric | trained − untrained | trained − constant | trained − constant_trained | trained − published |
|---|---|---|---|---|
| reach (points) | +1.5 [−0.2, +3.2] | **+2.7 [+0.8, +4.7]*** | +1.3 [−0.3, +2.9] | **+3.5 [+1.5, +5.4]*** |
| penetration ticks | 0.00 | 0.00 | 0.00 | 0.00 |
| min clearance m | +0.13 [−0.39, +0.64] | −0.07 [−0.45, +0.16] | −0.30 [−0.68, −0.06]* | −0.06 [−0.44, +0.18] |
| time to goal s (both arrived) | +1.61 [+0.23, +3.08]* | +0.99 [−0.37, +2.40] | +0.19 [−1.06, +1.45] | +1.24 [−0.27, +2.81] |

Per seed, trained − untrained reach: +1.8, +1.9, +1.1, +1.0, +1.7.

- **A null against untrained, with every seed on the positive side.** On both plants the picks
  reach more held-out pairs on every seed. On 1024 pairs neither interval excludes zero.
- **On the seek drive the gain is the mean.**
  - A constant at the picks' own means reaches exactly as much (+0.0).
  - The means moved the way the constant sweep says reach lies: α 1.0 → 1.6, β 3.0 → 2.5.
- **On `sim_world` the net does better than its mean, but within the noise.**
  - +1.3 [−0.3, +2.9] against `constant_trained`.
  - It beats the published net (+3.5*) and the published net's constant (+2.7*). The published
    net, trained in the 300 m frame, is the weakest arm here (−2.0* against untrained).
- **No arm penetrates** on either plant.
- **The price is time:** +0.4 s on the seek drive and +1.6 s on `sim_world`, for +0.4 m of
  clearance on the seek drive.
- `final` matches the picks (29.2%, 54.4%).

### 9.7 Held-out scenes and other plants

**The procedural city** (`arms.json`, scorers `city` and `native`, 8 scenes × 64 agents, in its
own 20 m frame, the frame the nets now train in):

| metric | published | untrained | trained | final | constant | constant_final |
|---|---|---|---|---|---|---|
| reach % | 86.9 | 87.2 | 86.4 | 86.9 | 86.7 | 87.3 |
| min clearance m | 7.82 | 7.80 | 7.97 | 7.94 | 7.81 | 7.94 |
| time to goal s | 9.29 | 9.33 | 9.55 | 9.49 | 9.29 | 9.67 |

| metric | trained − untrained | final − untrained | trained − constant_trained | final − constant_final |
|---|---|---|---|---|
| reach (points) | −0.8 [−3.1, +1.4] | −0.3 [−2.5, +1.9] | −0.8 [−1.6, −0.1]* | −0.4 [−1.1, +0.2] |
| min clearance m | +0.17 [+0.14, +0.20]* | +0.14 [+0.12, +0.17]* | +0.02 [+0.01, +0.03]* | −0.00 [−0.01, +0.01] |
| time to goal s (both arrived) | +0.41 [+0.31, +0.52]* | +0.31 [+0.22, +0.41]* | −0.05 [−0.08, −0.02]* | −0.14 [−0.16, −0.12]* |

- **The city now ties.** §8's final nets lost 2.2 points there (and 3.4* on the scorecard); here
  −0.3 [−2.5, +1.9].
- `sim_world` gives the same reach set (`native`).
- The net's α on the city is 1.2–1.5 (picks) and 1.0–1.1 (final), against 1.6 on Austin.

**`arms-eval`'s task cases** (`report/seed*.arms.json.gz`; 20 paired seeds per run, pooled over
the five runs):

| case: metric | untrained | trained | final | constant | constant_final | published |
|---|---|---|---|---|---|---|
| coef (ice-band city): reach | 0.162 | 0.165 | **0.175** | 0.148 | 0.156 | 0.160 |
| coef: penetration | 1.427 | 0.715 | **0.268** | 1.392 | 1.422 | 1.386 |
| scorecard (city scenes): arrival | 0.871 | 0.862 | 0.864 | 0.863 | 0.868 | 0.869 |

- **On coef's ice-band city the final nets are better on both counts.** Against every arm,
  `constant_final` included, they reach more and penetrate less (`learn-report --trained final`):
  - reach +1.3 points [+0.8, +1.9] and penetration −1.16 [−1.43, −0.91] against untrained;
  - reach +1.9 [+1.6, +2.3] and penetration −1.15 [−1.41, −0.90] against `constant_final`.

  §8's final nets bought their lower penetration with 2.6 points of reach.
- The picks halve the penetration (0.72 against 1.43) and tie on reach.
- **`scorecard_eval`'s own rows** (`scorecard/*.json`, one per checkpoint):
  - arrival 0.857–0.867 for the picks, 0.865–0.873 for the final nets, 0.865–0.883 for the
    untrained nets;
  - no penetration anywhere.

### 9.8 `learn-report`

`report/report_trained.txt` and `report/report_final.txt`: the five histories with each run's
`arms-eval` table (`objective-sdf` in the trained arm's frame and objective, `--meta-from
trained`; `coef`; `scorecard`).

| family | the pick (`trained`) | `--trained final` |
|---|---|---|
| loss, along the run (last evaluation against step 0, CI over the 5 seeds) | **`fitness` (held-out clean reach) passes: +0.70 points [+0.59, +0.86]**; `obj_loss` passes (+0.43); `obj_col` passes (+0.15); `obj_goal` (−0.007) and `obj_reg` (−0.20) fail | the same |
| loss, against the arms (`objective-sdf`, 5120 pairs) | loss passes against untrained, constant, `constant_final` and published, and fails against final (the final net's is 0.017 lower); col the same; goal and reg fail | loss and col pass against all five arms |
| selection | **both pass: on held-out data, and after step 0** | the same |
| task (`coef`, `scorecard`) | `coef` penetration passes against every arm but final; `coef` reach passes against constant and `constant_final`; scorecard arrival fails (ties); its penetration is 0 for every arm | **`coef` reach and penetration pass against all five arms**; scorecard arrival fails (ties) |
| total | 19 pass, 28 fail | 27 pass, 20 fail |

§8: 11/47 (pick) and 19/47 (final).

### 9.9 Verdict, and what is next

| criterion | §8 | §9 |
|---|---|---|
| the trainer descends its own loss | yes, 13–16% of steps clipped | **yes**, on every seed, with no step clipped |
| 1. held-out per-term losses vs untrained and constant | passes on loss and col | **passes on loss and col against every arm**; against a constant at the net's own mean, goal and reg pass too |
| 2. task metric, paired CIs | **fails against untrained** on Austin (−1.2*, −1.7*) and the city scorecard (−3.4*) | **null on Austin, every seed positive**: +0.6 [−0.2, +1.4] seek drive, +1.5 [−0.2, +3.2] `sim_world`; the seek drive's gain is the mean's. **The city ties** (−0.8). **coef's ice-band city: the final nets win on reach and penetration against every arm** |
| held-out reach along the run | falls in the first 300 steps; every pick is step 0 | **rises on every seed** (+0.70 [+0.59, +0.86] points); the picks are steps 700–2300 |
| 3. planted latent | not rerun | not rerun (§4 unchanged) |
| selection never on training loss | held | held |

- **Simulating the robot at its real size was the bigger fix.**
  - On Austin's npz the trainer had driven a 270 m/s robot, so most of §§3–8's Austin numbers
    describe that robot.
  - In world units the same net reaches 4.5× more test pairs, with no penetration.
  - The objective's collision margin and the chaotic backward of §8.1 were both symptoms.
- **The objective now pulls the task the right way, but weakly.**
  - Every seed raises held-out reach and keeps more clearance.
  - The Austin gain (0.6 points, about 6 of 1024 pairs) is within the noise of 1024 test pairs,
    and on the seek drive a constant at the net's mean gets it too.
  - The constant sweep says the room is ~4 points (32.5% at α 4, β 1.5, γ 2). The nets took the
    mean partway there (α 1.6, β 2.5) and moved damping the wrong way (γ 4.07).
- **What could close the gap**, in order of cost:
  - The `reg` term pulls the heads back to (1, 3, 4), and the sweep's optimum is far from it.
    A smaller weight, or a recentred bias, is one flag.
  - A longer horizon. The goal term sees 1.7 s windows and reach is decided over 20–60 s. It needs
    a box with free cores: 112 steps ran at 25 s a step here.
  - More test pairs, or a reach-weighted pick: at a 0.6-point effect, 1024 pairs cannot separate
    it from zero.
  - Past a few points, the ceiling is the drive, not the coefficients. 71% of legs stall in traps
    the seek drive cannot leave. `sim_world`'s escape reaches 53%, and the net adds +1.5 there.
- **Do not republish `grl-snam-weights` on these runs** without Joe's go-ahead.
  - No Austin gain is significant.
  - A checkpoint trained in the 20 m frame carries `meta["scale"] = 0.05`. The demos build or read
    Austin's field at the checkpoint's scale (§9.2), so republishing changes the deployed robot to
    its real size. That is right, but it is a change to the demos to check on its own.

### 9.10 Files and commands

| file (`learning-validation/world-units/`) | what |
|---|---|
| `pilot/{fresh,margin_pen,legs}.history.jsonl.gz` | §9.3, seed 0 |
| `pilot/budget.json`, `pilot/ceiling.json` | §9.3: reach by drive length; the 36-constant sweep |
| `retrain/seed{0..4}.history.jsonl.gz` | §9.4, with `grad_norm.terms` every 10 steps |
| (cvcpkg) `grl-snam-learning-checkpoints` | §9.4's checkpoints, 41 a seed (since 1.0.0+cvc.2): `share/grl-snam-learning-checkpoints/world-units/retrain/seed{0..4}/` (`grl-snam ariadne scrub world-units/retrain/seed$s.history.jsonl.gz --blobs <that>/seed$s`) |
| `curves.json`, `curves.png` | §9.4 |
| `objective.json` | §9.5 |
| `arms_austin_native.json` | §9.6 (scorers `austin`, `austin_native`) |
| `arms.json` | §9.6 (`austin`), §9.7 (`city`, `native`), and the heads' spread |
| `scorecard/*.json` | §9.7, `scorecard_eval --json` per checkpoint |
| `report/seed{0..4}.arms.json.gz` | `arms-eval` per run (§9.7, §9.8) |
| `report/report_{trained,final}.{txt,json.gz}` | §9.8 |

`SDF` and `PUB` as in §7, from the repository root with `PYTHONPATH=.`; `$s` = 0..4, each run in
its own directory `runs/retrain/seed$s`. The trainer's defaults are §9's (`--metres-per-unit 20
--objective task --leg-ticks 1000 --pick clean-reach --val-ticks 1000`).

```bash
# 9.3, seed 0, 1500 steps, one directory per variant: append nothing (legs), --leg-ticks 0 (fresh),
# or --leg-ticks 0 --col-margin-m -1.5 (the margin at the penetration bound)
grl-snam train $SDF -o coef_sdf.pt --steps 1500 --seed 0 --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 \
  --grad-terms-every 10

# 9.4
grl-snam train $SDF -o coef_sdf.pt --steps 4000 --seed $s --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 \
  --grad-terms-every 10
python experiments/learning_proof/learning_curves.py runs/retrain/seed*/history.jsonl --json curves.json --png curves.png

# 9.6, 9.7 (every arm in the runs' frame, taken from runs/retrain/seed0/coef_sdf.pt; the seek drive
# runs the histories' 1000 ticks and sim_world 3000; sim_world needs the grl-snam-cp312 closure)
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --out arms.json --constant-final
python experiments/learning_proof/sdf_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --out arms_austin_native.json --no-city --austin-native --constant-final
python experiments/learning_proof/arms_table.py arms_austin_native.json

# 9.5
python experiments/learning_proof/objective_arms.py --sdf $SDF --runs runs/retrain --published $PUB \
  --constants arms.json --out objective.json

# 9.7, scorecard_eval's rows: published, and trained$s, untrained$s, final$s (coef_sdf.pt) per seed
python -m grl_snam.tools.scorecard_eval --checkpoint <arm.pt> --json <arm>.json

# 9.8; CF = alpha,beta,gamma: the head means of the history's last checkpoint record
R=runs/retrain/seed$s
grl-snam arms-eval --cases objective-sdf,coef,scorecard --sdf $SDF --split-history $R/history.jsonl \
  --meta-from trained \
  --arm trained=$R/coef_sdf.best_heldout.pt --arm untrained=$R/coef_sdf.step000000.pt \
  --arm final=$R/coef_sdf.pt --arm constant=const:hist=$R/history.jsonl --arm constant_final=const:$CF \
  --arm published=$PUB --label seed$s --out seed$s.arms.json
grl-snam learn-report runs/retrain/seed*/history.jsonl --arms seed0.arms.json ... --arms seed4.arms.json \
  --json report_trained.json
grl-snam learn-report runs/retrain/seed*/history.jsonl --arms seed0.arms.json ... --arms seed4.arms.json \
  --trained final --json report_final.json
```

## 10. Addendum, 2026-11-14: recentring the reg term

Measured 2026-11-14 at 4fa39c1 (`feat/sdf-reg-recentre`, on §9's trainer at e70c930), on Joe's
"try recentring the reg term and rerun the measure". Every number has its file in
[`learning-validation/reg-centre/`](learning-validation/reg-centre/) and its command in §10.7.

### 10.0 The answer

**Recentring the reg term carries the net to better coefficients, and held-out reach rises on
every seed: by 4 points toward a damped centre, by 12 toward an undamped one. On Austin the gain
is the centre's: a constant at the net's own mean ties it, and a constant at the centre reaches
more. On held-out city scenes the undamped-centre net beats every constant, its centre included.**

- **The centre** (§10.1). The `reg` term pulled the heads to (1, 3, 4), the net's bias. A
  constant sweep on 1024 training-split pairs (not §9's test pairs) finds:
  - (1, 3, 4) reaches 28.1%;
  - the best of the grid fixed before any results, **(1, 0.75, 1)**, reaches 32.8%;
  - reach keeps rising as damping goes to zero: **(1, 0.375, 0.0001)** reaches 58.0%, with no
    penetration and 2.5× the path. An undamped agent slides past buildings on momentum, the only
    escape the seek drive has.

  Both centres are measured: "damped" and "undamped".
- **The retrain** (§10.3), five seeds each.
  - No step clips, and no held-out drive penetrates.
  - Held-out clean reach rises on every seed: damped 26.2–26.6% → 30.5–30.9% (`learn-report`
    +3.9 points [+3.7, +4.1]); undamped → 39.8–40.4% (+12.3 [+11.8, +12.9]).
  - Every pick is after step 0.
- **Austin, against untrained** (§10.4):

  | plant | damped | undamped |
  |---|---|---|
  | seek drive | **+4.8 [+3.4, +6.3]*** | **+14.9 [+12.8, +17.1]*** |
  | `sim_world` | +1.6 [−0.1, +3.4] | **+4.3 [+2.5, +6.1]*** |

- **On Austin it is the centre's gain, not learning beyond a constant.**
  - On the seek drive a constant at the net's own mean ties it: +0.2 (damped), −0.4 (undamped).
  - A constant at the centre reaches more than the trained net: −1.1* and −13.1*.
  - The objective holds the net back from the centre. Undamped nets keep γ at 0.17–0.25 on the
    drive (centre 0.0001): over the objective's 1.7 s windows from rest, damping still pays.
- **On held-out city scenes the undamped-centre net uses what it sees** (§10.5):
  - +4.4 [+2.3, +6.4]* points against untrained;
  - +4.3 [+0.9, +8.6]* against a constant at its own (Austin) mean;
  - +1.7 [+0.0, +3.5]* against the centre constant;
  - `scorecard_eval` arrival passes against every arm, the centre included (+1.6 [+0.7, +2.5]).

  It sets its coefficients for scenes it never trained on. The damped-centre net gains +1.9* on
  the city and ties the constants.
- **coef's ice-band city**: both nets almost stop penetrating (0.05–0.07 against 1.4 for every
  constant). They tie untrained on reach and lose to the constants.
- **Not the default.** `--reg-centre` is opt-in; the defaults are §9's.
  - The undamped regime changes the robot: arrivals' paths are 56% longer on the seek drive and
    14% on `sim_world`, with 0.8 m less clearance on `sim_world`.
  - Whether a centre becomes the default is a decision for Joe. No republish.

### 10.1 The centre: constant nets on training pairs

`experiments/learning_proof/constant_sweep.py`: a constant net per (α, β, γ) on 1024 pairs
started outside the held-out blocks (seed 4242), on the seek drive in the 20 m frame (1000
ticks). The rule, fixed in the script before any results: the highest clean reach, ties broken by
the smaller end gap. The first grid was α ∈ {1, 2, 4, 8}, β ∈ {0.75, 1.5, 3}, γ ∈ {1, 2, 4}. Its
best sat on the γ = 1 edge, so it was extended toward less damping three times (`sweep/*.json`).

| (α, β, γ) | clean reach | path m | time to goal s | end gap m | min clearance m |
|---|---|---|---|---|---|
| (1, 3, 4), the bias | 28.1% | 247 | 24.5 | 228 | 2.50 |
| (1, 0.75, 1), the first grid's best: **damped** | 32.8% | 281 | 26.1 | 208 | 2.62 |
| (4, 1.5, 1) | 32.8% | 286 | 25.0 | 209 | 3.42 |
| (1, 0.375, 0.5) | 39.0% | 335 | 28.9 | 185 | 2.70 |
| (1, 0.375, 0.125) | 49.8% | 475 | 30.7 | 146 | 2.61 |
| (1, 0.375, 0.0001), the overall best: **undamped** | 58.0% | 624 | 32.9 | 114 | 2.57 |

- **Damping decides it.** Across 93 constants, reach rises as γ falls at every α and β.
- **At low damping β of 0.375–0.75 does best, and α matters little.**
- **No constant penetrates.**
- **Time to goal for arrivals grows slowly (24.5 → 32.9 s); path length grows fast.** An
  underdamped agent overshoots, slides along walls and leaves traps on its momentum, where a
  damped one stops.

### 10.2 The change

- **`grl-snam train --reg-centre A,B,G`** (the task objective only): the (α, β, γ) the `reg`
  term pulls toward.
  - The net still starts at its bias (1, 3, 4); only the pull moves.
  - Absent, the centre is (1, 3, 4), as before.
  - It is recorded in `meta["objective"]["reg_centre"]`, and `objective-sdf` scoring uses it.
- **`sdf_arms.py --constant-at NAME=A,B,G`** (and `objective_arms.py`): a constant arm at the
  centre (`centre` below), compared with `trained` and `final`. `arms-eval` gets it as
  `--arm centre=const:A,B,G`.
- **`experiments/learning_proof/constant_sweep.py`**, as in §10.1.
- **Test:** `tests/test_sdf_train_frame.py::test_the_reg_term_pulls_toward_its_centre`.

### 10.3 The retrain

§9.4's recipe, with `--reg-centre`.

![learning curves, undamped centre](learning-validation/reg-centre/undamped/curves.png)

| centre | seed | pick | training loss, first → last 100 | held-out loss, 0 → 500 → 4000 | held-out clean reach %, 0 → pick → 4000 | held-out min clearance m, 0 → 4000 | time to goal s, 0 → 4000 | (α, β, γ) on the probe at 4000 | α spread at 4000 |
|---|---|---|---|---|---|---|---|---|---|
| damped | 0 | 1800 | 2.83 → 1.08 | 2.22 → 0.62 → 0.49 | 26.4 → 30.7 → 30.1 | 2.95 → 3.22 | 23.4 → 24.3 | (0.87, 0.90, 0.94) | 0.52 |
| damped | 1 | 1500 | 2.83 → 1.03 | 2.20 → 0.55 → 0.51 | 26.6 → 30.5 → 30.1 | 2.95 → 3.20 | 23.4 → 24.3 | (0.84, 0.93, 0.97) | 0.34 |
| damped | 2 | 2400 | 3.01 → 1.03 | 2.22 → 0.58 → 0.52 | 26.2 → 30.9 → 30.5 | 2.97 → 3.19 | 23.2 → 24.4 | (0.89, 0.92, 0.95) | 0.32 |
| damped | 3 | 3400 | 2.94 → 1.03 | 2.18 → 0.58 → 0.49 | 26.6 → 30.5 → 30.5 | 2.95 → 3.23 | 23.3 → 24.5 | (0.92, 0.93, 0.96) | 0.39 |
| damped | 4 | 2400 | 2.53 → 1.07 | 2.11 → 0.66 → 0.49 | 26.2 → 30.7 → 30.3 | 2.98 → 3.22 | 23.4 → 24.5 | (0.94, 0.92, 0.99) | 0.37 |
| undamped | 0 | 3000 | 3.54 → 1.02 | 3.11 → 0.63 → 0.61 | 26.4 → 40.4 → 39.3 | 2.95 → 3.39 | 23.4 → 27.3 | (0.07, 0.67, 0.03) | 0.18 |
| undamped | 1 | 4000 | 3.56 → 0.99 | 3.09 → 0.57 → 0.61 | 26.6 → 39.8 → 39.8 | 2.95 → 3.32 | 23.4 → 27.0 | (0.09, 0.71, 0.04) | 0.19 |
| undamped | 2 | 3600 | 3.81 → 1.02 | 3.11 → 0.61 → 0.59 | 26.2 → 39.8 → 37.9 | 2.97 → 3.32 | 23.2 → 26.4 | (0.55, 0.70, 0.05) | 0.43 |
| undamped | 3 | 2900 | 3.70 → 1.03 | 3.04 → 0.62 → 0.52 | 26.6 → 39.8 → 38.3 | 2.95 → 3.34 | 23.3 → 26.0 | (0.57, 0.70, 0.05) | 0.41 |
| undamped | 4 | 1200 | 3.25 → 1.02 | 3.00 → 0.63 → 0.54 | 26.2 → 40.0 → 38.1 | 2.98 → 3.39 | 23.4 → 26.3 | (0.70, 0.68, 0.04) | 0.40 |

- **Held-out reach rises within ~1000 steps, then holds.** The rise is the heads moving to the
  centre; the held-out loss's fall is mostly the `reg` term's.
- **The objective resists the centre.**
  - The held-out goal term gets worse as reach gets better: 0.09 → 0.23–0.24 (damped),
    → 0.29–0.35 (undamped). From rest, a weak spring and little damping make less progress in
    the objective's 1.7 s, though they arrive more often in 60 s.
  - So the undamped nets settle at γ ≈ 0.03–0.05 on the probe and 0.17–0.25 on the Austin
    drive, not at the centre's 0.0001.
- **The nets vary their heads with what they see:** α's spread on the probe is 0.18–0.52, against
  0.01–0.03 at step 0.
- No step clips (worst pre-clip norm 4.9–37.5), and no held-out drive penetrates.

### 10.4 The task on Austin's held-out pairs

`<centre>/arms_austin_native.json`: §9.6's 1024 test pairs, every arm in the 20 m frame. `centre`
is the constant at the reg centre; `constant_trained` is at each pick's own mean on this drive.

| reach % | untrained | trained | final | constant_trained | centre |
|---|---|---|---|---|---|
| seek drive, damped | 28.6 | 33.4 | 33.7 | 33.2 | 34.6 |
| seek drive, undamped | 28.6 | 43.5 | 43.3 | 44.0 | 56.6 |
| `sim_world`, damped | 53.1 | 54.7 | 55.7 | 53.8 | 55.5 |
| `sim_world`, undamped | 53.1 | 57.4 | 57.0 | 56.4 | 56.2 |

| reach (points) | trained − untrained | trained − constant_trained | trained − centre | final − constant_final |
|---|---|---|---|---|
| seek drive, damped | **+4.8 [+3.4, +6.3]*** | +0.2 [−0.6, +1.1] | −1.1 [−2.1, −0.3]* | +0.4 [−0.5, +1.3] |
| seek drive, undamped | **+14.9 [+12.8, +17.1]*** | −0.4 [−1.8, +0.8] | −13.1 [−15.5, −10.8]* | −0.8 [−2.2, +0.6] |
| `sim_world`, damped | +1.6 [−0.1, +3.4] | +0.9 [−0.6, +2.6] | −0.7 [−2.7, +1.3] | **+1.9 [+0.2, +3.5]*** |
| `sim_world`, undamped | **+4.3 [+2.5, +6.1]*** | +1.0 [−0.6, +2.5] | +1.2 [−0.8, +3.1] | +0.6 [−1.1, +2.3] |

Per seed, trained − untrained on the seek drive: +4.8, +5.0, +4.7, +4.9, +4.8 (damped) and +14.6,
+14.9, +14.9, +15.8, +14.4 (undamped).

- **No arm penetrates** on either plant.
- **The price.**
  - Seek drive: +0.4 s (damped) and +0.9 s (undamped) to arrive, and +4 m and +9 m of path.
  - `sim_world` (undamped): −0.8 m of clearance and +29 m of path.
- **On the seek drive the gain is the mean the centre pulls to.** The centre constant itself
  beats the trained nets.
- **On `sim_world`** the damped final nets beat a constant at their own mean (+1.9*); the
  undamped picks gain +4.3* over untrained and tie the centre.

### 10.5 Held-out scenes and other plants

**The procedural city** (`<centre>/arms.json`, 8 scenes × 64 agents):

| reach (points) | trained − untrained | trained − constant_trained | trained − centre | final − centre |
|---|---|---|---|---|
| damped | +1.9 [+0.2, +3.7]* | −0.4 [−1.6, +0.7] | +0.4 [−0.9, +1.8] | +0.7 [−0.9, +2.3] |
| undamped | **+4.4 [+2.3, +6.4]*** | **+4.3 [+0.9, +8.6]*** | **+1.7 [+0.0, +3.5]*** | **+2.2 [+0.5, +4.0]*** |

- Undamped reach is 91.6% (picks) and 92.0% (final), against 87.2% for untrained and 87.3% for
  `constant_trained`. A constant at the Austin means does not transfer to the city; the net does.
- `sim_world` gives the same reach set (`native`).

**`arms-eval`'s task cases** (20 paired seeds per run, pooled over five runs):

| case: metric | untrained | trained | final | constant_final | centre |
|---|---|---|---|---|---|
| coef: reach, damped | 0.162 | 0.158 | 0.172 | 0.195 | 0.187 |
| coef: penetration, damped | 1.427 | **0.052** | 0.087 | 1.432 | 1.390 |
| coef: reach, undamped | 0.162 | 0.163 | 0.172 | 0.203 | 0.197 |
| coef: penetration, undamped | 1.427 | **0.072** | 0.090 | 1.591 | 1.373 |
| scorecard: arrival, damped | 0.871 | 0.877 | 0.876 | 0.885 | 0.873 |
| scorecard: arrival, undamped | 0.871 | **0.911** | **0.910** | 0.607 | 0.895 |

- **coef's ice-band city.** Both nets cut penetration ~20× against every arm (−1.38* and −1.36*
  against untrained). They reach 2.9 and 3.5 points less than the centre constant, which drives
  through the ice band.
- **`scorecard_eval`'s city scenes.** The undamped nets arrive more often than every arm: +4.0
  [+3.2, +4.9] points against untrained, +1.6 [+0.7, +2.5] against the centre. The constant at
  their own probe mean collapses to 0.61.

### 10.6 `learn-report`, and the verdict

| family | damped (pick / final) | undamped (pick / final) |
|---|---|---|
| loss, along the run | `fitness` +3.9 points [+3.7, +4.1], `obj_loss` and `obj_col` pass | `fitness` +12.3 [+11.8, +12.9], `obj_loss` and `obj_col` pass |
| loss, against the arms | passes against untrained, `constant_final`, `centre` and published; fails against final and `constant` (the pick's probe mean) | passes against untrained, `constant`, `constant_final` and published; fails against final and `centre` (+0.031, n.s.) |
| selection | both pass | both pass |
| task | coef penetration passes against every arm; coef reach and scorecard fail | coef penetration passes against every arm; **scorecard arrival passes against every arm**; coef reach fails |
| total | 24 / 31 of 55 | 28 / 31 of 55 |

- **The rising held-out task curve is there, on every seed, and it is large.** It comes from
  where the reg term points, not from the objective. On Austin the nets end between their bias
  and their centre, and a constant at their mean does as well.
- **Where the scenes differ, state dependence pays.** The undamped-centre net beats every
  constant on the city scorers, the reg centre included. That is learning a constant cannot
  match, on held-out geometry.
- **The objective and the task still disagree on damping.**
  - The goal term (progress in 1.7 s from rest) prefers damping; reach over 60 s prefers none.
  - Closing that gap means measuring progress over the drive's own horizon: persistent legs
    with a progress term per leg, not per window. That is the next lever, on a box with free cores.
- **Defaults are unchanged.** Recentring is a flag. The undamped regime arrives more often and
  stays penetration-free on every scorer here, but it drives a different robot (longer paths,
  less clearance on `sim_world`). Making either centre the default, and republishing, are Joe's
  calls.

### 10.7 Files and commands

| file (`learning-validation/reg-centre/`) | what |
|---|---|
| `sweep/sweep_train{,_g05,_low,_zero}.json` | §10.1, the 93 constants on training pairs |
| `{damped,undamped}/retrain/seed{0..4}.history.jsonl.gz` | §10.3 |
| `{damped,undamped}/curves.{json,png}` | §10.3 |
| `{damped,undamped}/arms_austin_native.json`, `arms.json` | §10.4, §10.5 |
| `{damped,undamped}/objective.json` | the held-out objective's terms, every arm |
| `{damped,undamped}/scorecard/*.json`, `report/*` | §10.5, §10.6 |

As §9.10, with `C` = `1,0.75,1` (damped) or `1,0.375,0.0001` (undamped):

```bash
# 10.1 (the first grid; the extensions add --alpha/--beta/--gamma as in sweep/*.json's args)
python experiments/learning_proof/constant_sweep.py --sdf $SDF --split-history runs/retrain/seed0/history.jsonl \
  --split train --out sweep_train.json

# 10.3
grl-snam train $SDF -o coef_sdf.pt --steps 4000 --seed $s --threads 1 --device cpu \
  --history history.jsonl --checkpoint-every 100 --val-frac 0.25 --val-seed 0 --val-pairs 512 \
  --grad-terms-every 10 --reg-centre $C

# 10.4, 10.5: §9.10's sdf_arms.py and objective_arms.py lines with --constant-at centre=$C, and
# arms-eval with --arm centre=const:$C
```

## 11. B1: the Austin gain at 8,192 pairs

Measured 2026-12-08 on `main` at 35ec58f, with no training: §9's and §10's checkpoints, scored
again on fresh test pairs. Every number has its file in
[`learning-validation/b1-power/`](learning-validation/b1-power/) and its command in §11.4.

**The question.** §9.6's gain on Austin, +0.6 [−0.2, +1.4] points of seek-drive reach on 1024 test
pairs, has the size the training curve shows (+0.5 to +0.9 on the pick pairs), but only 16–20 pairs
change outcome. Is it a small real effect, or nothing? The bar, fixed before scoring: on 8,192
fresh pairs, #182's seek-drive reach gain over untrained passes if its 95% interval excludes 0
(a real effect) or its top falls below +0.5 points (at most a small one).

### 11.0 The answer

**On the seek drive, neither, by a hair. On libcvc's navigator, a small real gain.**

- **The seek drive, the bar's metric: the bar is not met.** #182's gain is **+0.24 points
  [−0.07, +0.55]**:
  - about a third of what 1024 pairs showed;
  - the interval still includes zero;
  - its top misses +0.5 by 0.05.
- **`sim_world`.** The same nets gain **+1.76 [+1.07, +2.42]***, and +0.97 [+0.33, +1.60]* over a
  constant at their own mean.

- **The 1024-pair estimate sat high in its own noise.**
  - Each of the eight 1024-pair chunks alone would have read −0.3, +0.4, +0.5, +0.8, +0.6, +0.6,
    −1.0 or +0.3.
  - Per seed the gain is +0.29, +0.17, +0.24, +0.16 and +0.34. Over pairs alone, one seed's
    interval excludes zero (+0.34 [+0.04, +0.65]); the other four start at −0.02 to −0.15.
- **More seeds will not settle it; more pairs would.**
  - The five seeds' gains fall on the same pairs. 198 pairs change outcome on some seed; 136 of
    them (78 gains, 58 losses) change on all five, and none changes one way on one seed and the
    other way on another. 92% of the pair-to-pair variance is common to the seeds.
  - So the five seeds measure about as much as one. The interval that resamples pairs
    independently within each seed ("nested", §11.3) reads [+0.09, +0.40]: it counts
    5 × 8,192 independent pairs where there are about 8,192. A two-way model's standard error
    (seed × pair) is 0.16 points, which matches the interval above and not the nested one.
  - Seeing +0.24 points with 80% power takes about 27,000 pairs: 3.3 times this test. It would
    be a new test on a new seed block, not this one extended.
- **On the seek drive the rest points the same way, and is small.** These measures were not set
  before scoring:
  - the trained nets end 1.4 m nearer their goals [−2.4, −0.5]*;
  - they take +0.38 s longer to arrive [+0.31, +0.46]*;
  - they beat a constant at their own mean by +0.20 [+0.03, +0.37]*. 61 pairs differ on some
    seed; averaged over the seeds, 39 favour the net and 22 the constant.
  - That constant reaches +0.04 points more than untrained. So on fresh pairs, the little #182
    gains on the seek drive comes from what the net sees, not from its mean. §9.6's opposite
    reading rested on 4 differing pairs.
- **On the seek drive §10's runs hold up, a little smaller.**
  - Over untrained: damped +4.4 [+3.8, +4.9]*, undamped +14.0 [+13.2, +14.9]* (§10.4 had +4.8
    and +14.9).
  - Against the centre they were pulled to, both lose: damped −0.5 [−0.8, −0.3]*, undamped
    −14.4 [−15.4, −13.4]*.
  - The undamped nets also lose to a constant at their own mean: −0.9 [−1.6, −0.2]*.
- **The fixed constants tie on the seek drive.**
  - (2, 0.375, 0.0001) was the best of a 100-constant grid scored on §9.6's own 1024 test pairs.
    It reaches 57.0% there (checked here on seed 777) and 55.9% on these.
  - (1, 0.375, 0.0001), §10's undamped centre, chosen on training pairs, reaches 56.6% on seed
    777's pairs and 56.2% on these. The difference is −0.4 [−1.1, +0.4]. §12 finds the same
    constant best in every family of generated worlds.
  - Every trained net is 14–28 points below either constant.
- **On `sim_world` (3000 ticks) the gain is real, and more than the mean.**
  - #182 over untrained: +1.76 [+1.07, +2.42]*. §9.6 had +1.5 [−0.2, +3.2].
  - Every seed's own interval excludes zero: +1.7, +2.0, +2.1, +1.1 and +1.8.
  - Over a constant at the nets' own mean: +0.97 [+0.33, +1.60]*.
  - Here only 38% of the pair variance is common to the seeds, since outcomes flip from seed to
    seed. So the seeds add power on this plant.
  - #185 over untrained: damped +1.1 [+0.5, +1.6]*, undamped +3.3 [+2.7, +3.9]*. Both tie their
    own-mean constant and their centre.
  - The fixed constants still lead #182: −1.2 [−1.9, −0.4]* against (1, 0.375, 0.0001). They tie
    the undamped nets.

### 11.1 What was run

- **Pairs.** Eight chunks of 1024 from `sdf_eval.heldout_pairs`, test seeds 770000–770007: §9.6's
  recipe, started in the runs' 16 held-out blocks. All 8,192 pairs are distinct, and seed 777's
  are not among them.
- **Arms.** Every arm drives in the 20 m frame, with the runs' physics.
  - `untrained`: step 0. It is the same net in all three runs, seed for seed.
  - For #182 (§9) and for #185 damped and undamped (§10): `trained` (the held-out pick), `final`,
    and `constant_trained` / `constant_final`. The last two are the constant nets that §9.6 and
    §10.4 built at each net's own mean on the test drive, reused as they are.
  - Constants: (2, 0.375, 0.0001), (1, 0.375, 0.0001) (the undamped centre) and (1, 0.75, 1)
    (the damped centre).
- **Scorers.** The seek drive for 1000 ticks, and `sim_world` for 3000, as in §9.6.
- **Check.** On seed 777's 1024 pairs, this scorer reproduces §9.6's per-pair arrays bit for bit
  (seed 0's `trained`, `untrained` and `constant_trained`, on both plants).
- **Intervals.** As in §9.6 (`stats.paired`): seeds resampled, and pairs resampled with one draw
  shared by the seeds, since they drove the same pairs. Per seed: pairs only. `*` marks an
  interval that excludes 0.

### 11.2 Results

Reach %, pooled over five seeds (per seed in `b1.json`):

| plant | untrained | #182 trained | #182 own-mean | #185d trained | damped centre | #185u trained | #185u own-mean | (1, 0.375, 0.0001) | (2, 0.375, 0.0001) |
|---|---|---|---|---|---|---|---|---|---|
| seek drive | 27.8 | 28.1 | 27.9 | 32.2 | 32.7 | 41.8 | 42.7 | 56.2 | 55.9 |
| `sim_world` | 51.1 | 52.9 | 51.9 | 52.2 | 52.3 | 54.5 | 54.5 | 54.1 | 54.4 |

No arm penetrates on either plant.

Reach, points (`*`: the interval excludes 0):

| comparison | seek drive | `sim_world` |
|---|---|---|
| **#182 trained − untrained** | **+0.24 [−0.07, +0.55]** | **+1.76 [+1.07, +2.42]*** |
| #182 final − untrained | +0.25 [−0.06, +0.56] | +2.16 [+1.47, +2.89]* |
| #182 trained − own-mean constant | +0.20 [+0.03, +0.37]* | +0.97 [+0.33, +1.60]* |
| #182 final − own-mean constant | +0.21 [+0.03, +0.39]* | +1.23 [+0.50, +1.97]* |
| #182 trained − (1, 0.375, 0.0001) | −28.2 [−29.2, −27.1]* | −1.2 [−1.9, −0.4]* |
| #185d trained − untrained | +4.4 [+3.8, +4.9]* | +1.1 [+0.5, +1.6]* |
| #185d trained − own-mean constant | +0.15 [−0.14, +0.42] | +0.28 [−0.22, +0.79] |
| #185d trained − centre | −0.5 [−0.8, −0.3]* | −0.0 [−0.7, +0.6] |
| #185u trained − untrained | +14.0 [+13.2, +14.9]* | +3.3 [+2.7, +3.9]* |
| #185u trained − own-mean constant | −0.9 [−1.6, −0.2]* | −0.0 [−0.7, +0.6] |
| #185u trained − centre (1, 0.375, 0.0001) | −14.4 [−15.4, −13.4]* | +0.4 [−0.3, +1.1] |
| (2, 0.375, 0.0001) − (1, 0.375, 0.0001) | −0.4 [−1.1, +0.4] | +0.3 [−0.5, +1.0] |

#182 trained − untrained, seed by seed on the seek drive (pairs only the trained net / only the
untrained net reaches): +0.29 (102 / 78), +0.17 (93 / 79), +0.24 (93 / 73), +0.16 (92 / 79),
+0.34 (95 / 67).

### 11.3 The interval, and why seeds add little on the seek drive

A comparison's difference has one value per seed and pair. Its variance splits into:
- a part common to the seeds, the pair's own: some pairs flip toward training on every seed;
- a part that differs from seed to seed.

The interval in §11.2 resamples pairs once for all seeds, so it carries the common part at the
number of pairs. The "nested" interval resamples pairs separately within each seed. That treats
the common part as if each seed had driven its own pairs, which divides it by the seeds as well.

| reach | common share | standard error, two-way model | nested interval |
|---|---|---|---|
| #182 trained − untrained, seek drive | 0.92 | 0.16 points: [−0.06, +0.55] | [+0.09, +0.40]* |
| #182 trained − own-mean constant, seek drive | 0.93 | 0.09: [+0.03, +0.37]* | [+0.12, +0.28]* |
| #185d trained − own-mean constant, seek drive | 0.64 | 0.14: [−0.12, +0.41] | [+0.00, +0.29]* |
| #182 trained − untrained, `sim_world` | 0.38 | 0.30: [+1.18, +2.34]* | [+1.28, +2.19]* |

The two-way model (seed and pair as crossed random effects, one cell each) agrees with the
interval in §11.2. With seeds as alike as on the seek drive, the nested interval is about half as
wide as it should be. On `sim_world`, where the seeds differ more, the two come closer. Nesting
is right where each unit has its own pairs, as the worlds of
[training-on-generated-worlds.md](training-on-generated-worlds.md) do; it is not right for seeds
that share one pair set.

### 11.4 Files and commands

| file (`learning-validation/b1-power/`) | what |
|---|---|
| `b1.json` | §11.0–11.3: every arm's level and every comparison (both intervals, per seed, per chunk, the two-way model), per plant |
| `pairs.npz` | the 8,192 pairs (starts and goals in the 20 m frame, test seed per pair) and every arm's per-pair reach on both plants |

`SDF` as in §7. `R` is a run's `runs/retrain` (`R182` is §9.4's; §10.3's are damped and
undamped), and `A` the directory with that run's `arms_austin_native.constant_*{0..4}.pt` (§9.6,
§10.4). Every job takes the frame and the held-out blocks from `R182`; they are the same in all
three runs. `sim_world` needs the grl-snam-cp312 closure (§7).

```bash
# 11.1, one job per plant, chunk and group of arms; t = 770000..770007, s = 0..4
#   base:  --arm untrained.$s=$R182/seed$s/coef_sdf.step000000.pt (each s)
#          --arm best=const:2,0.375,0.0001 --arm fixed1=const:1,0.375,0.0001
#          --arm centre_d=const:1,0.75,1
#   run G in 182, 185d, 185u, with its own $R and $A (each s):
#          --arm G.trained.$s=$R/seed$s/coef_sdf.best_heldout.pt
#          --arm G.final.$s=$R/seed$s/coef_sdf.pt
#          --arm G.constant_trained.$s=$A/arms_austin_native.constant_trained$s.pt
#          --arm G.constant_final.$s=$A/arms_austin_native.constant_final$s.pt
python experiments/learning_proof/b1_power.py score --sdf $SDF --runs $R182 --scorer seek \
  --test-seed $t <arms> --out b1/seek/<group>.$t.npz
python experiments/learning_proof/b1_power.py score --sdf $SDF --runs $R182 --scorer native \
  --test-seed $t <arms> --out b1/native/<group>.$t.npz

# 11.2, 11.3
python experiments/learning_proof/b1_power.py report b1 --json b1.json --pairs-out pairs.npz
```

## 12. B0: headroom per world family

Pre-registered 2026-12-08, before any validation world was driven: §12.1–§12.4 were committed
first, and the results (§12.5 on) came after. Experiment B0 of the plan for training on generated
worlds ([training-on-generated-worlds.md](training-on-generated-worlds.md)). (§11 is B1's, the
power on Austin.)

### 12.1 The question

On Austin's 1024 test pairs (§9's seek drive: 1000 ticks, the 20 m frame), one fixed constant,
(α 2, β 0.375, γ 0.0001), reaches 57.0% clean. #182's trained nets reach 29.2% (§9) and #185's
about 43.5% (§10). A constant chosen per 375 m block, on half the pairs and scored on the other
half, adds −1.0 points [−3.5, +1.2] over that single constant. These numbers come from a scoping
measurement on 2026-12-04, with the grid of §12.3. On one map, a coefficient net has nothing to
learn that a constant cannot match.

B0 asks whether different *kinds* of world want different constants. If none does, no
coefficient net can beat a well-chosen constant on this drive, and the claim that the net learns
has to move to another learned part.

### 12.2 The families

Five `cvc.world_family/1` families in [`experiments/families/`](../experiments/families/), each with
a split: train members 1–9999, validation 10000–10099, test 20000–20099. Every world is libcvc's
`generated_world` version 2, 600 m across (`half_m` 300). B0 drives validation worlds only.

| family | what a navigator meets | base | ranged |
|---|---|---|---|
| `open` | open country: ponds and wet hollows in rough relief, no city | `city none`, sea at 0 m | `amp_m` 30–70 by 10 |
| `lakes` | lakes and channels: the same relief flooded higher, no city | `city none`, `amp_m` 25 | `water_level_m` 1–4 by 1 |
| `town` | ponds, and a town core of streets and buildings | `districts`, `standard`, sea at 0 m | `amp_m` 15–35 by 5, `buildings` 80–160 |
| `city` | streets and buildings across the world, no water | `districts`, `urban`, water at −3 m | `amp_m` 4–8 by 1, `buildings` 300–500 |
| `shore` | the sea at the edges, a coast, ponds, a town | `districts`, `standard`, `edge shore` | `amp_m` 15–35 by 5, `buildings` 40–100 |

What the navigator sees of a world is its grid (`nav_world_grid`, 2 m), in which buildings, the
water surface and hard ground are blocked. The relief is not in the 2-D SDF the seek drive steers
by. It shows only through where the water lies: with the sea at 0 m, a relief floods about the same share
whatever its `amp_m`. Trees and rocks are not in the grid either.

Member `i` of every family has seed `i`, so the same noise field lies under its relief: scaled by
`amp_m`, flooded to its own level. The families differ in what they put on that field, which is
the comparison B0 wants.

Two kinds were tried and are not families:

- **Soft ground** (`ontology strict_water_mud`, or `soft_vegetation`). The navigator's grid is
  byte-identical to the default ontology's (the same occupancy hash on the same spec). On the
  seek drive it would be the `town` family again. Its materials matter to the material-aware
  navigator, not to this drive.
- **A dense city at this size.** libcvc's districts city places about one district core per
  600 m of world side. Where the relief holds water, the buildings stay in that one core, about
  100 m across, whatever `buildings` asks for (the `urban` preset's 340 included). On dry, flat
  ground the streets and lots spread across the whole world: that is the `city` family.

### 12.3 The sweep

[`experiments/learning_proof/family_headroom.py`](../experiments/learning_proof/family_headroom.py)
`sweep`:

- **Worlds and pairs.** 32 validation worlds per family, and 128 pairs on each: 4096 pairs a
  family, 20,480 in all. They are drawn as `grl-snam train --val-worlds 32 --val-pairs 4096
  --val-seed 0` draws its held-out worlds and pairs (`sample_worlds`, `world_pairs`: seed 0 and
  the world's id). Pairs are 300–600 m apart, and each start and goal is free.
  - The brief proposed 8 worlds × 128 pairs to start. Eight worlds leave 4 against 4 in a
    halving, too few for an interval over worlds. Driving the grid as one batch (below) makes
    32 worlds a family cost about 15 minutes on 8 cores. So the sweep is 32 worlds from the
    start, decided before any validation world was driven.
- **The drive.** The seek drive as `arms-eval --cases worlds` drives it:
  - 1000 ticks (60 s), in the 20 m frame;
  - `grl-snam train`'s robot: 3 m radius, `d_hat` 0.35, `dt` 0.06, `vmax` 0.9 (18 m/s), 3
    substeps;
  - a 36 m carrot, and arrival within 15 m.
- **The grid.** α ∈ {0.5, 1, 2, 4, 8}, β ∈ {0.375, 0.75, 1.5, 3}, γ ∈ {0.0001, 0.25, 1, 2, 4}:
  100 constants, the grid of the Austin measurement.
  - Each constant is `arms-eval`'s `const:α,β,γ` arm. Its heads are the same for every input,
    so all 100 drive in one batch, a row per (constant, pair).
  - On each world, one constant drawn at random is driven alone again. It must give the same
    outcome and the same distance left on every pair, bit for bit, or the sweep stops.
- **Recorded per pair:**
  - clean reach (arrived, and never past the penetration threshold);
  - arrival;
  - the distance left, in decimetres;
  - the start and goal, in metres;
  - all keyed by world id, with each world's family, index, digest and blocked share.
- **Chaos probes.** (2, 0.375, 0.0001) and (1, 3, 4), the coefficient net's bias, are each
  driven twice more, with α × (1 ± 0.001).

### 12.4 The analysis and the pass bar

`family_headroom.py report`:

- **Outcome:** clean reach per pair. When constants tie: the most clean arrivals win, then the
  least total distance left, then the first in the grid.
- **One halving.** Each family's 32 worlds are split at random into two halves of 16: by world,
  never by pair.
  - The single constant *g* is the best on the first halves of all five families pooled. Every
    family has the same number of pairs, so each weighs the same.
  - Family *f*'s constant *c_f* is the best on *f*'s first half.
  - headroom_f is *c_f*'s clean reach minus *g*'s, on *f*'s second half.
- **Point estimate:** the mean of headroom_f over 2000 random halvings.
- **Interval:** the 95% percentile interval over 2000 nested-bootstrap draws. Each draw makes a
  random halving. Inside each half it draws the worlds with replacement, and, in each drawn world,
  its pairs with replacement. It then chooses and scores as above.
- **Pass bar:** in at least one family, headroom_f is above +1.0 point *and* its interval's
  lower end is above 0.
  - *Amended before any result was seen*, in its own commit after this section's first: **or**
    the mean of headroom_f over the five families is above +1.0 point and its interval's lower
    end is above 0.
  - Why: a test of the report on a synthetic sweep, two families that each want a different
    constant (90% against 40%), showed the per-family bar alone misses it. The single constant
    goes to one family's best on some halvings and to the other's on the rest. So each family's
    headroom is 0 on about half the draws, and neither interval clears 0 (+28 [+0.0, +80] and
    +33 [+0.0, +75] points). The mean over the families, +30 [+16, +40], does clear it.
    (`tests/test_family_headroom.py`.)
- **If neither passes:** on this drive, on these kinds of world, a coefficient net can at best
  match a well-chosen constant. The claim that the net learns must then move to another learned
  part: the escape behaviour, the stage manager, or the planner.
- **Also reported, with no bar:**
  - the mean headroom over the families;
  - each family's best constant, and the clean reach there of the single best and of the bias
    (1, 3, 4);
  - how often a family's pick on a half is its pick on all its worlds;
  - a per-world oracle: each world's best constant on its own pairs, minus the single best there.
    It is an upper bound. Beside it is the same choice made on half of each world's pairs and
    scored on the other half (200 random halvings a world);
  - the chaos: the top five constants, the share of pairs the best two differ on, the per-pair
    "any constant" ceiling, and the probes' flip rates.
- **Seen before this was written:**
  - the families' grids on validation members 10000–10039 (blocked share, and whether 128 pairs
    fit), without driving;
  - drives on members 1–2 of draft families (training indices), to time the batch and to check
    it against single-constant drives.

  No validation world was driven.

### 12.5 The answer

Run 2026-12-08 with pycvc 4.0.14+cvc.1 from the cvcpkg catalog (libcvc v4.0.14). The sweep code
is the pre-registration's (2bf9ade). The report since adds descriptive lines only, and `routes`
(§12.7) is new; the analysis behind the bar is unchanged.

**No headroom. Every family's best constant is the same one, (1, 0.375, 0.0001). A constant chosen
per family, then scored on held-out worlds, does no better than the single best: −0.3 to +0.0
points in each family, and −0.1 [−1.3, +0.2] over the families' mean. The bar is not met, in a
family or over the mean.**

So on the seek drive, on these kinds of world, a coefficient net that learns which kind of world
it is in can at best match a well-chosen constant. The claim that the net learns has to move to
another learned part: the escape behaviour, the stage manager, or the planner. What B0 does not
rule out is in §12.6.

| family | blocked | best single on the family | the family's best | held out: single | held out: family's | headroom, points [95% CI] | per-world oracle, in sample | per-world, held out by pairs |
|---|---|---|---|---|---|---|---|---|
| `open` | 16.6% | (1, 0.375, 0.0001) 70.1% | the same | 70.2% | 70.0% | **−0.2** [−3.7, +0.5] | +1.5 | −0.6 [−1.3, +0.2] |
| `lakes` | 40.0% | (1, 0.375, 0.0001) 32.0% | the same | 32.1% | 31.9% | **−0.3** [−2.8, +0.7] | +1.1 | −0.4 [−0.9, +0.1] |
| `town` | 15.7% | (1, 0.375, 0.0001) 75.0% | the same | 75.0% | 75.0% | **+0.0** [−2.3, +0.0] | +0.8 | −1.4 [−1.8, −1.0] |
| `city` | 6.3% | (1, 0.375, 0.0001) 89.5% | the same | 89.5% | 89.5% | **−0.0** [−3.0, +0.0] | +1.3 | −1.4 [−2.2, −0.4] |
| `shore` | 34.6% | (1, 0.375, 0.0001) 76.1% | the same | 75.9% | 75.9% | **−0.1** [−2.7, +0.1] | +1.3 | −1.1 [−1.8, −0.3] |
| mean of the families | | | | | | **−0.1** [−1.3, +0.2] | | |

Clean reach on 4096 pairs a family (32 validation worlds × 128). "Blocked" is the mean share of a
world's grid that is blocked.

- **One constant is best everywhere.** (1, 0.375, 0.0001) reaches 68.5% clean over all 20,480
  pairs. It is §10's undamped centre, and second on Austin (56.6%, 0.4 points behind
  (2, 0.375, 0.0001)). Every family's top five constants have γ 0.0001: an undamped agent slides
  past what it meets on momentum, as on Austin (§10.1).
  - The family's own pick, made on half its worlds, is its pick on all of them in 80% (`lakes`)
    to 100% (`town`) of the halvings. When it differs, it is a neighbour on the grid: α 2, 4 or
    8, or in the `city` β 0.75. It then does worse on the other half, by 1.4 to 2.5 points on
    average.
  - The families rank all 100 constants alike: Spearman's ρ is 0.76 (`city` against `lakes`) to
    0.996 (`town` against `shore`). The `city` ranks most differently. There β 0.75 comes next
    (−1.1 points), where elsewhere α 2 or 4 does. The top is the same.
- **The families differ in how far any constant gets, not in which constant gets furthest.**
  - The best constant reaches 32.0% in `lakes`, where no constant reaches more than 37.9% of the
    pairs, since water cuts many off. It reaches 89.5% in `city`.
  - The coefficient net's bias (1, 3, 4) is 14–30 points behind it in every family: `open`
    48.0%, `lakes` 17.5%, `town` 45.9%, `city` 68.0%, `shore` 46.3%.
- **The per-world oracle is noise.** The best constant on a world's own pairs beats the single best
  there by +0.8 to +1.5 points, in sample. Choose it on half of each world's pairs and score it on
  the other half, and it loses: −0.4 to −1.4 points.
- **Most of what separates near-equal constants pair by pair is chaos.**
  - The best two constants (α 1 and α 2) differ on 9.7% of pairs and are 1.6 points apart.
    Taking whichever of them arrives gives 72.6%, +4.0 points.
  - The same constant (2, 0.375, 0.0001), with α moved 0.1% up or down, flips 5.5% of pairs, and
    5.2% against itself unmoved. A per-pair choice among those three copies of one constant gives
    70.6% against its 66.9%: +3.7 points of pure chaos.
  - The per-pair oracle over all 100 constants (77.4%; 75.7% over the top five) is mostly that.
  - The damped bias (1, 3, 4) is not chaotic: 0.1% of pairs flip, because it stalls instead of
    sliding.

### 12.6 What it means, and what it does not rule out

- **On this drive, the kind of world does not change the best coefficients.**
  - Open country, lakes, a town, a city across the whole world and a coast all want the same
    undamped constant, within what 16 held-out worlds can resolve (an interval about 3 points
    wide a family).
  - A net that learned to tell them apart would gain nothing from it.
  - Nor would a net that told worlds apart: a constant per world, chosen on half its pairs, loses
    to the single constant.
- **So the learning claim cannot rest on the coefficient net choosing coefficients by place.** On
  Austin a constant per 375 m block adds −1.0 [−3.5, +1.2] (§12.1). Here a constant per family
  adds −0.1 [−1.3, +0.2], and a constant per world loses. Where to look next is the pre-registered
  answer: the escape behaviour, the stage manager, or the planner.
- **What B0 does not test: coefficients that change within an episode.**
  - A net reads its features every tick, so it could damp near a wall and coast in the open. No
    constant can do that, per family or per world.
  - The only bound here on that is the per-pair oracle. It is mostly chaos (§12.5): three copies
    of one constant, 0.1% apart, already give +3.7 points that way.
  - §10.5's undamped-centre net beat the centre constant by +1.7 [+0.0, +3.5] on held-out city
    scenes. That is the only measured sign of within-episode gain, and its interval touches 0.
  - A test of within-episode gain needs a net, not a constant grid: train on these families'
    train roles with `--reg-centre 1,0.375,0.0001`, and score it against that constant on their
    test roles (the multi-world training of
    [training-on-generated-worlds.md](training-on-generated-worlds.md)).
- **The bar the net has to clear is now this constant, not the bias.** (1, 0.375, 0.0001) beats
  the bias (1, 3, 4) by 14–30 points in every family. A trained net scored only against its
  untrained self would look like learning by moving its mean there (§10).

### 12.7 Caveats

- **The families are what libcvc's generator makes 600 m across.**
  - No dense city with water in it: one district core per 600 m (§12.2).
  - No soft ground: its grid is the default ontology's.
  - The relief is invisible to the 2-D drive except through the water.
  - Worlds of 1.2 km or more get two or more district cores and might rank constants
    differently. They were not tried.
- **One drive.** The seek drive with its 36 m carrot, 60 s, and no planner and no escape. With a
  planner's waypoints, or a longer horizon, the ranking could differ.
- **A coarse grid** (the Austin measurement's 100 constants). A family's best off the grid could
  differ from another's. The neighbours on the grid are within chaos of each other (§12.5), so a
  finer grid would mostly resolve chaos.
- **Paired terrain.** Member `i` of every family has the same noise field under it (§12.2). The
  families differ by what lies on that field, not by independent terrain.
- **Pairs are not checked for a route** (`family_headroom.py routes`: start and goal in one
  region of the grid where the SDF clears the robot's 3 m).
  - In `lakes`, 37.3% of pairs have no route, and 62% of pairs are reached by no constant. That
    lowers the level, not the comparison: every constant drives the same pairs. On the routed
    pairs (1, 0.375, 0.0001) reaches 51.1%.
  - Elsewhere 0.1–2.1% of pairs have no route. Of the pairs no constant reaches there, 0–12%
    have no route. The rest fail in the drive, not in the world: the seek drive has no planner
    and no escape, and that is where the remaining reach is (§12.6).
- **What was looked at first** is listed in §12.4. The bar was amended once before any result
  (§12.4), and the amendment only made passing easier. No family passes either form.

### 12.8 Files and commands

| file (`learning-validation/b0/`) | what |
|---|---|
| `b0_sweep.npz` | every pair's outcome for every constant: `clean`, `reached` (uint8) and `gap_dm` (the distance left, decimetres), each `[100, 20480]`; `abg` the grid; `pair_world`, `starts_m`, `goals_m`; the probes (`probe_clean`, `probe_gap_dm`: α up, then down, per probe); `meta` (JSON: every world's id, family, index, digest and blocked share, the splits' and families' ids, the drive) |
| `b0_sweep.log` | the sweep's log: each world's best constant and time; 1513 s wall on 8 processes at nice 19 |
| `b0_report.json`, `b0_report.md` | the report (§12.5) |
| `b0_routes.json` | which pairs have a route at all (§12.7) |

The families and splits are in [`experiments/families/`](../experiments/families/). The script is
[`experiments/learning_proof/family_headroom.py`](../experiments/learning_proof/family_headroom.py),
and its report is tested on synthetic sweeps in `tests/test_family_headroom.py`.

```bash
# a pycvc with libcvc's world identity (4.0.14 or later), from the cvcpkg catalog
cvcpkg install 'pycvc-cp312==4.0.14+cvc.1' --prefix $PREFIX
export PYTHONPATH=$PREFIX/lib/python3.12/site-packages:. LD_LIBRARY_PATH=$PREFIX/lib OMP_NUM_THREADS=1
F=experiments/families
python experiments/learning_proof/family_headroom.py sweep \
  --split $F/open.split.json --split $F/lakes.split.json --split $F/town.split.json \
  --split $F/city.split.json --split $F/shore.split.json \
  --worlds 32 --pairs 128 --seed 0 --jobs 8 --out b0_sweep.npz
python experiments/learning_proof/family_headroom.py report b0_sweep.npz --json b0_report.json
python experiments/learning_proof/family_headroom.py routes b0_sweep.npz --json b0_routes.json
```

Python 3.12 with torch 2.13 (CPU), numpy 2.5 and scipy (for `routes`). A world is made in under
a second and cached by its id (`$XDG_CACHE_HOME/grl-snam/worlds`). The 100 constants and four
probes drive on a world in about 40 s on one core. The report takes under a minute.

## 13. B2: nets trained on five world families

Pre-registered 2026-12-10, before any net was trained on the families: §13.1–§13.5 were committed
and pushed first, and the results (§13.6 on) came after. Experiment B2 of the plan for training on
generated worlds ([training-on-generated-worlds.md](training-on-generated-worlds.md)).

### 13.1 The question

B0 (§12) found one constant, (1, 0.375, 0.0001), best in all five families, and nothing gained by
choosing a constant per family or per world. So a coefficient net that chooses by the kind of
world it is in can at best match that constant. What B0 left untested (§12.6) is a net whose
coefficients change **within an episode**, with what it meets: damping near a wall and coasting
in the open, or pushing harder when it has stopped making progress. No constant can do that.

B2 asks: does a coefficient net trained on the five families' training worlds, reading its
clearance and where it is in the leg every tick, beat the best constant on the families' test
worlds?

### 13.2 The nets

- **`state`**: `sdf_nav.CoefMLP` with its five local inputs and four of the drive's state
  (`--state-inputs`, `sdf_nav.STATE_FEATS`):
  - the five local inputs: φ at the agent (its clearance), the carrot's distance, the goal's
    direction, and the goal direction against the wall normal (`sdf_nav.coef_feats`);
  - **progress**: the distance left to the goal over the leg's first (1 at the start, 0 at the
    goal);
  - **speed**: |v| over `vmax`;
  - **progress rate**: an exponential average, time constant 17 ticks (1 s), of each tick's
    progress toward the goal over `vmax · dt`. It is 1 at full speed straight at the goal, 0
    when stalled, negative when moving away: the drive's stage, cruising or stuck;
  - **time on the leg**: ticks over 1000.
  - The torch drives compute these (`sdf_nav.DriveState`): the trainer's task objective and the
    seek drive. libcvc's C++ drive does not, so a state net has no `.cvcnav` and is not scored on
    `sim_world`.
- **`base`**: the same recipe with the five local inputs only, the published layout. `sim_world`
  can drive it.
- **Both start at the best constant.** `--init-bias 1,0.375,0.0001` puts the output bias there,
  and `--reg-centre 1,0.375,0.0001` pulls the `reg` term toward it.
  - §10's undamped nets started at (1, 3, 4), the old bias. They settled at γ 0.03–0.05 and lost
    to their centre constant by 13 points on Austin (§10.4, §11).
  - Starting at the constant makes the step-0 net that constant, give or take a fresh
    initialisation's small dependence on its inputs (the last layer is not zeroed). A trained net
    can then beat the constant only by what it does with what it reads.

### 13.3 Training

- **The recipe:** §9's task objective (1000-tick legs, the BPTT window 7, the collision term's
  gradient), lr 3e-4, batch 128, horizon 28, 4000 steps. The instruments are on: `--history`,
  `--grad-terms-every 10`, a checkpoint every 200 steps (21 with step 0).
- **Seeds 0–4** for each net: 10 runs, each on one CPU thread at nice 19.
- **Worlds:** `--worlds` the five splits, read as one role (`worlds.SplitSet`). `--train-worlds 200`
  makes the training pool the first 200 members of each family's training role, 1000 worlds.
  Each step draws one of them by the run's seed. Both nets of a seed draw the same worlds.
  - *Amended before any net was trained*, in its own commit after this section's first: a drawn
    world is kept for **36 steps in a row** (`--world-steps 36`), 1008 ticks, so each row drives
    a whole 1000-tick leg on it, as §9's rows did on Austin.
  - Why: a row's leg continues only while its world's legs are kept in memory (32 worlds). With
    1000 worlds drawn one a step, nearly every step would start its rows from rest for 28 ticks.
    The state net would never see the late part of a leg, a stall included, in training. And the
    objective's preference from rest, for the damping reach does not want (§10.3), would rule.
  - So a run trains on about 111 worlds of the pool, a different 111 for each seed.
- **The pick:** `--validation-role validation --val-worlds 8 --val-pairs 640`.
  - 8 of each family's 100 validation worlds, drawn with `--val-seed 0` (40 worlds), 16 pairs each.
  - The seek drive for 1000 ticks. `best_heldout` is the checkpoint with the most clean reach
    there.
  - The 40 worlds drive in one batch: each world's rows sample its own field
    (`sdf_nav.StackedSDFField`) and go through the net in a call of their own (`sdf_nav.RowBlocks`).
    So each pair drives as on its world alone, bit for bit (`tests/test_state_net.py`).
- **The best constant was chosen on validation worlds** (B0's sweep), and the nets are picked on
  validation worlds. No test world is driven before the scoring below.

### 13.4 Scoring

- **Test worlds:** all 100 test worlds of each family (members 20000–20099), 500 worlds.
  - 64 pairs on each, drawn as `arms-eval --cases worlds` draws them: `worlds.world_pairs`, pair
    seed 777, 300–600 m apart, start and goal free.
  - 32,000 pairs in all.
- **Arms**, per net and training seed:
  - `trained`: the pick;
  - `untrained`: step 0;
  - `ownmean`: a constant at the pick's own mean (α, β, γ) on its 640 validation pairs: per pair
    the mean over its ticks, then the mean over the pairs.
  - Shared by both nets: **`best`**, (1, 0.375, 0.0001), B0's pick on validation worlds; and
    `bias`, (1, 3, 4), for reference.
- **Scorers:**
  - the seek drive, 1000 ticks (60 s), as the pick and `arms-eval --cases worlds` drive it;
  - libcvc's `sim_world`, 3000 ticks, as in §9.6 and §11: the deployed navigator (the carrot
    state machine with its wall-follow escape and its park at arrival) on nav's kinematic bicycle,
    with the map known. Only the `base` net's arms and the constants.
  - All arms on a world drive the seek drive in one batch (each net on its own rows, the field
    sampled per row). One arm a world, drawn at random, is driven alone again and must match bit
    for bit, or the scoring stops.
- **Austin**, the real-world test, never trained or picked on, scored once: 8,192 fresh pairs.
  - Test seeds 880000–880007, 1024 each, drawn as §11 drew its pairs (in the 16 held-out blocks
    of #182's split), so the levels compare with §11's.
  - The seek drive for 1000 ticks, and `sim_world` for 3000 ticks.
- **The metric:** clean reach (arrived, and never past the penetration threshold).

### 13.5 The analysis and the pass bar

- **A comparison** a − b is a paired difference per pair. For two arms of a net it is per seed,
  then averaged over the five seeds; against a constant, each seed's arm minus the constant. The
  point estimate is the mean over pairs.
- **The interval:** the 95% percentile interval over 2000 draws of a three-level bootstrap.
  Each draw resamples the five seeds, then each family's 100 test worlds within that family,
  then each drawn world's 64 pairs, all with replacement.
  (`experiments/learning_proof/b2_family_training.py report`.)
- **The pass bar (primary):** `state` `trained` − `best`, clean reach on the seek drive over the
  500 test worlds. It passes if the mean is above 0 and the interval's lower end is above 0.
- **Also reported, with intervals and no bar:**
  - for each net: `trained` − `untrained`; `trained` − `ownmean` (a gain from what the net reads,
    or only from where its mean moved); `untrained` − `best` (a control: about 0 if the start is
    the constant); `ownmean` − `best`;
  - `base` `trained` − `best`, and `state` `trained` − `base` `trained` (do the state inputs
    add?);
  - each of these per family;
  - on `sim_world`, the `base` net's;
  - on Austin, the same on both scorers (`state` on the seek drive only);
  - `grl-snam learn-report` on each run's history, with an arms table per run
    (`grl_snam.arms/v1`: `trained`, `untrained`, `constant` = the own-mean constant, `best`).
- **If the bar is not met:** on this drive, a coefficient net that sees its clearance and its
  progress through the leg does not beat the best constant. Where the next learned part should be
  is read off the test pairs the best constant does not reach
  (`b2_family_training.py routes`):
  - no route at the robot's 3 m clearance (start and goal in different free regions): no
    navigator can reach them;
  - a route, and `sim_world`'s navigator reaches them with the best constant: the escape
    behaviour, and the stage manager that switches to it;
  - a route, and neither reaches them: the planner.

  The largest of the three, among the pairs with a route, names the next part to learn.
- **Seen before this was written:**
  - the families, their grids and B0's results (validation worlds, constants only);
  - smoke runs, to time and check the code, on training-range members only: members 1–4,
    9000–9002 and 9100–9101 of each family, in scratch splits;
  - the 1000 training worlds, the 40 pick worlds and the 500 test worlds were made and cached,
    not driven.

  No net was trained on the families, and no net drove a validation or test world.
- **Not run: libcvc's native trainer** (`coef_trainer`, WORLD_IDENTITY WI5). It trains on a split's
  worlds, but its output bias is fixed at (1, 3, 4), it has no `reg` centre and no task objective,
  so it cannot start at the best constant or train this recipe. A native arm would test a
  different learner from a start 14–30 points behind the constant (§12.5).

### 13.6 The answer

Run 2026-12-10 on `exp/b2-family-training` at 979a8f1 (training) and ea88589 (scoring: the same
code with the `final` arm added to the report), with pycvc 4.0.15+cvc.1 from the cvcpkg catalog
(libcvc v4.0.15).

**A null. The bar is not met: the state net's pick minus the best constant is +0.11 points
[−0.23, +0.45] of clean reach on the 500 test worlds.** Training did not make a net that beats
the constant; it made nets that lose to it, and the held-out pick refused every one of them.

- **Every run's pick is step 0**, on both nets and all five seeds. No checkpoint after the
  untrained net reached more on the 40 validation worlds. So `trained` is `untrained`: the
  comparison above is the step-0 net, a fresh initialisation around the constant, against the
  constant. It ties it, as the control says it should (§13.5).
- **What training made loses by 12 to 17 points.** The last checkpoint (step 4000), scored as a
  descriptive arm: the `state` net −16.7 [−17.5, −15.9]*, the `base` net −12.1 [−13.3, −11.1]*,
  on every seed and in every family.
- **The objective and the task point opposite ways.** On the validation worlds the objective's
  goal term falls by a fifth to two thirds while clean reach falls 11–19 points (§13.7). The
  state nets do change their coefficients within the episode: their final nets damp later in a
  leg (γ 0.001–0.006 at a leg's first tick, 0.098 on average along the test drives) and stiffen the
  spring. That is what the objective's 1.7 s windows pay for, and it costs reach in 60 s.
- **The rest of the pre-registered comparisons are nulls too.** No interval excludes 0 except
  the `final` arms' (table below). The two nets tie each other: `state` − `base`, both picks,
  +0.29 [−0.02, +0.60].
- **`sim_world`** (libcvc's navigator, the `base` net): the pick − best −0.04 [−0.37, +0.29]. There
  the coefficients hardly matter: the old bias (1, 3, 4) is 2.9 points behind the best constant
  (22.4 on the seek drive), and the final net ties it (+0.16 [−0.31, +0.60]).
- **Austin**, 8,192 fresh pairs: the same. The state net's pick − best: +0.29 [−0.35, +0.94]
  on the seek drive. The base net's pick − best: −0.03 on the seek drive, −0.06 on `sim_world`.
  The final nets: −18.4* (`state`) and −13.7* (`base`) on the seek drive.
- **Where next (the pre-registered reading): the planner.** Of the 10,890 test pairs the best
  constant does not reach, 21% have no route at the robot's clearance. Of the rest, `sim_world`'s
  escape reaches 24% with the same constant, and 76% neither reaches. The city is the exception:
  there the escape reaches 55% of the misses (§13.10).

### 13.7 The training

![learning curves, state net](learning-validation/b2/state/curves.png)

Held-out numbers are on the 640 validation pairs (40 worlds) at each checkpoint:

| net | seed | pick | held-out loss, 0 → 4000 | goal term, 0 → 4000 | clean reach %, 0 → 1000 → 4000 | gap left m, 0 → 4000 | (α, β, γ) on the probe at 4000 | α spread, 0 → 4000 | worst pre-clip grad norm, clipped steps |
|---|---|---|---|---|---|---|---|---|---|
| `state` | 0 | 0 | 0.59 → 0.30 | 0.44 → 0.15 | 68.4 → 54.7 → 50.0 | 83 → 125 | (0.27, 2.16, 0.001) | 0.01 → 0.19 | 26.9, 2 |
| `state` | 1 | 0 | 0.59 → 0.31 | 0.43 → 0.14 | 66.6 → 55.9 → 50.8 | 86 → 124 | (0.31, 2.37, 0.002) | 0.01 → 0.19 | 10.4, 1 |
| `state` | 2 | 0 | 0.60 → 0.32 | 0.41 → 0.15 | 67.2 → 54.5 → 49.7 | 85 → 127 | (0.23, 2.19, 0.002) | 0.03 → 0.20 | 18.7, 5 |
| `state` | 3 | 0 | 0.59 → 0.30 | 0.45 → 0.15 | 68.6 → 55.8 → 49.2 | 82 → 128 | (0.41, 2.20, 0.002) | 0.02 → 0.22 | 116.6, 2 |
| `state` | 4 | 0 | 0.60 → 0.34 | 0.42 → 0.17 | 66.4 → 52.8 → 49.4 | 85 → 126 | (0.40, 1.98, 0.006) | 0.02 → 0.24 | 107.0, 3 |
| `base` | 0 | 0 | 0.59 → 0.54 | 0.41 → 0.27 | 68.3 → 53.9 → 54.4 | 83 → 117 | (0.84, 0.69, 0.024) | 0.02 → 0.31 | 48.3, 2 |
| `base` | 1 | 0 | 0.56 → 0.57 | 0.40 → 0.27 | 69.5 → 51.7 → 55.5 | 82 → 115 | (0.88, 0.76, 0.058) | 0.02 → 0.51 | 4.0, 0 |
| `base` | 2 | 0 | 0.56 → 0.56 | 0.39 → 0.32 | 66.9 → 53.6 → 52.7 | 87 → 120 | (0.97, 0.64, 0.056) | 0.01 → 0.45 | 25.8, 4 |
| `base` | 3 | 0 | 0.56 → 0.57 | 0.36 → 0.30 | 68.6 → 53.1 → 54.8 | 84 → 116 | (0.92, 0.66, 0.065) | 0.02 → 0.52 | 31.7, 3 |
| `base` | 4 | 0 | 0.58 → 0.60 | 0.46 → 0.29 | 66.7 → 53.0 → 55.9 | 82 → 115 | (0.94, 0.81, 0.047) | 0.03 → 0.36 | 18.3, 1 |

- **Held-out reach falls from the first checkpoint on**, on every run: by 11–18 points at step
  1000, and by 16–19 (`state`) or 11–14 (`base`) at step 4000. The pick is step 0 everywhere.
- **The objective improves while reach falls.** The held-out goal term falls from 0.41–0.45 to
  0.14–0.17 (`state`), or from 0.36–0.46 to 0.27–0.32 (`base`). The gap left at the end of a drive grows from about
  84 m to 115–128 m. The goal term scores the progress made in 1.7 s, and a stiffer spring makes
  more of it, but more agents stall before they arrive.
- **The two nets go different ways from the same start.**
  - `state`: the barrier weakens and the spring stiffens: (α, β) from (1.0, 0.375) to
    (0.2–0.4, 2.0–2.4) on the probe, a leg's first tick at rest, where γ stays at 0.001–0.006.
    Along the test drives its γ averages 0.098: it damps later in the leg, which it can only do
    by reading its state.
  - `base`: the spring stiffens less (β 0.64–0.81) and it damps everywhere (γ 0.02–0.07 on the
    probe, 0.12 along the test drives), as §10.3's undamped nets did.
- **The trainer is stable.** The worst pre-clip gradient norm is 4–117; 0–5 of 4000 steps clip.
  The heads' spread across the probe grows from 0.01–0.03 to 0.19–0.52: the nets come to vary
  their coefficients with what they see.
- **`learn-report` says the same** (`learn_report_*.txt`, the five runs and their arms tables):
  - `state`: the held-out objective, its goal term and its collision term are lower at step 4000
    than at step 0 (PASS: −0.28, −0.28, −0.03). The held-out fitness, clean reach on the
    validation worlds, is 17.6 points lower [−18.6, −16.5] (FAIL).
  - `base`: only the goal term improves (−0.11, PASS); the collision and `reg` terms get worse,
    and the fitness is 13.3 points lower (FAIL).
  - `selection:not-untrained` fails for both: every pick is the untrained net.
  - Its test claims, pairs nested in worlds and pooled over the runs, are §13.8's: `state`
    trained − best +0.11 [−0.24, +0.45] points, trained − own-mean +0.01.

### 13.8 The test worlds

Clean reach %, mean over the five seeds (each net) on the 32,000 test pairs:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| **best** (1, 0.375, 0.0001) | **66.0** | 87.7 | 30.0 | 67.5 | 72.5 | 72.1 |
| bias (1, 3, 4) | 43.6 | 65.5 | 16.1 | 46.1 | 45.5 | 44.8 |
| `state` trained (= untrained) | 66.1 | 87.8 | 30.1 | 67.5 | 72.4 | 72.5 |
| `state` own-mean constant | 66.1 | 88.0 | 30.1 | 67.5 | 72.5 | 72.2 |
| `state` final (step 4000) | 49.3 | 63.1 | 21.2 | 54.0 | 53.9 | 54.3 |
| `base` trained (= untrained) | 65.8 | 88.0 | 29.8 | 67.1 | 71.9 | 72.1 |
| `base` own-mean constant | 65.9 | 88.1 | 29.8 | 67.1 | 72.2 | 72.4 |
| `base` final (step 4000) | 53.9 | 72.5 | 22.5 | 55.6 | 59.3 | 59.4 |

The levels agree with B0's on validation worlds (§12.5: 68.5% for the best constant, and the
same order of families).

The pre-registered comparisons, clean reach on the seek drive, points [95% CI]; `*` excludes 0:

| comparison | `state` | `base` |
|---|---|---|
| **trained − best (the bar, `state`)** | **+0.11 [−0.23, +0.45]** | −0.18 [−0.58, +0.20] |
| trained − untrained | 0 (the same net) | 0 (the same net) |
| trained − own-mean constant | +0.01 [−0.26, +0.29] | −0.13 [−0.42, +0.14] |
| untrained − best (control) | +0.11 [−0.23, +0.45] | −0.18 [−0.58, +0.20] |
| own-mean constant − best | +0.10 [−0.26, +0.45] | −0.05 [−0.41, +0.31] |
| *final − best (not pre-registered)* | −16.67 [−17.51, −15.88]* | −12.11 [−13.29, −11.09]* |
| *final − untrained (not pre-registered)* | −16.78 [−17.59, −16.01]* | −11.93 [−13.13, −10.86]* |

- Per seed, `state` trained − best is +0.09, +0.19, +0.14, +0.04 and +0.06. The step-0 nets and
  the constant differ on 7.7% of pairs, about the chaos of §12.5 (5.5% for a 0.1% change in α).
- **Per family** (`state` trained − best): `city` +0.08 [−0.86, +1.03], `lakes` +0.07
  [−0.49, +0.62], `open` +0.03 [−0.69, +0.69], `shore` −0.12 [−0.89, +0.66], `town` +0.48
  [−0.35, +1.26]. No family's interval excludes 0, for either net.
- The `final` nets lose in every family. `state` loses most in the `city` (−24.6*) and least in
  `lakes` (−8.8*), where the constant reaches least.
- `state` trained − `base` trained: +0.29 [−0.02, +0.60].

### 13.9 `sim_world` and Austin

**`sim_world` on the test worlds** (3000 ticks, the `base` net and the constants):

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| best (1, 0.375, 0.0001) | 62.3 | 77.8 | 28.8 | 67.0 | 68.6 | 69.2 |
| bias (1, 3, 4) | 59.4 | 73.0 | 27.7 | 64.8 | 65.1 | 66.6 |
| `base` trained (= untrained) | 62.2 | 77.5 | 28.9 | 66.9 | 68.6 | 69.3 |
| `base` own-mean constant | 62.2 | 77.5 | 28.8 | 66.9 | 68.6 | 69.2 |
| `base` final (step 4000) | 62.4 | 77.3 | 29.2 | 67.2 | 68.9 | 69.5 |

- trained − best −0.04 [−0.37, +0.29]; trained − own-mean +0.05 [−0.21, +0.30]; *final − best
  +0.16 [−0.31, +0.60]*. No family's interval excludes 0.
- On libcvc's navigator the coefficients matter little: its state machine, its wall-follow
  escape and the bicycle's limits decide most outcomes. The constants are 2.9 points apart here
  and 22.4 on the seek drive, and the final net, 12 points down on the seek drive, ties.
- `sim_world` reaches fewer of these pairs than the seek drive with the same constant (62.3%
  against 66.0%): the bicycle cannot turn as the point does.

**Austin**, 8,192 fresh pairs (test seeds 880000–880007). Each pair is a unit; the bootstrap
resamples the seeds, then the pairs:

| comparison | seek drive, `state` | seek drive, `base` | `sim_world`, `base` |
|---|---|---|---|
| level of best (1, 0.375, 0.0001) | 56.3% | 56.3% | 54.4% |
| level of bias (1, 3, 4) | 28.2% | 28.2% | 51.4% |
| trained − best | +0.29 [−0.35, +0.94] | −0.03 [−0.63, +0.53] | −0.06 [−0.59, +0.45] |
| trained − own-mean constant | +0.26 [−0.21, +0.71] | −0.10 [−0.54, +0.30] | +0.01 [−0.42, +0.44] |
| own-mean constant − best | +0.03 [−0.59, +0.66] | +0.08 [−0.52, +0.64] | −0.08 [−0.61, +0.43] |
| *final − best (not pre-registered)* | −18.42 [−19.32, −17.54]* | −13.69 [−14.76, −12.68]* | +0.36 [−0.41, +1.16] |

The levels match §11's on other pairs of the same blocks: (1, 0.375, 0.0001) 56.2% on the seek
drive and 54.1% on `sim_world`; its untrained net, about the bias, 27.8% and 51.1%.

### 13.10 Where the reach left is

`b2_family_training.py routes`, on the 10,890 test pairs (34.0%) the best constant does not reach
on the seek drive:

| family | best's clean reach | missed pairs | no route at 3 m | a route; `sim_world` reaches it | a route; neither reaches it |
|---|---|---|---|---|---|
| all | 66.0% | 10,890 | 21.2% | 18.8% | **60.0%** |
| `city` | 87.7% | 786 | 0.1% | **55.0%** | 44.9% |
| `lakes` | 30.0% | 4,478 | 48.7% | 5.8% | 45.5% |
| `open` | 67.5% | 2,081 | 3.9% | 21.3% | **74.8%** |
| `shore` | 72.5% | 1,757 | 1.9% | 25.3% | **72.8%** |
| `town` | 72.1% | 1,788 | 0.4% | 26.2% | **73.3%** |

- **The pre-registered reading names the planner.** Among the missed pairs with a route, `sim_world`'s
  navigator, which adds the escape and the stage manager that switches to it, reaches 24%
  with the same constant. Neither reaches 76%. Those pairs need a route around what lies between
  start and goal, which neither drive plans.
- **In the city the escape comes first**: it reaches 55% of the misses there. Streets make traps
  a wall-follow gets out of. In open country, at the shore and in the town, water and blocks
  need a route.
- **Lakes are mostly unreachable**: half the misses there have no route at the robot's 3 m
  clearance, as B0 found (§12.7).
- `sim_world` also misses some pairs the seek drive reaches (it is a bicycle), so "`sim_world`
  reaches it" counts what its escape and stage manager add net of its plant.

So the next learned part, by this test, is a **planner**: waypoints the coefficient net follows
on these worlds, scored against the same constant. The escape behaviour is second, first in
the city. A coefficient net alone has nothing left to win on this drive that a constant does
not already have: B0 showed it for per-family and per-world choices, and B2 for choices within
the episode, by the only trainer GRL-SNAM has. B3, an objective over the whole leg, would tell
whether a better objective changes the last part.

### 13.11 Caveats

- **One objective.** Both nets trained on §9's task objective, as pre-registered. Its goal term scores
  progress in 1.7 s windows. B2 shows again what §10.3 saw, more starkly: it pays for a stiffer
  spring and, in the 5-input net, for damping, which the 60 s drive does not want. A null here is a
  null for this trainer on this drive. It is not yet one for every way to train a net that reads
  its state: B3's objective over the whole leg is the test of that.
- **The picks are step 0, so `trained` is `untrained`.** Every comparison of `trained` is that of
  the step-0 net, a fresh initialisation around the best constant. What training made is the
  `final` arm, scored but not pre-registered.
- **The state inputs are torch-only.** `sim_world` cannot drive a state net, so on libcvc's
  navigator only the 5-input net is scored.
- **The families are B0's** (§12.7): 600 m worlds, one district core where there is water, no soft
  ground, the relief invisible to the 2-D drive except through the water.
- **Training saw about 111 of the 1000-world pool per seed**, 36 steps on each (§13.3).
- **Austin's pairs are drawn as §11 drew them**, in the 16 held-out blocks of #182's split. None of
  the B2 nets saw Austin at all, so all of it is held out; the blocks only keep the levels
  comparable with §11's.

### 13.12 Files and commands

| file (`learning-validation/b2/`) | what |
|---|---|
| `{state,base}/seed{0..4}.history.jsonl.gz` | each run's learning history (§13.7) |
| `{state,base}/curves.{json,png}` | the learning curves (`learning_curves.py`) |
| `ownmean.json` | each run's pick step and own-mean constant, on its validation pairs |
| `b2_seek.json`, `b2_native.json` | the test worlds' report (§13.8, §13.9): levels, and every comparison with its interval, per seed and per family |
| `b2_austin_seek.json`, `b2_austin_native.json` | Austin's (§13.9) |
| `b2_routes.json` | where the reach left is (§13.10) |
| `learn_report_{state,base}_seek.{json,txt}`, `learn_report_base_native.{json,txt}` | `grl-snam learn-report` on each net's five histories and arms tables |
| `pairs.npz` | every arm's clean reach (and reach) per test pair on both scorers (`seek_*`, `native_*`: `[arms, 32000]`, uint8, arm names in `*_arms`), each pair's world (`pair_world`), start and goal in metres, Austin's per pair (`austin_*`), and `meta` (each world's id, family, index, digest and blocked share; the arms' specs; the drive) |

The arms tables for `learn-report` (`grl_snam.arms/v1`, about 23 MB each) are not committed; the
`report --arms-dir` line below writes them.

```bash
# pycvc with libcvc v4.0.15 from the cvcpkg catalog; torch 2.13 (CPU) in its own venv
cvcpkg install 'pycvc-cp312==4.0.15+cvc.1' --prefix $PREFIX
export PYTHONPATH=$PREFIX/lib/python3.12/site-packages:. LD_LIBRARY_PATH=$PREFIX/lib OMP_NUM_THREADS=1
F=experiments/families; X=experiments/learning_proof/b2_family_training.py
SPLITS="--split $F/open.split.json --split $F/lakes.split.json --split $F/town.split.json --split $F/city.split.json --split $F/shore.split.json"
WORLDS=${SPLITS//--split/--worlds}

# the worlds, once (1540: the pool, the pick's 40, the 500 test worlds)
python $X worlds $SPLITS --train-worlds 200 --val-worlds 8 --val-seed 0 --test --cache $CACHE --jobs 8

# 13.3, for NET in state base (--state-inputs for state) and s in 0..4
grl-snam train $WORLDS --train-worlds 200 --world-steps 36 --role train --validation-role validation \
  --val-worlds 8 --val-seed 0 --val-pairs 640 --val-ticks 1000 -o runs/$NET/seed$s/coef_sdf.pt \
  --steps 4000 --seed $s --threads 1 --device cpu --history runs/$NET/seed$s/history.jsonl \
  --checkpoint-every 200 --grad-terms-every 10 --reg-centre 1,0.375,0.0001 \
  --init-bias 1,0.375,0.0001 [--state-inputs] --world-cache $CACHE

# 13.4: own-mean constants, then 20 chunks a scorer (25 worlds each), every arm
python $X ownmean $SPLITS --run runs/$NET/seed$s --cache $CACHE --json ownmean.$NET.$s.json
python $X score $SPLITS --scorer seek --chunk $k --chunks 20 --cache $CACHE \
  --arm best=const:1,0.375,0.0001 --arm bias=const:1,3,4 \
  --arm $NET.trained.$s=runs/$NET/seed$s/coef_sdf.best_heldout.pt \
  --arm $NET.untrained.$s=runs/$NET/seed$s/coef_sdf.step000000.pt \
  --arm $NET.ownmean.$s=const:A,B,G --arm $NET.final.$s=runs/$NET/seed$s/coef_sdf.pt ... \
  --out score/seek/$k.npz          # --scorer native: the base arms and the constants only
# Austin: §11's harness on new test seeds
python experiments/learning_proof/b1_power.py score --sdf $AUSTIN/nav_sdf.npz --runs $R182 \
  --scorer seek --test-seed $t --arm ... --out austin/seek/$t.npz   # t in 880000..880007

# 13.5
python $X report score/seek --json b2_seek.json --arms-dir arms
python $X report score/native --json b2_native.json --arms-dir arms
python $X report austin/seek --austin --json b2_austin_seek.json
python $X routes --seek score/seek --native score/native --cache $CACHE --json b2_routes.json
grl-snam learn-report runs/state/seed*/history.jsonl --arms arms/state.seed0.seek.arms.json \
  --arms arms/state.seed1.seek.arms.json ... --arms arms/state.seed4.seek.arms.json --json learn_report_state_seek.json
```

`$R182` is §9's runs directory, read for its held-out blocks and physics, as §11 did. Each
training run took about 73 minutes on one thread at nice 19, ten at once on the 32-core box
under other load. The scoring took 91 minutes on 12 processes; a seek chunk drives every arm on a
world in one batch (about 50 s a world for 42 arms), and `sim_world` steps on one thread (its
default, a thread pool a tick, gives the same outcomes seven times slower).

## 14. B3: a net trained on the whole leg

Pre-registered 2026-12-11, before any net was trained on the leg objective and before the gate
(§14.4) was computed: §14.1–§14.7 were committed and pushed first, and the results (§14.8 on) came
after. Experiment B3, the other lever §13.10 names beside the planner: an objective the net can
improve reach with.

### 14.1 The question

B2's nets trained on §9's task objective from the best constant, and every one lost reach (§13.7).
The objective's goal term fell (`state`: 0.43 → 0.15 on the validation pairs) while clean reach
fell 11–19 points, and the final nets lost 12–17 points on the test worlds. The task objective
scores the progress made in each 28-tick window (1.7 s), and its gradient runs back at most 7
ticks. That pays for a stiff spring, and for damping late in a leg; reach in 60 s wants neither
(§10.3, §13.7).

B3 asks: trained on an objective scored over the whole leg, from the best constant, does the
coefficient net that reads its state beat that constant on the families' test worlds?

### 14.2 The leg objective

`grl-snam train --objective leg` ([`grl_snam/tools/train_leg.py`](../grl_snam/tools/train_leg.py)):

- **The drive is the pick's and the test's.** Each training pair is driven by the seek drive as
  the held-out pick and the test worlds drive it: 1000 ticks (60 s), 3 substeps, the 36 m carrot,
  arrival within 15 m, the 20 m frame. Pairs are drawn as the validation and test pairs are
  (`worlds.world_pairs`: start and goal free, 300–600 m apart).
- **`leg`**, per pair: 0 for a clean arrival (arrived, and no penetration tick). A miss costs
  `0.5 + 0.5 · min(r_T / r_0, 1)`, with `r` the distance to the goal beyond the 15 m of arrival,
  at the end (`r_T`) and at the start (`r_0`). A miss costs at least half an arrival, and more the
  further from the goal it ends. A drive that penetrates is a miss.
- **`reg`**: B2's, the mean over the ticks driven of the squared distance of (α, β, γ) from the
  centre (1, 0.375, 0.0001).
- **`loss = leg + 0.1 reg`**, the mean over the pairs. There is no collision term: penetration is
  in the leg term.

### 14.3 Its gradient: evolution strategies

`grl-snam train`'s trainer cannot follow this objective.

- The gradient through a 1000-tick leg is the derivative of a chaotic map. Near walls it grows
  about 1.65× a tick (§8.1), which is why the trainer truncates the backward every 7 ticks.
- Truncated at 7 ticks, a per-leg progress term has the gradient of the per-window one: each
  window's progress, reweighted. The objective would change and its gradient would not.

So B3 estimates the gradient of the loss smoothed over the net's weights, by evolution strategies
(Salimans et al. 2017, *Evolution strategies as a scalable alternative to reinforcement
learning*):

- each step draws 48 directions `ε` (a standard normal draw for each weight, from the run's seed);
- the net drives at `θ`, at `θ + σε` and at `θ − σε`: 97 members, all on the same 256 pairs (16
  training worlds, 16 pairs on each);
- the 96 perturbed losses are replaced by their centred ranks `u`, and the gradient estimate is
  `Σ (u⁺ − u⁻) ε / (96 σ)`;
- Adam takes the step, at learning rate 0.03, with no clip.

The members drive in one batch on the GPU (`train_leg.population_drive`). Every world's rows
sample its field in one `grid_sample` (the family worlds share a grid). Each member's rows go
through its own weights in one batched matmul a layer. A tick of the drive is captured once as a
CUDA graph and replayed (`sdf_eval.seek_drive(graph=True)`; the same kernels, so the same numbers
as the eager drive, `tests/test_leg_objective.py`). The batch rounds otherwise than the net's own
forward, so the centre member equals the net only to float precision. The held-out pick drives
the net itself (B2's `RowBlocks` drive) on the same GPU.

**σ, from a pilot on training worlds only** (`b3/pilot/pilot1.json`). A net at the best constant
and 48 fixed directions. Each direction is driven at `±σ` on two independent sets of 256 pairs,
on 32 different worlds of the training pool. The table shows how far the two sets agree on which
way each direction moves the leg term: the correlation of the antithetic differences and the
cosine of the two gradient estimates. Beside it is what the perturbed members cost.

| net | σ | leg: Pearson r | leg: Spearman ρ | cosine of the two gradient estimates | β's spread across the members | members' clean reach, set A / B | the centre's, A / B |
|---|---|---|---|---|---|---|---|
| `state` | 0.01 | +0.10 | +0.14 | +0.09 | 0.004 | 70.8% / 77.1% | 70.3% / 77.7% |
| `state` | 0.03 | +0.20 | +0.16 | +0.15 | 0.014 | 71.0% / 77.0% | 70.3% / 77.7% |
| `state` | 0.1 | +0.39 | +0.29 | +0.22 | 0.061 | 70.1% / 76.0% | 70.3% / 77.7% |
| `state` | 0.3 | +0.99 | +0.99 | +0.97 | 1.158 | 45.0% / 47.9% | 70.3% / 77.7% |
| `base` | 0.01 | +0.31 | +0.31 | +0.39 | 0.005 | 71.1% / 76.8% | 71.1% / 75.4% |
| `base` | 0.03 | +0.24 | +0.30 | +0.33 | 0.016 | 70.6% / 76.7% | 71.1% / 75.4% |
| `base` | 0.1 | +0.26 | +0.25 | +0.17 | 0.077 | 69.4% / 75.8% | 71.1% / 75.4% |
| `base` | 0.3 | +0.99 | +0.98 | +0.98 | 1.402 | 46.6% / 49.7% | 71.1% / 75.4% |

- At σ 0.3 the sets agree almost perfectly, but only because the members are wrecked: β varies
  by 1.2–1.4 across them, and they reach 45–50% against the centre's 70–77%. The estimate then
  points back to the centre.
- **σ = 0.1** for both nets. The two sets agree (the correlation is +0.39 and +0.26), and the
  members cost the centre 0.2–1.7 points of reach.

**The learning rate, from a second pilot on training-range worlds only** (`b3/lrpilot/`). The
`state` net, seed 100, 60 steps at σ 0.1, picked as §14.5 picks but on members 9000–9007 of each
family's training range (scratch splits; no validation or test world):

| learning rate | held-out clean reach, steps 0 → 10 → 20 → 30 → 40 → 50 → 60 | leg term, 0 → 60 | reg, 60 |
|---|---|---|---|
| 0.003 | 69.2 → 68.6 → 69.8 → 70.0 → 70.3 → 69.7 → 68.4 | 0.238 → 0.244 | 0.0006 |
| 0.01 | 69.2 → 70.6 → 70.2 → 69.1 → 70.0 → 70.3 → 71.4 | 0.238 → 0.225 | 0.0035 |
| 0.03 | 69.2 → 70.5 → 71.4 → 71.6 → 72.5 → 72.8 → 72.2 | 0.238 → 0.215 | 0.0360 |

- At 0.003 nothing moves. At 0.01 held-out reach rises about 2 points by step 60, and at 0.03 about 3.5
  points by step 50, with the leg term falling 0.238 → 0.215. On 640 pairs a paired difference has a
  standard error of about 1 point (8% of pairs flip on chaos alone, §13.8), so the rise at 0.03 is
  beyond noise and steady from step 10 on. It is one seed, on training-range worlds.
- **Learning rate 0.03, and 300 steps** (each step 256 whole legs for 97 members), a checkpoint
  every 15. At 0.03 the net moves away from the centre (reg 0.0016 → 0.036 on the held-out pairs);
  the pick keeps the best checkpoint if it later overshoots.

### 14.4 The gate: does the leg objective rank constants as clean reach does?

Before any training (`b3_leg_objective.py gate`), on B0's sweep: 100 constants on 20,480 pairs of
160 validation worlds, driven by the seek drive (§12.3). B0 recorded each pair's clean reach and
the distance left at the end, so each constant's leg term needs no new drive.

- **The gate:** Spearman's ρ between each constant's mean leg term (negated) and its clean reach,
  over the 100 constants. It passes above 0.8. **If it does not pass, B3 stops there and reports
  it; no net is trained.**
- **Also reported, with no bar:**
  - ρ for the whole loss. The reg term ranks constants by their distance from the centre, not by
    reach.
  - ρ for per-leg progress alone (`1 − r_T / r_0`).
  - ρ for §9's task objective on the same pairs, its goal term and its loss from rest (28 ticks,
    as B2's held-out objective was computed). This is what the gate would say of the objective B2
    trained on.

### 14.5 The nets and the training

- **Nets:** B2's `state` and `base` (§13.2), both starting at the best constant (`--init-bias
  1,0.375,0.0001`), with the reg centre there (`--reg-centre 1,0.375,0.0001`). Seeds 0–4: 10
  runs.
- **Worlds:** `--worlds` the five splits, `--train-worlds 200`: B2's pool of 1000 training worlds.
  Each step draws 16 of them without replacement (by the run's seed), and 16 pairs on each (by
  the run's seed and the step). `--world-steps` has no use here: every pair is a whole leg.
- **Steps:** 300, a checkpoint every 15 (21 with step 0), with the instruments on
  (`--history`).
- **The pick:** B2's. `--validation-role validation --val-worlds 8 --val-seed 0 --val-pairs 640
  --val-ticks 1000`: the 40 validation worlds and 640 pairs B2 picked on, the seek drive, the
  most clean reach. At each checkpoint the history also records the leg objective's terms on
  those pairs (`obj_*`) and §9's task objective's (`task_*`).
- **The command**, for `NET` in `state` (with `--state-inputs`) and `base`, and `s` in 0–4:

  ```bash
  grl-snam train $WORLDS --train-worlds 200 --role train --validation-role validation \
    --val-worlds 8 --val-seed 0 --val-pairs 640 --val-ticks 1000 -o runs/$NET/seed$s/coef_sdf.pt \
    --steps 300 --seed $s --threads 1 --device cuda --history runs/$NET/seed$s/history.jsonl \
    --checkpoint-every 15 --reg-centre 1,0.375,0.0001 --init-bias 1,0.375,0.0001 [--state-inputs] \
    --world-cache $CACHE --objective leg --lr 0.03 --es-pairs 48 --es-sigma 0.1 \
    --es-worlds 16 --es-legs 16 --es-device cuda
  ```

### 14.6 Scoring

§13.4's, unchanged, on the CPU: the same 500 test worlds and 32,000 pairs (pair seed 777) on the
seek drive; the `base` net's arms and the constants on `sim_world` (3000 ticks); Austin's 8,192
pairs (test seeds 880000–880007) on both. B2 scored the same pairs, so B3's nets and B2's compare
pair by pair. The arms for each net and seed are `trained` (the pick), `untrained` (step 0),
`ownmean` (a constant at the pick's own mean on its validation pairs) and `final` (the last
step); `best` (1, 0.375, 0.0001) and `bias` (1, 3, 4) are shared. The metric is clean reach.

### 14.7 The analysis and the pass bar

- **As §13.5:** a comparison is a paired difference per pair. The interval is the 95% percentile
  interval of the three-level bootstrap (the seeds, then each family's test worlds, then each
  drawn world's 64 pairs), over 2000 draws (`b2_family_training.py report`).
- **The pass bar (primary):** `state` `trained` − `best`, clean reach on the seek drive over the
  500 test worlds. It passes if the mean is above 0 and the interval's lower end is above 0.
- **Also reported, with intervals and no bar:**
  - §13.5's list: for each net `trained` − `untrained`, `trained` − `ownmean`, `untrained` −
    `best` and `ownmean` − `best`; `base` `trained` − `best`; `state` − `base`; each per family;
    `sim_world` for `base`; Austin on both scorers;
  - `final` − `best`;
  - whether training descends the leg objective on the validation pairs (`learn-report` on each
    run's history).
- **If the bar is not met:** an objective scored over the whole leg, followed by its smoothed
  gradient, does not make a coefficient net that beats the best constant on this drive either.
  B2's `routes` already reads where the remaining reach is: the planner, then the escape.
- **Seen before this was written:**
  - B0's results (constants on validation worlds) and B2's (§13);
  - smoke runs of the trainer on training-range members only (members 1–20 and 9000–9001 of each
    family, in scratch splits);
  - the σ pilot above, on 32 worlds of the training pool;
  - the learning-rate pilot above, on training-range members.

  No net trained on the leg objective has driven a validation or test world, and the gate had
  not been computed.

### 14.8 The answer

Run 2026-12-11 on `exp/b3-leg-objective`, with pycvc 4.0.15+cvc.1 from the cvcpkg catalog (libcvc
v4.0.15), as B2.

- **Training ran at 80944f1.** That is the pre-registration's objective and settings. 80944f1 only
  frees the GPU's memory between drives (§14.13).
- **Scoring ran at 82e001d (the state pass) and 4460523 (the base pass)**, on the CPU, with
  §13.4's code; `b2_family_training.py` is the same at both.

**The bar is met. The state net's pick beats the best constant by +5.62 points of clean reach
[+5.07, +6.18] on the 500 test worlds.** It does so on every seed (+5.4 to +6.0) and in every
family (+4.9 to +6.6, every interval above 0). On these test worlds every net before it tied the
best constant at best (B2, §13.8).

- **It is not the mean.** A constant at the pick's own mean coefficients is worse than the best
  constant: −1.70 [−2.99, −0.44]*. The pick beats that constant by +7.32 [+6.02, +8.69]*. The
  gain is in how the net changes its coefficients within a leg, which no constant can do.
- **Austin**, a real map no net saw, 8,192 fresh pairs: the pick − best is +5.09 [+4.11, +6.07]*
  (56.4% → 60.7–62.4%).
- **What it learned** (§14.12). It uses a softer spring than the constant while it makes progress
  (β 0.16–0.31 when cruising). It uses a stiffer one and a weaker barrier when it stalls (β
  0.40–0.48, α 0.72–0.86) and late in a leg. Damping stays off. That is a stall escape, learned.
- **The price** (§14.10). On the pairs both arrive at, the arrivals take 9–14% more path (+41 to
  +65 m) and 1.7–3.4 s more. Clearance is the same or a little more, and no arm penetrates.
- **Training descends the objective on held-out worlds** (§14.9). On every seed the leg term on
  the 640 validation pairs falls from 0.25–0.26 to 0.21–0.23. The picks are at steps 180–270, and
  the final nets do as well on the test worlds: +5.76 [+5.06, +6.56]*.
- **The 5-input net learns less.** Its pick beats the best constant by +2.20 [+1.73, +2.65]*, and
  the state net beats it by +3.43 [+3.00, +3.85]* (§14.10).
  - On Austin it is +2.04*. On libcvc's navigator (`sim_world`) it is +0.59 [−0.01, +1.20],
    within noise (§14.11).
  - What the state net adds needs what only it reads: its progress rate and its time on the leg.
- **The gate passed before any training** (§14.4, `b3/gate.json`). Over B0's 100 constants on
  20,480 validation pairs, the leg term ranks constants as clean reach does (Spearman's ρ +1.00),
  and so does per-leg progress (+1.00). The whole loss gives +0.56: the reg term ranks by distance
  from the centre. §9's task objective would have failed the gate: ρ +0.45 for its goal term and
  +0.53 for its loss. It prefers a stiff spring: its goal term is lowest at β 3 (0.09 at (2, 3, 1),
  which reaches 47.8%), against 0.42 for the best constant (68.5%).
- **What changed from B2 is the objective, and the way its gradient is estimated.** The nets, the
  worlds, the start at the best constant, the reg centre and the pick are B2's. B2's final state
  nets lost 16.7 points to the constant; here they gain 5.8. The objective was the lever §13.11
  said it might be.

### 14.9 The training

![learning curves, state net](learning-validation/b3/state/curves.png)

Held-out numbers are on the 640 validation pairs (40 worlds) at each checkpoint, step 0 → pick → 300:

| net | seed | pick | held-out clean reach % | leg term | §9's goal term | gap left m | path m | time to goal s | reg at 300 | trunk ‖Δθ‖/‖θ‖ at 300 |
|---|---|---|---|---|---|---|---|---|---|---|
| `state` | 0 | 195 | 67.7 → 72.5 → 71.7 | 0.253 → 0.220 | 0.44 → 0.41 | 83 → 74 | 543 → 605 | 29.2 → 31.9 | 0.069 | 5.4 |
| `state` | 1 | 180 | 67.0 → 72.8 → 72.5 | 0.260 → 0.212 | 0.43 → 0.41 | 86 → 70 | 551 → 603 | 29.5 → 32.9 | 0.157 | 5.4 |
| `state` | 2 | 270 | 66.7 → 71.7 → 70.5 | 0.260 → 0.226 | 0.41 → 0.33 | 84 → 73 | 545 → 630 | 28.7 → 32.6 | 0.104 | 5.3 |
| `state` | 3 | 270 | 68.3 → 72.0 → 72.0 | 0.249 → 0.217 | 0.45 → 0.29 | 82 → 72 | 544 → 598 | 29.7 → 30.9 | 0.083 | 5.3 |
| `state` | 4 | 255 | 67.8 → 73.0 → 72.0 | 0.254 → 0.216 | 0.42 → 0.42 | 84 → 71 | 540 → 610 | 28.8 → 31.3 | 0.078 | 5.3 |
| `base` | 0 | 285 | 68.4 → 70.0 → 67.8 | 0.249 → 0.251 | 0.41 → 0.37 | 83 → 81 | 539 → 567 | 28.8 → 29.8 | 0.047 | 5.1 |
| `base` | 1 | 240 | 68.4 → 69.1 → 68.1 | 0.251 → 0.249 | 0.40 → 0.34 | 84 → 82 | 538 → 557 | 28.8 → 29.0 | 0.068 | 5.2 |
| `base` | 2 | 240 | 66.9 → 69.7 → 68.3 | 0.265 → 0.249 | 0.39 → 0.37 | 88 → 82 | 534 → 548 | 28.1 → 28.4 | 0.041 | 5.1 |
| `base` | 3 | 75 | 68.4 → 69.8 → 68.9 | 0.251 → 0.246 | 0.36 → 0.37 | 84 → 82 | 527 → 551 | 27.5 → 28.3 | 0.059 | 5.1 |
| `base` | 4 | 225 | 66.4 → 69.8 → 68.9 | 0.261 → 0.246 | 0.46 → 0.40 | 84 → 82 | 555 → 556 | 30.1 → 29.5 | 0.041 | 5.2 |

- **The state nets learn their objective, and it generalizes.**
  - The held-out leg term falls on every seed (0.25–0.26 → 0.21–0.23).
  - Held-out clean reach rises 3.7–5.8 points to the pick and holds to step 300 (+3.7 to +5.5).
  - The gap left at the end shrinks from about 84 m to 70–74 m.
  - The rise starts within the first 50 steps.
  - The pick's gain on 640 pairs is a maximum over 21 checkpoints, so it overstates. The test
    worlds below have no such selection.
- **§9's goal term does not track it.** It moves without a direction, 0.41–0.45 → 0.29–0.42.
- **The weights travel far** (the trunk's ‖Δθ‖/‖θ‖ is about 5 at step 300). Adam at 0.03 on a
  noisy estimate is a large step. The coefficients stay near the centre on average: reg is
  0.07–0.16 on the held-out pairs. What changes is how they vary within a leg.
- **The base nets barely move on the validation pairs.** Their leg term goes 0.25–0.27 → 0.25, and
  held-out clean reach at step 300 is −0.6 to +2.5 points from step 0. Their picks gain 0.7–3.4
  points, within the noise of a maximum over 21 checkpoints. On the test worlds' 32,000 pairs they
  gain +2.2 points on every seed (§14.10): 640 pairs could not resolve it.
- Each run took about 64 minutes for 300 steps on the GTX 1650, three at a time (each step: 97
  members × 256 legs × 1000 ticks).
- **`learn-report` says the same** (`b3/learn_report_*.txt`, each net's five runs and arms tables):
  - `state`, 12 of 14 claims pass:
    - the held-out fitness, clean reach on the validation pairs, is higher at step 300 than at
      step 0: +4.25 points [+3.81, +4.88];
    - the held-out leg term and §9's held-out loss are lower;
    - `selection:not-untrained` passes, where B2's failed for every run;
    - the test-world claims match §14.10: trained − best +5.62, trained − own-mean +7.32.
    - The two that fail are the reg terms, which rise as the net leaves the centre.
  - `base`, 10 of 14 pass:
    - the held-out fitness along the run does not (+0.69 [−0.28, +1.69]), nor the held-out loss;
    - the leg term falls a little (−0.007) and the test-world claims pass (+2.20 against best).
  - `base` on `sim_world`, 7 of 14: trained − untrained passes (+0.63) and trained − best only
    just (+0.59 [+0.00, +1.20]); trained − own-mean does not.

### 14.10 The test worlds

Clean reach %, the mean over the five seeds of each net, on the 32,000 test pairs:

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| **best** (1, 0.375, 0.0001) | **66.0** | 87.7 | 30.0 | 67.5 | 72.5 | 72.1 |
| bias (1, 3, 4) | 43.6 | 65.5 | 16.1 | 46.1 | 45.5 | 44.8 |
| **`state` pick** | **71.6** | 92.6 | 35.0 | 73.6 | 78.1 | 78.7 |
| `state` step 0 | 66.1 | 87.8 | 30.1 | 67.5 | 72.4 | 72.5 |
| `state` own-mean constant | 64.3 | 82.9 | 30.5 | 67.2 | 70.5 | 70.3 |
| `state` final (step 300) | 71.7 | 92.6 | 35.0 | 73.9 | 78.2 | 78.9 |
| `base` pick | 68.2 | 89.0 | 32.0 | 69.9 | 74.8 | 75.1 |
| `base` step 0 | 65.8 | 88.0 | 29.8 | 67.1 | 71.9 | 72.1 |
| `base` own-mean constant | 66.0 | 88.6 | 29.8 | 67.0 | 72.3 | 72.2 |
| `base` final (step 300) | 68.2 | 89.1 | 32.1 | 70.2 | 74.6 | 75.0 |

The constants `best` and `bias` reach the same pairs as in B2 (§13.8), pair by pair, on the seek
drive, on `sim_world` and on Austin (checked against `b2/pairs.npz`).

The pre-registered comparisons, clean reach on the seek drive, points [95% CI]; `*` excludes 0:

| comparison | `state` | `base` |
|---|---|---|
| **trained − best (the bar, `state`)** | **+5.62 [+5.07, +6.18]*** | +2.20 [+1.73, +2.65]* |
| trained − untrained | +5.52 [+5.06, +5.99]* | +2.38 [+2.02, +2.72]* |
| trained − own-mean constant | +7.32 [+6.02, +8.69]* | +2.19 [+1.79, +2.55]* |
| untrained − best (control) | +0.11 [−0.23, +0.45] | −0.18 [−0.58, +0.20] |
| own-mean constant − best | −1.70 [−2.99, −0.44]* | +0.00 [−0.35, +0.37] |
| *final − best (not pre-registered)* | +5.76 [+5.06, +6.56]* | +2.25 [+1.78, +2.75]* |
| *final − untrained (not pre-registered)* | +5.66 [+4.99, +6.39]* | +2.43 [+1.99, +2.90]* |

`state` trained − `base` trained: **+3.43 [+3.00, +3.85]***.

- **Per family**, trained − best:
  - `state`: `city` +4.87 [+3.58, +6.14], `lakes` +4.99 [+3.90, +6.15], `open` +6.15 [+5.01,
    +7.20], `shore` +5.52 [+4.42, +6.68], `town` +6.59 [+5.34, +7.78]. Every interval is above 0.
  - `base`: `city` +1.27 [−0.14, +2.58], `lakes` +2.01, `open` +2.43, `shore` +2.20, `town`
    +3.06; all but the city exclude 0.
- **Per seed**, trained − best: `state` +5.37, +6.00, +5.60, +5.74, +5.41; `base` +2.31, +2.34,
  +2.26, +2.12, +1.94.
- **The control holds.** The step-0 nets tie the constant (+0.11, −0.18), as in B2. The gains are
  what training made.
- **The base net's gain did not show on the validation pairs.** There its picks gained 0.7–3.4
  points and its final nets −0.6 to +2.5, within the noise of 640 pairs. On 32,000 test pairs it is
  +2.2 on every seed.
- **What changes pair by pair.**
  - Each `state` pick reaches 8.9–9.3% of the pairs the constant misses, and misses 3.2–3.8% of
    the pairs it reaches.
  - On the pairs both reach, the pick's path is 510–534 m against the constant's 468–470 m, and
    it takes 30.6–32.3 s against 28.8–28.9 s.
  - Its closest clearance there is 1.61–1.77 m against 1.59–1.61 m.
  - No arm penetrates anywhere.

**Where the gain is** (`b3_leg_objective.py where`, descriptive). These are the 10,890 test pairs
the best constant misses, in §13.10's categories. Each cell is the share the picks reach, the mean
over the five seeds. Beside it is the step-0 nets' share: the constant, give or take a fresh
initialisation, which shows what chaos alone flips (§12.5):

| best's misses | share | `state` picks | `state` step 0 | `base` picks | `base` step 0 |
|---|---|---|---|---|---|
| no route at the robot's 3 m | 21.2% | 0.4% | 0.2% | 0.3% | 0.2% |
| a route, and `sim_world`'s escape reaches it | 18.8% | **66.5%** | 34.3% | 52.9% | 36.8% |
| a route, and neither reaches it | 60.0% | **23.4%** | 8.3% | 13.9% | 8.3% |

- The picks also miss some pairs the constant reaches: `state` 5.2% of them and `base` 6.2%.
- Beyond what chaos flips, the state net reaches 32 points more of the pairs the escape reaches
  (66.5% against 34.3%). It also reaches 15 points more of the pairs §13.10 gave to the planner
  (23.4% against 8.3%).
- Nothing reaches the pairs with no route.
- In the city the `state` picks reach 82.5% of the escape's pairs and 68.0% of the rest (step 0:
  58.1% and 43.1%).

### 14.11 `sim_world` and Austin

**`sim_world` on the test worlds** (3000 ticks; the `base` net and the constants; the `state` net
cannot drive there):

| arm | all | `city` | `lakes` | `open` | `shore` | `town` |
|---|---|---|---|---|---|---|
| best (1, 0.375, 0.0001) | 62.3 | 77.8 | 28.8 | 67.0 | 68.6 | 69.2 |
| bias (1, 3, 4) | 59.4 | 73.0 | 27.7 | 64.8 | 65.1 | 66.6 |
| `base` pick | 62.9 | 78.2 | 29.0 | 67.6 | 69.5 | 70.0 |
| `base` step 0 | 62.2 | 77.5 | 28.9 | 66.9 | 68.6 | 69.3 |
| `base` own-mean constant | 62.5 | 78.3 | 28.8 | 67.1 | 68.8 | 69.4 |
| `base` final (step 300) | 62.9 | 78.3 | 29.0 | 67.7 | 69.6 | 69.9 |

- `base` trained − best: +0.59 [−0.01, +1.20]. Trained − untrained: +0.63 [+0.11, +1.16]*.
  Trained − own-mean: +0.37 [−0.17, +0.92]. *Final − best: +0.61 [+0.04, +1.20]**.
- No family's interval excludes 0. `learn-report`'s bootstrap of the same pairs puts trained − best
  at +0.59 [+0.00, +1.20]: at the edge of zero either way.
- On libcvc's navigator, with its wall-follow escape and the bicycle, the base net's +2.2 on the
  seek drive becomes about +0.6. The escape already does part of what the net learned.

**Austin**, 8,192 fresh pairs (test seeds 880000–880007; each pair a unit):

| comparison | seek drive, `state` | seek drive, `base` | `sim_world`, `base` |
|---|---|---|---|
| level of best (1, 0.375, 0.0001) | 56.3% | 56.3% | 54.4% |
| level of the picks | 60.7–62.4% | 58.1–58.7% | 54.2–55.4% |
| **trained − best** | **+5.09 [+4.11, +6.07]*** | +2.04 [+1.32, +2.75]* | +0.45 [−0.24, +1.15] |
| trained − own-mean constant | +6.54 [+5.34, +7.87]* | +2.19 [+1.54, +2.82]* | +0.21 [−0.41, +0.81] |
| own-mean constant − best | −1.45 [−2.61, −0.33]* | −0.14 [−0.79, +0.43] | +0.23 [−0.33, +0.79] |
| *final − best (not pre-registered)* | +4.98 [+3.99, +5.97]* | +2.15 [+1.41, +2.86]* | +0.66 [−0.20, +1.54] |

`state` − `base` on Austin's seek drive: +3.04 [+2.17, +3.93]*.

The levels of the constants are §13.9's (56.35% and 28.19% on the seek drive; 54.44% and 51.37%
on `sim_world`). No B3 net saw Austin; all of it is held out.

### 14.12 What the state net does

`b3_leg_objective.py behaviour` (descriptive, not pre-registered). Each `state` pick drives 320
pairs on 20 training-pool worlds (never a test world), and the best constant drives the same pairs.
Every tick of every live pair is binned by the drive's state. Each cell is the mean (α, β) in that
bin; γ stays at 0.0001–0.001 in every bin:

| seed | stalled or backing (rate < 0.1) | slow | cruising (rate ≥ 0.5) | clearance < 3 m | > 10 m | ticks 0–250 | 500–1000 | clean reach there, pick / best |
|---|---|---|---|---|---|---|---|---|
| 0 | (0.76, 0.43) | (0.87, 0.23) | (0.96, 0.23) | (0.94, 0.28) | (0.89, 0.28) | (0.92, 0.22) | (0.90, 0.43) | 84.4% / 78.4% |
| 1 | (0.86, 0.46) | (0.93, 0.26) | (0.90, 0.16) | (0.95, 0.37) | (0.86, 0.21) | (0.92, 0.16) | (0.85, 0.45) | 81.9% / 78.4% |
| 2 | (0.72, 0.44) | (0.89, 0.23) | (1.00, 0.17) | (0.86, 0.26) | (0.93, 0.24) | (0.96, 0.17) | (0.75, 0.41) | 84.4% / 78.4% |
| 3 | (0.77, 0.48) | (0.90, 0.29) | (0.96, 0.31) | (0.84, 0.46) | (0.94, 0.33) | (0.97, 0.30) | (0.80, 0.49) | 80.0% / 78.4% |
| 4 | (0.77, 0.40) | (0.93, 0.27) | (1.03, 0.29) | (0.99, 0.40) | (0.95, 0.30) | (1.02, 0.27) | (0.78, 0.43) | 81.2% / 78.4% |

The bins hold about a quarter of the ticks stalled or backing, a fifth slow, and half cruising.

- **Cruising, it pulls softly.** β is 0.16–0.31, below the constant's 0.375, and α is about 1.
- **Stalled, it pulls hard and pushes less.** β rises to 0.40–0.48 and α falls to 0.72–0.86.
- *Our reading, not tested here:* a softer pull carries less speed into what lies ahead. When
  stuck, the goal force outweighs the barrier, so the agent presses past the obstacle's edge
  rather than settling in front of it.
- **Late in a leg it does the same** (500–1000 ticks: β 0.41–0.49). Agents still driving then are
  mostly the stuck ones.
- **Clearance matters less to it** than progress and time, and the seeds disagree on which way.
- **Damping stays off**, as in every good constant (§10.1, §12.5).

This is the stage switch §13.10 asked for (cruise, then escape when stuck), learned here as a
change of coefficients rather than a separate behaviour. It needs the state inputs. The `base` net
cannot see its progress rate or its time on the leg, and it gains +2.2 points where the state net
gains +5.6.

### 14.13 Caveats

- **The settings came from pilots.** σ was chosen on training worlds, and the learning rate on
  training-range members, before the pre-registration was pushed (§14.3). No validation or test
  world was driven to choose them. Other settings might do better or worse.
- **Two false starts.** The first two training starts ran out of the GPU's memory (each captured
  graph's pool stayed reserved, then 40 validation worlds a run). Their partial runs were
  deleted, not used. 80944f1 frees the pool after each drive, and the runs went three at a time.
  The math is the pre-registration's.
- **The runs ran at nice 0, not B2's nice 19.** Under a load of 140–200, a nice-19 run got 4% of
  a core. The runs are GPU-bound and light on the CPU. Nothing in the results depends on it.
- **Training and the pick ran on the GPU, the scoring on the CPU.**
  - The members' drive rounds otherwise than the net's own forward, and the GPU otherwise than the
    CPU.
  - The pick drives the net on the GPU (B2's `RowBlocks` drive, a tick a CUDA graph).
  - The scoring is §13.4's, on the CPU, with each world's alone-check passing.
- **The state net is torch-only.** libcvc's C++ drive does not compute its state inputs, so
  `sim_world` cannot drive it (§13.2). Whether the stall escape carries to the deployed navigator
  needs `DriveState` in libcvc.
- **One drive.** The seek drive, 60 s, with no planner. §13.10's misses with no route at 3 m
  (21%) stay out of reach of any coefficient net.
- **§14.12 is descriptive**, on training-pool worlds, binned by hand-chosen edges.

### 14.14 Files and commands

| file (`learning-validation/b3/`) | what |
|---|---|
| `gate.json` | §14.4: every constant's leg term, loss and progress, and §9's terms; the ρs |
| `pilot/pilot1.json` | §14.3's σ pilot |
| `lrpilot/lr*.history.jsonl.gz`, `lrpilot/splits/` | §14.3's learning-rate pilot and its scratch splits (training-range members) |
| `{state,base}/seed{0..4}.history.jsonl.gz` | each run's learning history (§14.9) |
| `{state,base}/curves.{json,png}` | the learning curves |
| `ownmean.json` | each run's pick step and own-mean constant |
| `b3_seek.json`, `b3_native.json`, `b3_austin_seek.json`, `b3_austin_native.json` | the report (§14.10, §14.11) |
| `learn_report_{state,base}_seek.{json,txt}` | `grl-snam learn-report` on each net's five histories and arms tables |
| `behaviour/state.{0..4}.json` | §14.12 |
| `b3_where.json` | where the gain is (§14.10) |
| `pairs.npz` | every arm's clean reach and reach per test pair on both scorers, and Austin's, as §13.12's (`b3_leg_objective.py pairs`) |

```bash
# as §13.12 (the same pycvc, splits and world cache); W=the five --worlds, SPLITS=the five --split
X=experiments/learning_proof/b3_leg_objective.py; Y=experiments/learning_proof/b2_family_training.py
python $X gate docs/learning-validation/b0/b0_sweep.npz --task --cache $CACHE $SPLITS --json gate.json
python $X pilot $SPLITS --cache $CACHE --net state --net base --sigma 0.01 --sigma 0.03 --sigma 0.1 \
  --sigma 0.3 --device cuda --json pilot1.json

# 14.5, three at a time on one 4 GB GPU (b3-runs/run_train.sh)
grl-snam train $W --train-worlds 200 --role train --validation-role validation --val-worlds 8 \
  --val-seed 0 --val-pairs 640 --val-ticks 1000 -o runs/$NET/seed$s/coef_sdf.pt --steps 300 --seed $s \
  --threads 1 --device cuda --history runs/$NET/seed$s/history.jsonl --checkpoint-every 15 \
  --reg-centre 1,0.375,0.0001 --init-bias 1,0.375,0.0001 [--state-inputs] --world-cache $CACHE \
  --objective leg --lr 0.03 --es-pairs 48 --es-sigma 0.1 --es-worlds 16 --es-legs 16 --es-device cuda

# 14.6: §13.12's ownmean and score lines, one pass a net (the state arms with best and bias on the
# seek drive; the base arms on the seek drive, then on sim_world with the constants), then merged
python $X merge score/state/seek score/base/seek --out score/seek
python $Y report score/seek --json b3_seek.json --arms-dir arms
python $Y report score/base/native --json b3_native.json
python $X merge austin/state/seek austin/base/seek --out austin/seek
python $Y report austin/seek --austin --json b3_austin_seek.json
python $Y report austin/base/native --austin --json b3_austin_native.json
python $X where --seek score/seek --native score/base/native --cache $CACHE --json b3_where.json
python $X pairs --seek score/seek --native score/base/native --austin-seek austin/seek \
  --austin-native austin/base/native --out pairs.npz
python $X behaviour $SPLITS --cache $CACHE --run runs/state/seed$s --worlds 20 --pairs 16 --json state.$s.json
grl-snam learn-report runs/state/seed*/history.jsonl --arms arms/state.seed0.seek.arms.json ... \
  --arms arms/state.seed4.seek.arms.json --json learn_report_state_seek.json
```

### 14.15 The test episodes as a run collection

B3's test episodes open in libcvc's run-collection reader and its scrubber
([training-on-generated-worlds.md](training-on-generated-worlds.md), Run collections). The
collection is kept outside the repository; these commands rebuild it.

- **Run logs:** 20 worlds, the first 4 of each family's test worlds drawn with seed 0, each driven
  again with 21 arms: the best constant, the bias, and each net's five picks and own-mean
  constants. Each world has a `cvc.nav.run_log/v1` of its first 16 pairs, for five arms: the
  best constant, and seed 0's pick and own-mean constant of each net. That is 169 MB, every tick
  of 1,600 episodes.
- **The check:** every number of those 20 worlds' 64 pairs, every arm, is the same bits as §14.6's
  scoring (`score --check`). So the logs are the episodes the results count.
- **The index:** `index.jsonl` has the 20 worlds: every pair, both scorers, 32 arms (21 on the seek
  drive, 11 on `sim_world`): 40,960 episodes, 1,600 with their log, and the 10 trainings. A
  second index has all 500 test worlds with the best constant and seed 0's arms (256,000
  episodes, 156 MB).
- **Read back:** opened with libcvc's RC1 reader, every world resolves to its spec and nothing is
  unpaired. Seed 0's pick against the best constant over the 500 worlds is +5.37 points
  [+4.80, +5.96], the reader's own cluster bootstrap. Its mean is §14.10's seed 0 exactly
  (0.05369).

```bash
python $Y score $SPLITS --scorer seek --chunk $k --chunks 10 --cache $CACHE --arm ... \
  --run-log col/logs --log-worlds 4 --log-seed 0 --log-pairs 16 --only-logged --check score/seek \
  --out col/score/seek/$k.npz
python $Y runs-index $SPLITS --seek score/seek --native score/base/native --logs col/logs \
  --runs runs --name b3-test-sample --out col
python $Y runs-index $SPLITS --seek score/seek --native score/base/native --logs col/logs \
  --runs runs --arm best --arm '*.trained.0' --arm '*.ownmean.0' --all --name b3-test-all-seed0 \
  --out col/all
cvc nav runs contrast col/all --metric metrics.clean_reach --a best --b state.trained.0 \
  --where "scorer == 'seek'"
```
