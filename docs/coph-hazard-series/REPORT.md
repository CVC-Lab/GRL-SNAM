# The hazard demo across episodes: what a robot alone keeps of its CoPH route field

The carrier's cost (time + 4 w × exposure, w = 6) per episode, nothing shared between the
robots. Each row is one learner mode and memory; `shared` is one episode with the scout's
field shared (learners on). A chain repeats a scene, or (`ladder`) walks mild, moderate,
severe. The demo is deterministic: each cell is one episode.

## clear

![clear](curves/clear.svg)

| run | 1: clear | 2: clear | 3: clear | carried in |
|---|---|---|---|---|
| full-fresh | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | - / - / - |
| full-recent | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | - / 256 / 256 |
| full-episode | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | 54.0 (36.5 s, risk 17.5) | - / 300 / 300 |
| frozen-episode | 52.4 (35.4 s, risk 17.0) | 79.4 (53.6 s, risk 25.7) | 83.1 (56.2 s, risk 27.0) | - / 302 / 770 |
| shared (1 episode) | 54.0 (36.5 s) | 54.0 (36.5 s) | 54.0 (36.5 s) | - |

## mild

![mild](curves/mild.svg)

| run | 1: mild | 2: mild | 3: mild | carried in |
|---|---|---|---|---|
| full-fresh | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | - / - / - |
| full-recent | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | - / 256 / 256 |
| full-episode | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | 70.4 (36.5 s, risk 33.9) | - / 303 / 303 |
| frozen-episode | 68.3 (35.4 s, risk 32.9) | 79.5 (53.6 s, risk 25.8) | 83.1 (56.2 s, risk 27.0) | - / 302 / 770 |
| shared (1 episode) | 70.4 (36.5 s) | 70.4 (36.5 s) | 70.4 (36.5 s) | - |

## moderate

![moderate](curves/moderate.svg)

| run | 1: moderate | 2: moderate | 3: moderate | carried in |
|---|---|---|---|---|
| full-fresh | 108.3 (36.4 s, risk 71.9) | 108.3 (36.4 s, risk 71.9) | 108.3 (36.4 s, risk 71.9) | - / - / - |
| full-recent | 108.3 (36.4 s, risk 71.9) | 81.9 (55.1 s, risk 26.9) | 108.3 (36.4 s, risk 71.9) | - / 256 / 256 |
| full-episode | 108.3 (36.4 s, risk 71.9) | 81.9 (55.1 s, risk 26.9) | 81.9 (55.1 s, risk 26.9) | - / 303 / 809 |
| frozen-episode | 105.4 (35.4 s, risk 70.0) | 79.7 (53.6 s, risk 26.1) | 83.2 (56.2 s, risk 27.0) | - / 302 / 770 |
| shared (1 episode) | 83.0 (55.8 s) | 83.0 (55.8 s) | 83.0 (55.8 s) | - |

## double_mild

![double_mild](curves/double_mild.svg)

| run | 1: double_mild | 2: double_mild | 3: double_mild | carried in |
|---|---|---|---|---|
| full-fresh | 97.8 (36.5 s, risk 61.3) | 97.8 (36.5 s, risk 61.3) | 97.8 (36.5 s, risk 61.3) | - / - / - |
| full-recent | 97.8 (36.5 s, risk 61.3) | 81.9 (55.1 s, risk 26.8) | 97.8 (36.5 s, risk 61.3) | - / 256 / 256 |
| full-episode | 97.8 (36.5 s, risk 61.3) | 81.9 (55.1 s, risk 26.8) | 81.9 (55.1 s, risk 26.8) | - / 300 / 806 |
| frozen-episode | 94.9 (35.4 s, risk 59.5) | 79.6 (53.6 s, risk 26.0) | 83.2 (56.2 s, risk 27.0) | - / 302 / 770 |
| shared (1 episode) | 87.5 (58.9 s) | 87.5 (58.9 s) | 87.5 (58.9 s) | - |

## severe

![severe](curves/severe.svg)

| run | 1: severe | 2: severe | 3: severe | carried in |
|---|---|---|---|---|
| full-fresh | 151.9 (90.0 s, risk 61.9) | 151.9 (90.0 s, risk 61.9) | 151.9 (90.0 s, risk 61.9) | - / - / - |
| full-recent | 151.9 (90.0 s, risk 61.9) | 151.9 (90.0 s, risk 61.9) | 151.9 (90.0 s, risk 61.9) | - / 256 / 256 |
| full-episode | 151.9 (90.0 s, risk 61.9) | 82.8 (55.1 s, risk 27.7) | 82.8 (55.1 s, risk 27.7) | - / 711 / 831 |
| frozen-episode | 211.3 (35.4 s, risk 175.9) | 80.3 (53.6 s, risk 26.7) | 83.3 (56.2 s, risk 27.2) | - / 302 / 770 |
| shared (1 episode) | 83.8 (55.8 s) | 83.8 (55.8 s) | 83.8 (55.8 s) | - |

## ladder

![ladder](curves/ladder.svg)

| run | 1: mild | 2: moderate | 3: severe | carried in |
|---|---|---|---|---|
| full-fresh | 70.4 (36.5 s, risk 33.9) | 108.3 (36.4 s, risk 71.9) | 151.9 (90.0 s, risk 61.9) | - / - / - |
| full-recent | 70.4 (36.5 s, risk 33.9) | 108.3 (36.4 s, risk 71.9) | 82.8 (55.1 s, risk 27.7) | - / 256 / 256 |
| full-episode | 70.4 (36.5 s, risk 33.9) | 108.3 (36.4 s, risk 71.9) | 82.8 (55.1 s, risk 27.7) | - / 303 / 304 |
| frozen-episode | 68.3 (35.4 s, risk 32.9) | 79.7 (53.6 s, risk 26.1) | 83.3 (56.2 s, risk 27.2) | - / 302 / 770 |
| shared (1 episode) | 70.4 (36.5 s) | 83.0 (55.8 s) | 83.8 (55.8 s) | - |
