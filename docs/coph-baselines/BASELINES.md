# Demo 2c's baselines on the topology ladder

CoPH's arms (published ladder) beside the baselines, on the same floors, starts, spills and seeds, measured by the same code. Means ± 95 % t intervals over seeds. The references cover at 0.3 m/s and the robots cruise at 0.31 m/s.

## Coverage, per floor and arm

| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) | × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open | CoPH off | 10/10 | 10/10 | 134.2 ± 13.5 | 1.75 ± 0.18 | 40.5 ± 4.0 | 1.76 ± 0.17 | 72 ± 6 | 95 ± 3 | 137.1 ± 11.6 | 0 ± 0 |
| open | CoPH coverage | 10/10 | 10/10 | 92.0 ± 8.6 | 1.20 ± 0.11 | 27.8 ± 2.6 | 1.21 ± 0.11 | 79 ± 2 | 100 ± 0 | 127.7 ± 23.4 | 61674 ± 11241 |
| open | CoPH coverage_field | 10/10 | 10/10 | 99.7 ± 6.1 | 1.30 ± 0.08 | 29.9 ± 1.8 | 1.30 ± 0.08 | 77 ± 3 | 100 ± 0 | 112.2 ± 24.4 | 3791748 ± 844234 |
| open | CoPH coverage_frozen | 10/10 | 10/10 | 90.3 ± 7.1 | 1.18 ± 0.09 | 28.1 ± 1.9 | 1.22 ± 0.08 | 78 ± 3 | 100 ± 0 | 112.8 ± 18.8 | 54499 ± 9053 |
| open | frontier | 10/10 | 10/10 | 153.1 ± 10.6 | 2.00 ± 0.14 | 46.3 ± 3.0 | 2.01 ± 0.13 | 51 ± 2 | 88 ± 4 | 160.2 ± 16.4 | 0 ± 0 |
| open | auction | 10/10 | 10/10 | 93.6 ± 7.9 | 1.22 ± 0.10 | 28.3 ± 2.2 | 1.23 ± 0.09 | 71 ± 5 | 100 ± 0 | 112.5 ± 9.8 | 35284 ± 3064 |
| open | mappo | 0/10 | 0/10 | - | - | - | - | 32 ± 2 | 35 ± 1 | - | 0 ± 0 |
| open | commnet16 | 0/10 | 0/10 | - | - | - | - | 37 ± 2 | 44 ± 4 | - | 80000 ± 0 |
| island | CoPH off | 10/10 | 10/10 | 134.8 ± 9.5 | 1.93 ± 0.14 | 39.9 ± 2.7 | 1.90 ± 0.13 | 70 ± 6 | 95 ± 3 | 140.2 ± 15.4 | 0 ± 0 |
| island | CoPH coverage | 10/10 | 10/10 | 86.5 ± 7.5 | 1.24 ± 0.11 | 25.6 ± 2.1 | 1.22 ± 0.10 | 81 ± 4 | 100 ± 0 | 136.6 ± 32.1 | 65486 ± 15369 |
| island | CoPH coverage_field | 10/10 | 10/10 | 102.6 ± 9.7 | 1.47 ± 0.14 | 30.2 ± 2.5 | 1.44 ± 0.12 | 81 ± 4 | 100 ± 0 | 117.3 ± 15.7 | 4041142 ± 571447 |
| island | CoPH coverage_frozen | 10/10 | 10/10 | 78.1 ± 7.2 | 1.12 ± 0.10 | 23.5 ± 2.1 | 1.12 ± 0.10 | 85 ± 4 | 100 ± 0 | 118.6 ± 22.1 | 56753 ± 10612 |
| island | frontier | 10/10 | 10/10 | 136.6 ± 8.0 | 1.95 ± 0.11 | 40.9 ± 2.5 | 1.95 ± 0.12 | 55 ± 3 | 95 ± 2 | 156.8 ± 17.5 | 0 ± 0 |
| island | auction | 10/10 | 10/10 | 87.0 ± 6.5 | 1.24 ± 0.09 | 26.5 ± 2.0 | 1.26 ± 0.10 | 80 ± 7 | 100 ± 0 | 116.8 ± 9.2 | 36552 ± 2938 |
| islands | CoPH off | 10/10 | 10/10 | 147.4 ± 12.8 | 2.11 ± 0.18 | 42.0 ± 3.2 | 2.00 ± 0.15 | 59 ± 3 | 91 ± 4 | 151.8 ± 9.9 | 0 ± 0 |
| islands | CoPH coverage | 9/10 | 10/10 | 93.4 ± 9.4 | 1.33 ± 0.13 | 27.2 ± 2.6 | 1.29 ± 0.12 | 80 ± 2 | 100 ± 0 | 120.1 ± 18.5 | 65319 ± 19485 |
| islands | CoPH coverage_field | 10/10 | 10/10 | 91.7 ± 7.5 | 1.31 ± 0.11 | 26.8 ± 2.1 | 1.27 ± 0.10 | 81 ± 3 | 100 ± 0 | 120.4 ± 22.2 | 4274186 ± 879882 |
| islands | CoPH coverage_frozen | 10/10 | 10/10 | 96.6 ± 11.3 | 1.38 ± 0.16 | 27.9 ± 3.0 | 1.33 ± 0.14 | 79 ± 3 | 100 ± 0 | 130.3 ± 16.7 | 62236 ± 8043 |
| islands | frontier | 10/10 | 10/10 | 128.3 ± 10.6 | 1.83 ± 0.15 | 38.6 ± 2.9 | 1.84 ± 0.14 | 58 ± 3 | 94 ± 5 | 156.0 ± 22.0 | 0 ± 0 |
| islands | auction | 10/10 | 10/10 | 89.9 ± 10.4 | 1.28 ± 0.15 | 27.5 ± 3.2 | 1.31 ± 0.15 | 77 ± 5 | 100 ± 1 | 116.1 ± 10.6 | 36307 ± 3527 |
| rooms | CoPH off | 8/10 | 8/10 | 165.8 ± 16.9 | 2.16 ± 0.22 | 46.2 ± 3.1 | 2.01 ± 0.13 | 56 ± 4 | 79 ± 9 | 169.2 ± 15.4 | 0 ± 0 |
| rooms | CoPH coverage | 9/10 | 9/10 | 111.4 ± 17.7 | 1.45 ± 0.23 | 32.1 ± 4.7 | 1.40 ± 0.20 | 64 ± 2 | 99 ± 2 | 129.0 ± 25.1 | 70384 ± 21661 |
| rooms | CoPH coverage_field | 10/10 | 10/10 | 128.0 ± 17.1 | 1.67 ± 0.22 | 36.3 ± 4.3 | 1.58 ± 0.19 | 62 ± 4 | 97 ± 4 | 133.8 ± 20.1 | 4889841 ± 885173 |
| rooms | CoPH coverage_frozen | 8/10 | 8/10 | 132.5 ± 37.8 | 1.73 ± 0.49 | 38.8 ± 10.8 | 1.69 ± 0.47 | 63 ± 3 | 93 ± 10 | 136.9 ± 35.8 | 80927 ± 26763 |
| rooms | frontier | 10/10 | 10/10 | 154.2 ± 24.2 | 2.01 ± 0.32 | 47.0 ± 7.4 | 2.04 ± 0.32 | 71 ± 4 | 89 ± 5 | 165.8 ± 20.4 | 0 ± 0 |
| rooms | auction | 10/10 | 10/10 | 103.5 ± 7.8 | 1.35 ± 0.10 | 30.9 ± 2.0 | 1.34 ± 0.09 | 69 ± 2 | 100 ± 0 | 128.7 ± 17.2 | 40559 ± 5459 |
| aisles | CoPH off | 0/10 | 2/10 | 243.6 ± 216.5 | 2.21 ± 1.97 | 72.1 ± 68.1 | 2.18 ± 2.06 | 52 ± 6 | 62 ± 10 | - | 0 ± 0 |
| aisles | CoPH coverage | 4/10 | 7/10 | 190.6 ± 57.0 | 1.73 ± 0.52 | 53.9 ± 14.9 | 1.63 ± 0.45 | 60 ± 3 | 84 ± 8 | 161.0 ± 35.8 | 115960 ± 23915 |
| aisles | CoPH coverage_field | 8/10 | 8/10 | 151.1 ± 23.5 | 1.37 ± 0.21 | 45.8 ± 7.1 | 1.39 ± 0.21 | 58 ± 3 | 87 ± 5 | 153.1 ± 23.1 | 6731740 ± 2252235 |
| aisles | CoPH coverage_frozen | 5/10 | 6/10 | 162.6 ± 48.7 | 1.48 ± 0.44 | 47.8 ± 11.2 | 1.45 ± 0.34 | 60 ± 3 | 87 ± 7 | 194.3 ± 72.5 | 116846 ± 21942 |
| aisles | frontier | 7/10 | 8/10 | 231.6 ± 26.4 | 2.11 ± 0.24 | 70.1 ± 7.7 | 2.12 ± 0.23 | 55 ± 3 | 77 ± 6 | 237.8 ± 26.2 | 0 ± 0 |
| aisles | auction | 9/10 | 9/10 | 203.4 ± 39.7 | 1.85 ± 0.36 | 59.7 ± 9.5 | 1.81 ± 0.29 | 59 ± 4 | 79 ± 4 | 203.4 ± 39.7 | 67337 ± 13590 |

## Failures

Outcomes as the ladder counts them. Stalled: a robot under 0.05 m/s with work to do for 10 s or more. Closest: the robots' closest approach (m; they touch under 0.6).

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gave way | closest (m) | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| open | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 17 | 0.70 | - |
| open | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 9 | 0.71 | - |
| open | mappo | 0 | 0 | 0 | 10 (10 / 10) | 1 (other 1) | 21 | 0 | 0.70 | - |
| open | commnet16 | 0 | 0 | 0 | 10 (10 / 10) | 0 | 23 | 0 | 0.72 | - |
| island | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 36 | 0.71 | 0.18 |
| island | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 2 | 0.71 | 0.23 |
| islands | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 23 | 0.71 | 0.19 |
| islands | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 3 | 0.71 | 0.18 |
| rooms | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 5 | 0.70 | 0.19 |
| rooms | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 20 | 0.72 | 0.18 |
| aisles | frontier | 7 | 0 | 0 | 3 (2 / 1) | 0 | 3 | 19 | 0.71 | 0.18 |
| aisles | auction | 9 | 0 | 0 | 1 (1 / 1) | 0 | 3 | 43 | 0.71 | 0.18 |

## Paired by seed

Arm minus arm on the same seeds (negative times are faster). Time and distance pair only the seeds both covered; task time only those both finished.

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | task time (s) | bytes |
|---|---|---|---|---|---|---|---|---|
| open | auction - frontier | 10 | 10 | -59.5 ± 10.8 | -18.1 ± 3.0 | 20 ± 5 | -47.7 ± 14.8 | 35284 ± 3064 |
| open | frontier - CoPH off | 10 | 10 | 18.9 ± 15.2 | 5.9 ± 4.5 | -20 ± 6 | 23.1 ± 19.8 | 0 ± 0 |
| open | auction - CoPH coverage | 10 | 10 | 1.6 ± 13.4 | 0.5 ± 3.8 | -8 ± 5 | -15.3 ± 22.9 | -26390 ± 10887 |
| island | auction - frontier | 10 | 10 | -49.7 ± 7.5 | -14.4 ± 2.3 | 26 ± 7 | -40.0 ± 20.2 | 36552 ± 2938 |
| island | frontier - CoPH off | 10 | 10 | 1.9 ± 10.9 | 1.0 ± 3.5 | -16 ± 6 | 16.6 ± 18.3 | 0 ± 0 |
| island | auction - CoPH coverage | 10 | 10 | 0.5 ± 9.1 | 0.9 ± 2.6 | -1 ± 8 | -19.8 ± 33.2 | -28934 ± 15614 |
| islands | auction - frontier | 10 | 10 | -38.4 ± 13.8 | -11.1 ± 4.1 | 19 ± 6 | -39.9 ± 20.2 | 36307 ± 3527 |
| islands | frontier - CoPH off | 10 | 10 | -19.1 ± 21.0 | -3.4 ± 5.4 | -1 ± 4 | 4.1 ± 24.2 | 0 ± 0 |
| islands | auction - CoPH coverage | 10 | 10 | -3.5 ± 16.9 | 0.3 ± 4.8 | -3 ± 6 | -2.6 ± 21.2 | -29013 ± 20677 |
| rooms | auction - frontier | 10 | 10 | -50.7 ± 22.3 | -16.0 ± 7.0 | -2 ± 4 | -37.2 ± 23.4 | 40559 ± 5459 |
| rooms | frontier - CoPH off | 10 | 8 | -12.0 ± 25.0 | 0.7 ± 8.3 | 16 ± 6 | -0.9 ± 22.6 | 0 ± 0 |
| rooms | auction - CoPH coverage | 10 | 9 | -8.5 ± 21.6 | -1.4 ± 5.9 | 6 ± 3 | 1.8 ± 29.6 | -29825 ± 23291 |
| aisles | auction - frontier | 10 | 7 | -30.7 ± 66.1 | -11.1 ± 18.2 | 4 ± 5 | -44.9 ± 69.7 | 67337 ± 13590 |
| aisles | frontier - CoPH off | 10 | 2 | 12.4 ± 269.1 | 4.0 ± 97.8 | 3 ± 7 | - | 0 ± 0 |
| aisles | auction - CoPH coverage | 10 | 6 | -2.1 ± 70.7 | 3.8 ± 17.2 | -2 ± 5 | 22.3 ± 39.5 | -48623 ± 21499 |
