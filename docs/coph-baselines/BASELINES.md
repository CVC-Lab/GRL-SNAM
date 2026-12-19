# Demo 2c's baselines on the topology ladder

CoPH's arms (published ladder) beside the baselines, on the same floors, starts, spills and seeds, measured by the same code. Means ± 95 % t intervals over seeds. The references cover at 0.3 m/s and the robots cruise at 0.31 m/s.

## Coverage, per floor and arm

| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) | × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open | CoPH off | 10/10 | 10/10 | 150.3 ± 15.1 | 1.96 ± 0.20 | 44.4 ± 4.2 | 1.93 ± 0.18 | 70 ± 6 | 93 ± 3 | 150.3 ± 15.1 | 5 ± 12 |
| open | CoPH coverage | 10/10 | 10/10 | 89.9 ± 5.9 | 1.17 ± 0.08 | 27.1 ± 1.8 | 1.18 ± 0.08 | 79 ± 2 | 100 ± 0 | 113.8 ± 22.2 | 54801 ± 10675 |
| open | CoPH coverage_field | 10/10 | 10/10 | 101.3 ± 7.2 | 1.32 ± 0.09 | 30.4 ± 2.1 | 1.32 ± 0.09 | 76 ± 3 | 100 ± 0 | 117.9 ± 25.8 | 3978695 ± 855598 |
| open | CoPH coverage_frozen | 10/10 | 10/10 | 93.4 ± 8.7 | 1.22 ± 0.11 | 29.1 ± 2.4 | 1.26 ± 0.10 | 77 ± 4 | 100 ± 0 | 121.0 ± 19.0 | 58320 ± 9091 |
| open | frontier | 10/10 | 10/10 | 153.1 ± 10.6 | 2.00 ± 0.14 | 46.3 ± 3.0 | 2.01 ± 0.13 | 51 ± 2 | 88 ± 4 | 160.2 ± 16.4 | 0 ± 0 |
| open | auction | 10/10 | 10/10 | 93.6 ± 7.9 | 1.22 ± 0.10 | 28.3 ± 2.2 | 1.23 ± 0.09 | 71 ± 5 | 100 ± 0 | 112.5 ± 9.8 | 35284 ± 3064 |
| open | mappo | 0/10 | 0/10 | - | - | - | - | 59 ± 2 | 78 ± 4 | - | 0 ± 0 |
| open | commnet16 | 0/10 | 0/10 | - | - | - | - | 65 ± 3 | 81 ± 3 | - | 80000 ± 0 |
| island | CoPH off | 10/10 | 10/10 | 133.1 ± 8.3 | 1.90 ± 0.12 | 39.2 ± 2.3 | 1.87 ± 0.11 | 69 ± 6 | 95 ± 3 | 137.1 ± 12.5 | 6 ± 12 |
| island | CoPH coverage | 10/10 | 10/10 | 82.5 ± 5.0 | 1.18 ± 0.07 | 24.4 ± 1.4 | 1.16 ± 0.06 | 81 ± 4 | 100 ± 0 | 119.9 ± 23.0 | 57312 ± 11015 |
| island | CoPH coverage_field | 10/10 | 10/10 | 100.7 ± 8.2 | 1.44 ± 0.12 | 29.9 ± 2.4 | 1.43 ± 0.12 | 81 ± 4 | 100 ± 0 | 115.8 ± 18.1 | 3933886 ± 638525 |
| island | CoPH coverage_frozen | 10/10 | 10/10 | 78.9 ± 7.5 | 1.13 ± 0.11 | 23.6 ± 2.3 | 1.12 ± 0.11 | 85 ± 4 | 100 ± 0 | 131.2 ± 24.7 | 62804 ± 11808 |
| island | frontier | 10/10 | 10/10 | 136.6 ± 8.0 | 1.95 ± 0.11 | 40.9 ± 2.5 | 1.95 ± 0.12 | 55 ± 3 | 95 ± 2 | 156.8 ± 17.5 | 0 ± 0 |
| island | auction | 10/10 | 10/10 | 87.0 ± 6.5 | 1.24 ± 0.09 | 26.5 ± 2.0 | 1.26 ± 0.10 | 80 ± 7 | 100 ± 0 | 116.8 ± 9.2 | 36552 ± 2938 |
| islands | CoPH off | 10/10 | 10/10 | 146.0 ± 15.4 | 2.09 ± 0.22 | 41.3 ± 3.6 | 1.97 ± 0.17 | 59 ± 2 | 94 ± 4 | 156.1 ± 19.6 | 16 ± 26 |
| islands | CoPH coverage | 10/10 | 10/10 | 94.9 ± 8.5 | 1.36 ± 0.12 | 27.8 ± 2.5 | 1.32 ± 0.12 | 80 ± 3 | 100 ± 0 | 130.3 ± 24.3 | 62069 ± 11687 |
| islands | CoPH coverage_field | 10/10 | 10/10 | 95.4 ± 13.3 | 1.36 ± 0.19 | 27.8 ± 3.4 | 1.32 ± 0.16 | 82 ± 3 | 100 ± 0 | 120.0 ± 23.4 | 4297951 ± 944218 |
| islands | CoPH coverage_frozen | 10/10 | 10/10 | 96.1 ± 9.7 | 1.37 ± 0.14 | 28.1 ± 2.9 | 1.34 ± 0.14 | 79 ± 4 | 100 ± 0 | 129.7 ± 19.0 | 61859 ± 9132 |
| islands | frontier | 10/10 | 10/10 | 128.3 ± 10.6 | 1.83 ± 0.15 | 38.6 ± 2.9 | 1.84 ± 0.14 | 58 ± 3 | 94 ± 5 | 156.0 ± 22.0 | 0 ± 0 |
| islands | auction | 10/10 | 10/10 | 89.9 ± 10.4 | 1.28 ± 0.15 | 27.5 ± 3.2 | 1.31 ± 0.15 | 77 ± 5 | 100 ± 1 | 116.1 ± 10.6 | 36307 ± 3527 |
| rooms | CoPH off | 10/10 | 10/10 | 170.5 ± 15.2 | 2.22 ± 0.20 | 48.6 ± 3.9 | 2.11 ± 0.17 | 57 ± 3 | 83 ± 4 | 180.7 ± 26.4 | 32 ± 32 |
| rooms | CoPH coverage | 10/10 | 10/10 | 115.1 ± 16.3 | 1.50 ± 0.21 | 32.3 ± 4.0 | 1.41 ± 0.17 | 64 ± 2 | 98 ± 2 | 137.5 ± 23.8 | 65851 ± 11411 |
| rooms | CoPH coverage_field | 10/10 | 10/10 | 123.1 ± 13.5 | 1.61 ± 0.18 | 35.5 ± 3.6 | 1.54 ± 0.16 | 63 ± 3 | 98 ± 2 | 130.6 ± 16.7 | 4644110 ± 761053 |
| rooms | CoPH coverage_frozen | 10/10 | 10/10 | 129.7 ± 21.7 | 1.69 ± 0.28 | 36.7 ± 5.9 | 1.59 ± 0.26 | 64 ± 2 | 96 ± 4 | 138.4 ± 20.1 | 66370 ± 9727 |
| rooms | frontier | 10/10 | 10/10 | 154.2 ± 24.2 | 2.01 ± 0.32 | 47.0 ± 7.4 | 2.04 ± 0.32 | 71 ± 4 | 89 ± 5 | 165.8 ± 20.4 | 0 ± 0 |
| rooms | auction | 10/10 | 10/10 | 103.5 ± 7.8 | 1.35 ± 0.10 | 30.9 ± 2.0 | 1.34 ± 0.09 | 69 ± 2 | 100 ± 0 | 128.7 ± 17.2 | 40559 ± 5459 |
| aisles | CoPH off | 9/10 | 9/10 | 220.3 ± 22.7 | 2.00 ± 0.21 | 65.5 ± 6.3 | 1.98 ± 0.19 | 54 ± 5 | 75 ± 5 | 220.3 ± 22.7 | 77 ± 60 |
| aisles | CoPH coverage | 10/10 | 10/10 | 147.2 ± 10.5 | 1.34 ± 0.10 | 43.8 ± 3.0 | 1.33 ± 0.09 | 62 ± 2 | 89 ± 4 | 172.7 ± 25.4 | 83170 ± 12061 |
| aisles | CoPH coverage_field | 10/10 | 10/10 | 144.6 ± 10.7 | 1.31 ± 0.10 | 43.8 ± 3.0 | 1.33 ± 0.09 | 60 ± 2 | 90 ± 4 | 147.8 ± 14.7 | 5199784 ± 588214 |
| aisles | CoPH coverage_frozen | 10/10 | 10/10 | 146.7 ± 12.3 | 1.33 ± 0.11 | 44.0 ± 3.5 | 1.33 ± 0.11 | 62 ± 1 | 91 ± 3 | 174.2 ± 21.7 | 83962 ± 10258 |
| aisles | frontier | 7/10 | 8/10 | 231.6 ± 26.4 | 2.11 ± 0.24 | 70.1 ± 7.7 | 2.12 ± 0.23 | 55 ± 3 | 77 ± 6 | 237.8 ± 26.2 | 0 ± 0 |
| aisles | auction | 9/10 | 9/10 | 203.4 ± 39.7 | 1.85 ± 0.36 | 59.7 ± 9.5 | 1.81 ± 0.29 | 59 ± 4 | 79 ± 4 | 203.4 ± 39.7 | 67337 ± 13590 |

## Failures

Outcomes as the ladder counts them. Stalled: a robot under 0.05 m/s with work to do for 10 s or more. Closest: the robots' closest approach (m; they touch under 0.6).

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gave way | closest (m) | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| open | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 17 | 0.70 | - |
| open | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 9 | 0.71 | - |
| open | mappo | 0 | 0 | 0 | 10 (10 / 4) | 0 | 3 | 0 | 0.70 | - |
| open | commnet16 | 0 | 0 | 0 | 10 (10 / 0) | 3 (other 3) | 1 | 0 | 0.71 | - |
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

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | by 120 s (points) | task time (s) | bytes |
|---|---|---|---|---|---|---|---|---|---|
| open | auction - frontier | 10 | 10 | -59.5 ± 10.8 | -18.1 ± 3.0 | 20 ± 5 | 12 ± 4 | -47.7 ± 14.8 | 35284 ± 3064 |
| open | frontier - CoPH off | 10 | 10 | 2.9 ± 19.0 | 2.0 ± 5.2 | -18 ± 7 | -5 ± 5 | 9.9 ± 18.7 | -5 ± 12 |
| open | auction - CoPH coverage | 10 | 10 | 3.7 ± 10.9 | 1.1 ± 3.1 | -8 ± 5 | 0 ± 0 | -1.3 ± 20.3 | -19517 ± 9957 |
| open | mappo - frontier | 10 | 0 | - | - | 8 ± 3 | -10 ± 6 | - | 0 ± 0 |
| open | mappo - auction | 10 | 0 | - | - | -12 ± 7 | -22 ± 4 | - | -35284 ± 3064 |
| open | mappo - CoPH off | 10 | 0 | - | - | -11 ± 6 | -15 ± 5 | - | -5 ± 12 |
| open | mappo - CoPH coverage | 10 | 0 | - | - | -20 ± 3 | -22 ± 4 | - | -54801 ± 10675 |
| open | commnet16 - frontier | 10 | 0 | - | - | 14 ± 3 | -7 ± 5 | - | 80000 ± 0 |
| open | commnet16 - auction | 10 | 0 | - | - | -6 ± 7 | -19 ± 3 | - | 44716 ± 3064 |
| open | commnet16 - CoPH off | 10 | 0 | - | - | -5 ± 5 | -12 ± 5 | - | 79995 ± 12 |
| open | commnet16 - CoPH coverage | 10 | 0 | - | - | -14 ± 4 | -19 ± 3 | - | 25199 ± 10675 |
| island | auction - frontier | 10 | 10 | -49.7 ± 7.5 | -14.4 ± 2.3 | 26 ± 7 | 5 ± 2 | -40.0 ± 20.2 | 36552 ± 2938 |
| island | frontier - CoPH off | 10 | 10 | 3.6 ± 11.8 | 1.7 ± 3.7 | -15 ± 6 | -0 ± 4 | 19.6 ± 18.1 | -6 ± 12 |
| island | auction - CoPH coverage | 10 | 10 | 4.4 ± 9.1 | 2.1 ± 2.6 | -1 ± 8 | 0 ± 0 | -3.1 ± 22.2 | -20761 ± 10577 |
| islands | auction - frontier | 10 | 10 | -38.4 ± 13.8 | -11.1 ± 4.1 | 19 ± 6 | 6 ± 4 | -39.9 ± 20.2 | 36307 ± 3527 |
| islands | frontier - CoPH off | 10 | 10 | -17.7 ± 16.3 | -2.8 ± 4.3 | -1 ± 4 | 0 ± 6 | -0.2 ± 22.0 | -16 ± 26 |
| islands | auction - CoPH coverage | 10 | 10 | -5.0 ± 15.9 | -0.3 ± 4.7 | -3 ± 6 | -0 ± 1 | -14.2 ± 27.0 | -25762 ± 12402 |
| rooms | auction - frontier | 10 | 10 | -50.7 ± 22.3 | -16.0 ± 7.0 | -2 ± 4 | 11 ± 5 | -37.2 ± 23.4 | 40559 ± 5459 |
| rooms | frontier - CoPH off | 10 | 10 | -16.2 ± 31.6 | -1.7 ± 9.2 | 15 ± 5 | 6 ± 8 | -14.9 ± 35.4 | -32 ± 32 |
| rooms | auction - CoPH coverage | 10 | 10 | -11.6 ± 14.8 | -1.4 ± 3.6 | 6 ± 3 | 2 ± 2 | -8.8 ± 30.1 | -25292 ± 12817 |
| aisles | auction - frontier | 10 | 7 | -30.7 ± 66.1 | -11.1 ± 18.2 | 4 ± 5 | 1 ± 8 | -44.9 ± 69.7 | 67337 ± 13590 |
| aisles | frontier - CoPH off | 10 | 8 | 13.8 ± 45.2 | 5.2 ± 13.0 | 0 ± 7 | 2 ± 8 | 23.7 ± 46.2 | -77 ± 60 |
| aisles | auction - CoPH coverage | 10 | 9 | 55.9 ± 43.2 | 16.0 ± 9.8 | -3 ± 4 | -10 ± 7 | 30.8 ± 28.4 | -15833 ± 11923 |
