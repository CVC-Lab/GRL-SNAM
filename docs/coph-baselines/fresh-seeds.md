<!-- Seeds 82000-82009: the classical arms on ten seeds other than the ladder's (a held-out check). Made by: python -m grl_snam.coph.baselines.ladder --out <dir> --workers 6 --seeds 82000 ... 82009, at 6a320d5. CoPH has no episodes on these seeds, so its rows below are the published ladder's, on seeds 81000-81009, and no CoPH pair is shown. -->

# Demo 2c's baselines on the topology ladder

CoPH's arms (published ladder) beside the baselines, on the same floors, starts, spills and seeds, measured by the same code. Means ± 95 % t intervals over seeds. The references cover at 0.3 m/s and the robots cruise at 0.31 m/s.

## Coverage, per floor and arm

| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) | × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open | CoPH off | 10/10 | 10/10 | 134.2 ± 13.5 | 1.75 ± 0.18 | 40.5 ± 4.0 | 1.76 ± 0.17 | 72 ± 6 | 95 ± 3 | 137.1 ± 11.6 | 0 ± 0 |
| open | CoPH coverage | 10/10 | 10/10 | 92.0 ± 8.6 | 1.20 ± 0.11 | 27.8 ± 2.6 | 1.21 ± 0.11 | 79 ± 2 | 100 ± 0 | 127.7 ± 23.4 | 61674 ± 11241 |
| open | CoPH coverage_field | 10/10 | 10/10 | 99.7 ± 6.1 | 1.30 ± 0.08 | 29.9 ± 1.8 | 1.30 ± 0.08 | 77 ± 3 | 100 ± 0 | 112.2 ± 24.4 | 3791748 ± 844234 |
| open | CoPH coverage_frozen | 10/10 | 10/10 | 90.3 ± 7.1 | 1.18 ± 0.09 | 28.1 ± 1.9 | 1.22 ± 0.08 | 78 ± 3 | 100 ± 0 | 112.8 ± 18.8 | 54499 ± 9053 |
| open | frontier | 10/10 | 10/10 | 155.5 ± 12.5 | 2.03 ± 0.16 | 46.7 ± 3.4 | 2.03 ± 0.15 | 49 ± 3 | 86 ± 4 | 155.5 ± 12.5 | 0 ± 0 |
| open | auction | 10/10 | 10/10 | 94.5 ± 7.2 | 1.23 ± 0.09 | 28.7 ± 2.2 | 1.25 ± 0.09 | 71 ± 3 | 100 ± 0 | 109.3 ± 12.1 | 34174 ± 3827 |
| island | CoPH off | 10/10 | 10/10 | 134.8 ± 9.5 | 1.93 ± 0.14 | 39.9 ± 2.7 | 1.90 ± 0.13 | 70 ± 6 | 95 ± 3 | 140.2 ± 15.4 | 0 ± 0 |
| island | CoPH coverage | 10/10 | 10/10 | 86.5 ± 7.5 | 1.24 ± 0.11 | 25.6 ± 2.1 | 1.22 ± 0.10 | 81 ± 4 | 100 ± 0 | 136.6 ± 32.1 | 65486 ± 15369 |
| island | CoPH coverage_field | 10/10 | 10/10 | 102.6 ± 9.7 | 1.47 ± 0.14 | 30.2 ± 2.5 | 1.44 ± 0.12 | 81 ± 4 | 100 ± 0 | 117.3 ± 15.7 | 4041142 ± 571447 |
| island | CoPH coverage_frozen | 10/10 | 10/10 | 78.1 ± 7.2 | 1.12 ± 0.10 | 23.5 ± 2.1 | 1.12 ± 0.10 | 85 ± 4 | 100 ± 0 | 118.6 ± 22.1 | 56753 ± 10612 |
| island | frontier | 10/10 | 10/10 | 134.1 ± 11.8 | 1.92 ± 0.17 | 40.5 ± 3.3 | 1.93 ± 0.16 | 53 ± 3 | 95 ± 2 | 141.5 ± 14.0 | 0 ± 0 |
| island | auction | 10/10 | 10/10 | 95.8 ± 13.7 | 1.37 ± 0.20 | 29.0 ± 4.0 | 1.38 ± 0.19 | 75 ± 9 | 99 ± 2 | 114.0 ± 10.2 | 35623 ± 3231 |
| islands | CoPH off | 10/10 | 10/10 | 147.4 ± 12.8 | 2.11 ± 0.18 | 42.0 ± 3.2 | 2.00 ± 0.15 | 59 ± 3 | 91 ± 4 | 151.8 ± 9.9 | 0 ± 0 |
| islands | CoPH coverage | 9/10 | 10/10 | 93.4 ± 9.4 | 1.33 ± 0.13 | 27.2 ± 2.6 | 1.29 ± 0.12 | 80 ± 2 | 100 ± 0 | 120.1 ± 18.5 | 65319 ± 19485 |
| islands | CoPH coverage_field | 10/10 | 10/10 | 91.7 ± 7.5 | 1.31 ± 0.11 | 26.8 ± 2.1 | 1.27 ± 0.10 | 81 ± 3 | 100 ± 0 | 120.4 ± 22.2 | 4274186 ± 879882 |
| islands | CoPH coverage_frozen | 10/10 | 10/10 | 96.6 ± 11.3 | 1.38 ± 0.16 | 27.9 ± 3.0 | 1.33 ± 0.14 | 79 ± 3 | 100 ± 0 | 130.3 ± 16.7 | 62236 ± 8043 |
| islands | frontier | 10/10 | 10/10 | 134.0 ± 14.5 | 1.91 ± 0.21 | 40.2 ± 4.2 | 1.92 ± 0.20 | 57 ± 4 | 93 ± 6 | 142.3 ± 27.2 | 0 ± 0 |
| islands | auction | 10/10 | 10/10 | 83.0 ± 4.7 | 1.19 ± 0.07 | 25.3 ± 1.4 | 1.20 ± 0.07 | 80 ± 5 | 100 ± 0 | 103.3 ± 14.6 | 32284 ± 4640 |
| rooms | CoPH off | 8/10 | 8/10 | 165.8 ± 16.9 | 2.16 ± 0.22 | 46.2 ± 3.1 | 2.01 ± 0.13 | 56 ± 4 | 79 ± 9 | 169.2 ± 15.4 | 0 ± 0 |
| rooms | CoPH coverage | 9/10 | 9/10 | 111.4 ± 17.7 | 1.45 ± 0.23 | 32.1 ± 4.7 | 1.40 ± 0.20 | 64 ± 2 | 99 ± 2 | 129.0 ± 25.1 | 70384 ± 21661 |
| rooms | CoPH coverage_field | 10/10 | 10/10 | 128.0 ± 17.1 | 1.67 ± 0.22 | 36.3 ± 4.3 | 1.58 ± 0.19 | 62 ± 4 | 97 ± 4 | 133.8 ± 20.1 | 4889841 ± 885173 |
| rooms | CoPH coverage_frozen | 8/10 | 8/10 | 132.5 ± 37.8 | 1.73 ± 0.49 | 38.8 ± 10.8 | 1.69 ± 0.47 | 63 ± 3 | 93 ± 10 | 136.9 ± 35.8 | 80927 ± 26763 |
| rooms | frontier | 10/10 | 10/10 | 151.5 ± 10.8 | 1.98 ± 0.14 | 46.0 ± 3.0 | 2.00 ± 0.13 | 73 ± 3 | 86 ± 7 | 164.1 ± 18.8 | 0 ± 0 |
| rooms | auction | 10/10 | 10/10 | 111.7 ± 11.1 | 1.46 ± 0.14 | 33.8 ± 3.1 | 1.47 ± 0.14 | 69 ± 4 | 99 ± 1 | 114.2 ± 9.7 | 35785 ± 3272 |
| aisles | CoPH off | 0/10 | 2/10 | 243.6 ± 216.5 | 2.21 ± 1.97 | 72.1 ± 68.1 | 2.18 ± 2.06 | 52 ± 6 | 62 ± 10 | - | 0 ± 0 |
| aisles | CoPH coverage | 4/10 | 7/10 | 190.6 ± 57.0 | 1.73 ± 0.52 | 53.9 ± 14.9 | 1.63 ± 0.45 | 60 ± 3 | 84 ± 8 | 161.0 ± 35.8 | 115960 ± 23915 |
| aisles | CoPH coverage_field | 8/10 | 8/10 | 151.1 ± 23.5 | 1.37 ± 0.21 | 45.8 ± 7.1 | 1.39 ± 0.21 | 58 ± 3 | 87 ± 5 | 153.1 ± 23.1 | 6731740 ± 2252235 |
| aisles | CoPH coverage_frozen | 5/10 | 6/10 | 162.6 ± 48.7 | 1.48 ± 0.44 | 47.8 ± 11.2 | 1.45 ± 0.34 | 60 ± 3 | 87 ± 7 | 194.3 ± 72.5 | 116846 ± 21942 |
| aisles | frontier | 6/10 | 7/10 | 247.1 ± 34.3 | 2.25 ± 0.31 | 73.9 ± 9.1 | 2.24 ± 0.27 | 52 ± 3 | 75 ± 4 | 256.5 ± 31.6 | 0 ± 0 |
| aisles | auction | 9/10 | 10/10 | 198.6 ± 29.7 | 1.81 ± 0.27 | 60.5 ± 8.8 | 1.83 ± 0.27 | 61 ± 4 | 82 ± 4 | 200.1 ± 33.6 | 66172 ± 12190 |

## Failures

Outcomes as the ladder counts them. Stalled: a robot under 0.05 m/s with work to do for 10 s or more. Closest: the robots' closest approach (m; they touch under 0.6).

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gave way | closest (m) | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| open | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 27 | 0.71 | - |
| open | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 4 | 0.72 | - |
| island | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 26 | 0.72 | 0.19 |
| island | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 9 | 0.71 | 0.19 |
| islands | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 18 | 0.71 | 0.18 |
| islands | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 2 | 0.72 | 0.30 |
| rooms | frontier | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 11 | 0.71 | 0.18 |
| rooms | auction | 10 | 0 | 0 | 0 (0 / 0) | 0 | 2 | 9 | 0.72 | 0.18 |
| aisles | frontier | 6 | 0 | 0 | 4 (3 / 1) | 0 | 1 | 28 | 0.71 | 0.18 |
| aisles | auction | 9 | 0 | 0 | 1 (0 / 1) | 0 | 0 | 26 | 0.70 | 0.18 |

## Paired by seed

Arm minus arm on the same seeds (negative times are faster). Time and distance pair only the seeds both covered; task time only those both finished.

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | task time (s) | bytes |
|---|---|---|---|---|---|---|---|---|
| open | auction - frontier | 10 | 10 | -60.9 ± 16.6 | -18.0 ± 4.7 | 22 ± 4 | -46.1 ± 9.4 | 34174 ± 3827 |
| island | auction - frontier | 10 | 10 | -38.3 ± 20.5 | -11.5 ± 6.0 | 23 ± 9 | -27.5 ± 14.1 | 35623 ± 3231 |
| islands | auction - frontier | 10 | 10 | -51.0 ± 16.1 | -14.9 ± 4.6 | 23 ± 5 | -39.0 ± 22.8 | 32284 ± 4640 |
| rooms | auction - frontier | 10 | 10 | -39.8 ± 15.0 | -12.2 ± 4.2 | -4 ± 3 | -49.9 ± 21.0 | 35785 ± 3272 |
| aisles | auction - frontier | 10 | 7 | -52.6 ± 52.6 | -14.7 ± 15.3 | 8 ± 5 | -60.4 ± 60.9 | 66172 ± 12190 |
