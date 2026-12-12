# Demo 2c: the topology ladder

Two robots on CoPH cover a floor while spills appear, on five floors of growing topological complexity (Yi Wang, 2026-12-09: obstacles with different topology). Each is compared with two references that know the whole floor and cover it at 0.3 m/s along the same lanes: a greedy pair, and the shortest pair of routes (a min-max travelling-salesman problem). The references only cover: they clean no spills and never meet, so their times are floors under the robots'. Means ± 95 % t intervals over seeds.

## The floors and the references

| floor | shape | blocks | holes | doorways | dead ends | greedy: m (s) | shortest: m (s) | bound (m) | shortest covers by 60 s / 120 s |
|---|---|---|---|---|---|---|---|---|---|
| open | one open room | 48 | 0 | 0 | 0 | 27 (90) | 23 (77) | optimal | 79 % / 100 % |
| island | one 2 x 2 island in the middle: one hole, a loop around it | 44 | 1 | 0 | 0 | 25 (83) | 21 (70) | optimal | 86 % / 100 % |
| islands | two 1 x 2 islands: two holes | 44 | 2 | 0 | 0 | 27 (90) | 21 (70) | optimal | 86 % / 100 % |
| rooms | three rooms joined by two 1 m doorways in a row: no loop | 48 | 0 | 2 | 0 | 31 (103) | 23 (77) | optimal | 79 % / 100 % |
| aisles | six dead-end aisles, 1 m wide and 6 m deep, off a 2 m hall | 48 | 0 | 0 | 6 | 37 (123) | 33 (110) | 32 | 65 % / 100 % |

## Coverage, per floor and arm

Time and distance to full coverage are over the episodes that covered the whole floor (covered), and task time over those that were done; with one episode there is no interval. "× shortest" divides by the shortest routes' (1.0 would match them). Distance is the longer robot's path when the floor was covered.

| floor | arm | done | covered | time to cover (s) | × shortest | distance to cover (m) | × shortest | covered by 60 s (%) | by 120 s (%) | task time (s) | bytes per episode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open | off | 10/10 | 10/10 | 134.2 ± 13.5 | 1.75 ± 0.18 | 40.5 ± 4.0 | 1.76 ± 0.17 | 72 ± 6 | 95 ± 3 | 137.1 ± 11.6 | 0 ± 0 |
| open | coverage | 10/10 | 10/10 | 92.0 ± 8.6 | 1.20 ± 0.11 | 27.8 ± 2.6 | 1.21 ± 0.11 | 79 ± 2 | 100 ± 0 | 127.7 ± 23.4 | 61674 ± 11241 |
| open | coverage_field | 10/10 | 10/10 | 99.7 ± 6.1 | 1.30 ± 0.08 | 29.9 ± 1.8 | 1.30 ± 0.08 | 77 ± 3 | 100 ± 0 | 112.2 ± 24.4 | 3791748 ± 844234 |
| open | coverage_frozen | 10/10 | 10/10 | 90.3 ± 7.1 | 1.18 ± 0.09 | 28.1 ± 1.9 | 1.22 ± 0.08 | 78 ± 3 | 100 ± 0 | 112.8 ± 18.8 | 54499 ± 9053 |
| island | off | 10/10 | 10/10 | 134.8 ± 9.5 | 1.93 ± 0.14 | 39.9 ± 2.7 | 1.90 ± 0.13 | 70 ± 6 | 95 ± 3 | 140.2 ± 15.4 | 0 ± 0 |
| island | coverage | 10/10 | 10/10 | 86.5 ± 7.5 | 1.24 ± 0.11 | 25.6 ± 2.1 | 1.22 ± 0.10 | 81 ± 4 | 100 ± 0 | 136.6 ± 32.1 | 65486 ± 15369 |
| island | coverage_field | 10/10 | 10/10 | 102.6 ± 9.7 | 1.47 ± 0.14 | 30.2 ± 2.5 | 1.44 ± 0.12 | 81 ± 4 | 100 ± 0 | 117.3 ± 15.7 | 4041142 ± 571447 |
| island | coverage_frozen | 10/10 | 10/10 | 78.1 ± 7.2 | 1.12 ± 0.10 | 23.5 ± 2.1 | 1.12 ± 0.10 | 85 ± 4 | 100 ± 0 | 118.6 ± 22.1 | 56753 ± 10612 |
| islands | off | 10/10 | 10/10 | 147.4 ± 12.8 | 2.11 ± 0.18 | 42.0 ± 3.2 | 2.00 ± 0.15 | 59 ± 3 | 91 ± 4 | 151.8 ± 9.9 | 0 ± 0 |
| islands | coverage | 9/10 | 10/10 | 93.4 ± 9.4 | 1.33 ± 0.13 | 27.2 ± 2.6 | 1.29 ± 0.12 | 80 ± 2 | 100 ± 0 | 120.1 ± 18.5 | 65319 ± 19485 |
| islands | coverage_field | 10/10 | 10/10 | 91.7 ± 7.5 | 1.31 ± 0.11 | 26.8 ± 2.1 | 1.27 ± 0.10 | 81 ± 3 | 100 ± 0 | 120.4 ± 22.2 | 4274186 ± 879882 |
| islands | coverage_frozen | 10/10 | 10/10 | 96.6 ± 11.3 | 1.38 ± 0.16 | 27.9 ± 3.0 | 1.33 ± 0.14 | 79 ± 3 | 100 ± 0 | 130.3 ± 16.7 | 62236 ± 8043 |
| rooms | off | 8/10 | 8/10 | 165.8 ± 16.9 | 2.16 ± 0.22 | 46.2 ± 3.1 | 2.01 ± 0.13 | 56 ± 4 | 79 ± 9 | 169.2 ± 15.4 | 0 ± 0 |
| rooms | coverage | 9/10 | 9/10 | 111.4 ± 17.7 | 1.45 ± 0.23 | 32.1 ± 4.7 | 1.40 ± 0.20 | 64 ± 2 | 99 ± 2 | 129.0 ± 25.1 | 70384 ± 21661 |
| rooms | coverage_field | 10/10 | 10/10 | 128.0 ± 17.1 | 1.67 ± 0.22 | 36.3 ± 4.3 | 1.58 ± 0.19 | 62 ± 4 | 97 ± 4 | 133.8 ± 20.1 | 4889841 ± 885173 |
| rooms | coverage_frozen | 8/10 | 8/10 | 132.5 ± 37.8 | 1.73 ± 0.49 | 38.8 ± 10.8 | 1.69 ± 0.47 | 63 ± 3 | 93 ± 10 | 136.9 ± 35.8 | 80927 ± 26763 |
| aisles | off | 0/10 | 2/10 | 243.6 ± 216.5 | 2.21 ± 1.97 | 72.1 ± 68.1 | 2.18 ± 2.06 | 52 ± 6 | 62 ± 10 | - | 0 ± 0 |
| aisles | coverage | 4/10 | 7/10 | 190.6 ± 57.0 | 1.73 ± 0.52 | 53.9 ± 14.9 | 1.63 ± 0.45 | 60 ± 3 | 84 ± 8 | 161.0 ± 35.8 | 115960 ± 23915 |
| aisles | coverage_field | 8/10 | 8/10 | 151.1 ± 23.5 | 1.37 ± 0.21 | 45.8 ± 7.1 | 1.39 ± 0.21 | 58 ± 3 | 87 ± 5 | 153.1 ± 23.1 | 6731740 ± 2252235 |
| aisles | coverage_frozen | 5/10 | 6/10 | 162.6 ± 48.7 | 1.48 ± 0.44 | 47.8 ± 11.2 | 1.45 ± 0.34 | 60 ± 3 | 87 ± 7 | 194.3 ± 72.5 | 116846 ± 21942 |

## Failures

Each episode ends one way: done (floor covered, every spill cleaned), robots touched, a wall hit, or the 300 s horizon with work left (the floor, a spill, or both). Stalled: a robot stuck (under 0.05 m/s with work to do) for 10 s or more, with why at its start: no way on (the router found no clear straight line to its waypoint), no route, or held by the other robot. Spills unseen: spills the cleaner never knew of. Gate: updates CoPH's validation gate rejected, of those it judged (none are judged with learning off). Closest to a wall: the nearest any robot's centre came to a wall's drawn surface over the arm's episodes; under 0.3 m the drawn robot overlapped the drawn wall, and at 0.12 m it hits.

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gate rejected | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|
| open | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 41/2864 | - |
| open | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 57/2672 | - |
| open | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 64/2348 | - |
| open | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | - | - |
| island | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 82/2930 | 0.17 |
| island | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 51/2854 | 0.17 |
| island | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 41/2454 | 0.18 |
| island | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | - | 0.17 |
| islands | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 46/3172 | 0.17 |
| islands | coverage | 9 | 0 | 0 | 1 (0 / 1) | 0 | 1 | 61/2886 | 0.18 |
| islands | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 50/2516 | 0.18 |
| islands | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | - | 0.17 |
| rooms | off | 8 | 0 | 0 | 2 (2 / 2) | 0 | 6 | 64/4076 | 0.18 |
| rooms | coverage | 9 | 0 | 0 | 1 (1 / 1) | 1 (held 1) | 2 | 102/3054 | 0.17 |
| rooms | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 3 | 82/2796 | 0.17 |
| rooms | coverage_frozen | 8 | 0 | 0 | 2 (2 / 2) | 1 (other 1) | 7 | - | 0.17 |
| aisles | off | 0 | 0 | 0 | 10 (8 / 9) | 7 (no route 3, held 4, other 1) | 11 | 59/6260 | 0.17 |
| aisles | coverage | 4 | 0 | 0 | 6 (3 / 6) | 3 (held 3) | 8 | 60/5102 | 0.17 |
| aisles | coverage_field | 8 | 0 | 0 | 2 (2 / 2) | 2 (held 1, other 1) | 2 | 58/3812 | 0.17 |
| aisles | coverage_frozen | 5 | 0 | 0 | 5 (4 / 5) | 4 (no route 1, held 2, other 1) | 7 | - | 0.17 |

## Learning and communication, paired by seed

Arm minus arm on the same seeds (negative times are faster). Time and distance pair only the seeds both arms covered (both covered), and task time only those both finished; the other columns pair every seed. Learning on - off is coverage - coverage_frozen.

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | task time (s) | avoider on wet floor (s) | bytes |
|---|---|---|---|---|---|---|---|---|---|
| open | learning on - off | 10 | 10 | 1.7 ± 9.0 | -0.3 ± 2.7 | 1 ± 4 | 14.9 ± 15.1 | -1.9 ± 2.0 | 7175 ± 7327 |
| open | coverage messages - nothing | 10 | 10 | -42.2 ± 14.4 | -12.6 ± 4.2 | 7 ± 6 | -9.3 ± 19.5 | 0.0 ± 0.0 | 61674 ± 11241 |
| open | + field packets - coverage messages | 10 | 10 | 7.7 ± 8.9 | 2.1 ± 2.7 | -2 ± 3 | -15.5 ± 18.9 | 0.0 ± 0.0 | 3730073 ± 836544 |
| island | learning on - off | 10 | 10 | 8.3 ± 9.3 | 2.2 ± 2.7 | -4 ± 4 | 18.0 ± 38.1 | -1.6 ± 1.6 | 8733 ± 18218 |
| island | coverage messages - nothing | 10 | 10 | -48.3 ± 15.4 | -14.3 ± 4.5 | 11 ± 5 | -3.6 ± 29.7 | -0.1 ± 0.1 | 65486 ± 15369 |
| island | + field packets - coverage messages | 10 | 10 | 16.1 ± 11.2 | 4.6 ± 3.0 | -1 ± 4 | -19.3 ± 32.3 | 0.4 ± 1.0 | 3975656 ± 568498 |
| islands | learning on - off | 10 | 10 | -3.1 ± 11.8 | -0.8 ± 3.1 | 1 ± 3 | -10.3 ± 20.0 | -4.6 ± 4.8 | 3083 ± 19685 |
| islands | coverage messages - nothing | 10 | 10 | -53.9 ± 18.0 | -14.8 ± 4.5 | 20 ± 3 | -30.1 ± 25.2 | 0.0 ± 0.8 | 65319 ± 19485 |
| islands | + field packets - coverage messages | 10 | 10 | -1.7 ± 8.3 | -0.4 ± 2.2 | 1 ± 1 | -6.2 ± 20.1 | -0.1 ± 0.3 | 4208866 ± 866059 |
| rooms | learning on - off | 10 | 8 | -23.2 ± 31.0 | -6.7 ± 8.6 | 1 ± 3 | -15.0 ± 33.5 | 1.0 ± 2.3 | -10543 ± 14987 |
| rooms | coverage messages - nothing | 10 | 7 | -50.3 ± 32.1 | -12.4 ± 7.7 | 8 ± 5 | -49.4 ± 30.9 | 0.9 ± 3.7 | 70384 ± 21661 |
| rooms | + field packets - coverage messages | 10 | 9 | 16.0 ± 9.8 | 4.0 ± 2.1 | -2 ± 3 | 4.7 ± 18.8 | -1.5 ± 3.4 | 4819457 ± 877966 |
| aisles | learning on - off | 10 | 5 | 4.9 ± 23.5 | 0.2 ± 5.8 | -0 ± 1 | -6.2 ± 35.9 | -20.1 ± 34.2 | -887 ± 15689 |
| aisles | coverage messages - nothing | 10 | 1 | 37.4 | -1.2 | 8 ± 5 | - | -21.3 ± 51.4 | 115960 ± 23915 |
| aisles | + field packets - coverage messages | 10 | 6 | -41.4 ± 61.5 | -9.4 ± 14.2 | -2 ± 2 | -2.4 ± 52.8 | -2.2 ± 5.2 | 6615781 ± 2251015 |
