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
| island | coverage | 10/10 | 10/10 | 86.5 ± 7.5 | 1.24 ± 0.11 | 25.6 ± 2.1 | 1.22 ± 0.10 | 81 ± 4 | 100 ± 0 | 135.5 ± 31.1 | 64921 ± 14869 |
| island | coverage_field | 8/10 | 9/10 | 102.9 ± 12.0 | 1.47 ± 0.17 | 30.3 ± 3.0 | 1.44 ± 0.14 | 78 ± 8 | 95 ± 12 | 117.9 ± 20.4 | 5085761 ± 1740736 |
| island | coverage_frozen | 10/10 | 10/10 | 78.1 ± 7.2 | 1.12 ± 0.10 | 23.5 ± 2.1 | 1.12 ± 0.10 | 85 ± 4 | 100 ± 0 | 118.6 ± 22.1 | 56766 ± 10632 |
| islands | off | 9/10 | 9/10 | 145.5 ± 13.8 | 2.08 ± 0.20 | 41.7 ± 3.5 | 1.99 ± 0.17 | 59 ± 3 | 91 ± 5 | 150.5 ± 10.5 | 0 ± 0 |
| islands | coverage | 9/10 | 9/10 | 95.2 ± 15.7 | 1.36 ± 0.22 | 27.7 ± 4.5 | 1.32 ± 0.22 | 79 ± 3 | 97 ± 6 | 125.8 ± 28.4 | 68617 ± 22686 |
| islands | coverage_field | 7/10 | 8/10 | 96.2 ± 17.2 | 1.37 ± 0.25 | 28.3 ± 4.9 | 1.35 ± 0.23 | 80 ± 4 | 98 ± 3 | 107.2 ± 21.4 | 5545868 ± 2300091 |
| islands | coverage_frozen | 9/10 | 10/10 | 127.3 ± 52.8 | 1.82 ± 0.75 | 37.0 ± 15.4 | 1.76 ± 0.73 | 79 ± 3 | 100 ± 0 | 157.2 ± 49.6 | 81181 ± 24859 |
| rooms | off | 3/10 | 4/10 | 167.1 ± 35.9 | 2.18 ± 0.47 | 47.1 ± 7.6 | 2.05 ± 0.33 | 55 ± 3 | 74 ± 7 | 174.7 ± 50.6 | 0 ± 0 |
| rooms | coverage | 5/10 | 5/10 | 124.1 ± 47.5 | 1.62 ± 0.62 | 35.5 ± 12.3 | 1.54 ± 0.53 | 63 ± 2 | 85 ± 12 | 138.0 ± 47.3 | 104163 ± 29913 |
| rooms | coverage_field | 4/10 | 4/10 | 117.1 ± 15.2 | 1.53 ± 0.20 | 34.4 ± 4.0 | 1.50 ± 0.17 | 60 ± 2 | 84 ± 12 | 117.1 ± 15.2 | 7738938 ± 2418398 |
| rooms | coverage_frozen | 5/10 | 5/10 | 111.0 ± 10.6 | 1.45 ± 0.14 | 32.0 ± 1.9 | 1.39 ± 0.08 | 61 ± 3 | 81 ± 15 | 132.8 ± 45.8 | 103892 ± 31463 |
| aisles | off | 0/10 | 1/10 | 226.6 | 2.06 | 66.7 | 2.02 | 50 ± 5 | 59 ± 9 | - | 0 ± 0 |
| aisles | coverage | 1/10 | 1/10 | 206.2 | 1.87 | 55.0 | 1.67 | 59 ± 3 | 78 ± 7 | 251.2 | 136220 ± 4140 |
| aisles | coverage_field | 5/10 | 5/10 | 150.2 ± 23.2 | 1.37 ± 0.21 | 44.7 ± 5.9 | 1.36 ± 0.18 | 58 ± 3 | 86 ± 5 | 150.2 ± 23.2 | 7262894 ± 1624826 |
| aisles | coverage_frozen | 2/10 | 2/10 | 191.6 ± 689.2 | 1.74 ± 6.27 | 53.9 ± 147.9 | 1.63 ± 4.48 | 59 ± 4 | 81 ± 8 | 229.3 ± 865.3 | 133740 ± 14173 |

## Failures

Each episode ends one way: done (floor covered, every spill cleaned), robots touched, a wall hit, or the 300 s horizon with work left (the floor, a spill, or both). Stalled: a robot stuck (under 0.05 m/s with work to do) for 10 s or more, with why at its start: no way on (the router found no clear straight line to its waypoint), no route, or held by the other robot. Spills unseen: spills the cleaner never knew of. Gate: updates CoPH's validation gate rejected, of those it judged (none are judged with learning off). Closest to a wall: the nearest any robot's centre came to a wall's drawn surface over the arm's episodes; under 0.3 m the drawn robot overlapped the drawn wall, and at 0.12 m it hits.

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gate rejected | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|
| open | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 41/2864 | - |
| open | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 57/2672 | - |
| open | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 64/2348 | - |
| open | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | - | - |
| island | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 82/2930 | 0.17 |
| island | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 52/2832 | 0.17 |
| island | coverage_field | 8 | 0 | 0 | 2 (1 / 2) | 2 (no way on 2) | 2 | 39/3226 | 0.18 |
| island | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | - | 0.17 |
| islands | off | 9 | 0 | 0 | 1 (1 / 1) | 1 (held 1) | 1 | 45/3456 | 0.17 |
| islands | coverage | 9 | 0 | 0 | 1 (1 / 1) | 2 (no way on 2) | 2 | 59/2994 | 0.18 |
| islands | coverage_field | 7 | 0 | 0 | 3 (2 / 3) | 3 (no way on 3) | 4 | 47/3446 | 0.21 |
| islands | coverage_frozen | 9 | 0 | 0 | 1 (0 / 1) | 3 (no way on 3) | 1 | - | 0.17 |
| rooms | off | 3 | 0 | 0 | 7 (6 / 5) | 9 (no way on 9) | 9 | 46/5476 | 0.18 |
| rooms | coverage | 5 | 0 | 0 | 5 (5 / 5) | 8 (no way on 7, held 1) | 8 | 89/4574 | 0.17 |
| rooms | coverage_field | 4 | 0 | 0 | 6 (6 / 4) | 6 (no way on 5, held 1) | 7 | 496/4736 | 0.17 |
| rooms | coverage_frozen | 5 | 0 | 0 | 5 (5 / 5) | 4 (no way on 4) | 13 | - | 0.17 |
| aisles | off | 0 | 0 | 0 | 10 (9 / 10) | 8 (no way on 6, no route 1, held 1) | 14 | 19/6260 | 0.17 |
| aisles | coverage | 1 | 0 | 0 | 9 (9 / 9) | 9 (no way on 7, no route 1, held 2, other 1) | 14 | 38/6158 | 0.17 |
| aisles | coverage_field | 5 | 0 | 0 | 5 (5 / 5) | 6 (no way on 5, other 2) | 3 | 48/4698 | 0.18 |
| aisles | coverage_frozen | 2 | 0 | 0 | 8 (8 / 8) | 7 (no way on 4, no route 2, held 1) | 13 | - | 0.17 |

## Learning and communication, paired by seed

Arm minus arm on the same seeds (negative times are faster). Time and distance pair only the seeds both arms covered (both covered), and task time only those both finished; the other columns pair every seed. Learning on - off is coverage - coverage_frozen.

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | task time (s) | avoider on wet floor (s) | bytes |
|---|---|---|---|---|---|---|---|---|---|
| open | learning on - off | 10 | 10 | 1.7 ± 9.0 | -0.3 ± 2.7 | 1 ± 4 | 14.9 ± 15.1 | -1.9 ± 2.0 | 7175 ± 7327 |
| open | coverage messages - nothing | 10 | 10 | -42.2 ± 14.4 | -12.6 ± 4.2 | 7 ± 6 | -9.3 ± 19.5 | 0.0 ± 0.0 | 61674 ± 11241 |
| open | + field packets - coverage messages | 10 | 10 | 7.7 ± 8.9 | 2.1 ± 2.7 | -2 ± 3 | -15.5 ± 18.9 | 0.0 ± 0.0 | 3730073 ± 836544 |
| island | learning on - off | 10 | 10 | 8.3 ± 9.3 | 2.2 ± 2.7 | -4 ± 4 | 16.9 ± 38.0 | -2.0 ± 2.2 | 8155 ± 18185 |
| island | coverage messages - nothing | 10 | 10 | -48.3 ± 15.4 | -14.3 ± 4.5 | 11 ± 5 | -4.7 ± 28.8 | -0.1 ± 0.1 | 64921 ± 14869 |
| island | + field packets - coverage messages | 10 | 9 | 15.6 ± 13.7 | 4.4 ± 3.5 | -3 ± 8 | -21.2 ± 39.0 | 2.1 ± 3.7 | 5020840 ± 1743501 |
| islands | learning on - off | 10 | 9 | -33.9 ± 63.7 | -10.2 ± 18.3 | 0 ± 4 | -31.6 ± 62.3 | -4.2 ± 5.2 | -12564 ± 34371 |
| islands | coverage messages - nothing | 10 | 8 | -47.5 ± 25.4 | -13.1 ± 7.0 | 20 ± 3 | -24.0 ± 34.7 | -0.1 ± 0.9 | 68617 ± 22686 |
| islands | + field packets - coverage messages | 10 | 7 | 9.1 ± 24.9 | 2.8 ± 7.2 | 1 ± 3 | -13.3 ± 28.6 | 0.0 ± 0.0 | 5477251 ± 2292878 |
| rooms | learning on - off | 10 | 3 | 29.1 ± 116.6 | 7.3 ± 30.1 | 1 ± 4 | 3.7 ± 7.8 | 25.6 ± 54.2 | 272 ± 38139 |
| rooms | coverage messages - nothing | 10 | 3 | -65.8 ± 57.0 | -17.1 ± 12.0 | 8 ± 4 | -63.6 ± 53.4 | 26.5 ± 55.3 | 104163 ± 29913 |
| rooms | + field packets - coverage messages | 10 | 4 | 10.0 ± 15.6 | 3.3 ± 4.5 | -3 ± 2 | -7.3 ± 51.1 | -25.4 ± 55.4 | 7634774 ± 2391694 |
| aisles | learning on - off | 10 | 1 | -39.7 | -10.6 | -0 ± 1 | -46.2 | -18.0 ± 32.4 | 2480 ± 15948 |
| aisles | coverage messages - nothing | 10 | 1 | -20.4 | -11.7 | 9 ± 5 | - | 18.8 ± 41.8 | 136220 ± 4140 |
| aisles | + field packets - coverage messages | 10 | 0 | - | - | -1 ± 2 | - | -19.6 ± 41.5 | 7126674 ± 1625727 |
