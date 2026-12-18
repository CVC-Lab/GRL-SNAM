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
| open | off | 10/10 | 10/10 | 150.3 ± 15.1 | 1.96 ± 0.20 | 44.4 ± 4.2 | 1.93 ± 0.18 | 70 ± 6 | 93 ± 3 | 150.3 ± 15.1 | 5 ± 12 |
| open | coverage | 10/10 | 10/10 | 89.9 ± 5.9 | 1.17 ± 0.08 | 27.1 ± 1.8 | 1.18 ± 0.08 | 79 ± 2 | 100 ± 0 | 113.8 ± 22.2 | 54801 ± 10675 |
| open | coverage_field | 10/10 | 10/10 | 101.3 ± 7.2 | 1.32 ± 0.09 | 30.4 ± 2.1 | 1.32 ± 0.09 | 76 ± 3 | 100 ± 0 | 117.9 ± 25.8 | 3978695 ± 855598 |
| open | coverage_frozen | 10/10 | 10/10 | 93.4 ± 8.7 | 1.22 ± 0.11 | 29.1 ± 2.4 | 1.26 ± 0.10 | 77 ± 4 | 100 ± 0 | 121.0 ± 19.0 | 58320 ± 9091 |
| island | off | 10/10 | 10/10 | 133.1 ± 8.3 | 1.90 ± 0.12 | 39.2 ± 2.3 | 1.87 ± 0.11 | 69 ± 6 | 95 ± 3 | 137.1 ± 12.5 | 6 ± 12 |
| island | coverage | 10/10 | 10/10 | 82.5 ± 5.0 | 1.18 ± 0.07 | 24.4 ± 1.4 | 1.16 ± 0.06 | 81 ± 4 | 100 ± 0 | 119.9 ± 23.0 | 57312 ± 11015 |
| island | coverage_field | 10/10 | 10/10 | 100.7 ± 8.2 | 1.44 ± 0.12 | 29.9 ± 2.4 | 1.43 ± 0.12 | 81 ± 4 | 100 ± 0 | 115.8 ± 18.1 | 3933886 ± 638525 |
| island | coverage_frozen | 10/10 | 10/10 | 78.9 ± 7.5 | 1.13 ± 0.11 | 23.6 ± 2.3 | 1.12 ± 0.11 | 85 ± 4 | 100 ± 0 | 131.2 ± 24.7 | 62804 ± 11808 |
| islands | off | 10/10 | 10/10 | 146.0 ± 15.4 | 2.09 ± 0.22 | 41.3 ± 3.6 | 1.97 ± 0.17 | 59 ± 2 | 94 ± 4 | 156.1 ± 19.6 | 16 ± 26 |
| islands | coverage | 10/10 | 10/10 | 94.9 ± 8.5 | 1.36 ± 0.12 | 27.8 ± 2.5 | 1.32 ± 0.12 | 80 ± 3 | 100 ± 0 | 130.3 ± 24.3 | 62069 ± 11687 |
| islands | coverage_field | 10/10 | 10/10 | 95.4 ± 13.3 | 1.36 ± 0.19 | 27.8 ± 3.4 | 1.32 ± 0.16 | 82 ± 3 | 100 ± 0 | 120.0 ± 23.4 | 4297951 ± 944218 |
| islands | coverage_frozen | 10/10 | 10/10 | 96.1 ± 9.7 | 1.37 ± 0.14 | 28.1 ± 2.9 | 1.34 ± 0.14 | 79 ± 4 | 100 ± 0 | 129.7 ± 19.0 | 61859 ± 9132 |
| rooms | off | 10/10 | 10/10 | 170.5 ± 15.2 | 2.22 ± 0.20 | 48.6 ± 3.9 | 2.11 ± 0.17 | 57 ± 3 | 83 ± 4 | 180.7 ± 26.4 | 32 ± 32 |
| rooms | coverage | 10/10 | 10/10 | 115.1 ± 16.3 | 1.50 ± 0.21 | 32.3 ± 4.0 | 1.41 ± 0.17 | 64 ± 2 | 98 ± 2 | 137.5 ± 23.8 | 65851 ± 11411 |
| rooms | coverage_field | 10/10 | 10/10 | 123.1 ± 13.5 | 1.61 ± 0.18 | 35.5 ± 3.6 | 1.54 ± 0.16 | 63 ± 3 | 98 ± 2 | 130.6 ± 16.7 | 4644110 ± 761053 |
| rooms | coverage_frozen | 10/10 | 10/10 | 129.7 ± 21.7 | 1.69 ± 0.28 | 36.7 ± 5.9 | 1.59 ± 0.26 | 64 ± 2 | 96 ± 4 | 138.4 ± 20.1 | 66370 ± 9727 |
| aisles | off | 9/10 | 9/10 | 220.3 ± 22.7 | 2.00 ± 0.21 | 65.5 ± 6.3 | 1.98 ± 0.19 | 54 ± 5 | 75 ± 5 | 220.3 ± 22.7 | 77 ± 60 |
| aisles | coverage | 10/10 | 10/10 | 147.2 ± 10.5 | 1.34 ± 0.10 | 43.8 ± 3.0 | 1.33 ± 0.09 | 62 ± 2 | 89 ± 4 | 172.7 ± 25.4 | 83170 ± 12061 |
| aisles | coverage_field | 10/10 | 10/10 | 144.6 ± 10.7 | 1.31 ± 0.10 | 43.8 ± 3.0 | 1.33 ± 0.09 | 60 ± 2 | 90 ± 4 | 147.8 ± 14.7 | 5199784 ± 588214 |
| aisles | coverage_frozen | 10/10 | 10/10 | 146.7 ± 12.3 | 1.33 ± 0.11 | 44.0 ± 3.5 | 1.33 ± 0.11 | 62 ± 1 | 91 ± 3 | 174.2 ± 21.7 | 83962 ± 10258 |

## Failures

Each episode ends one way: done (floor covered, every spill cleaned), robots touched, a wall hit, or the 300 s horizon with work left (the floor, a spill, or both). Stalled: a robot stuck (under 0.05 m/s with work to do) for 10 s or more, with why at its start: no way on (the router found no clear straight line to its waypoint), no route, or held by the other robot. Spills unseen: spills the cleaner never knew of. Gate: updates CoPH's validation gate rejected, of those it judged (none are judged with learning off). Closest to a wall: the nearest any robot's centre came to a wall's drawn surface over the arm's episodes; under 0.3 m the drawn robot overlapped the drawn wall, and at 0.12 m it hits.

| floor | arm | done | touched | wall | timeout (floor left / spill left) | stalled | spills unseen | gate rejected | closest to a wall (m) |
|---|---|---|---|---|---|---|---|---|---|
| open | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 44/3140 | - |
| open | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 53/2380 | - |
| open | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 91/2464 | - |
| open | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | - | - |
| island | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 63/2866 | 0.17 |
| island | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 41/2506 | 0.17 |
| island | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 35/2420 | 0.17 |
| island | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | - | 0.17 |
| islands | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 46/3260 | 0.17 |
| islands | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | 51/2722 | 0.17 |
| islands | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 1 | 61/2512 | 0.17 |
| islands | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 0 | - | 0.17 |
| rooms | off | 10 | 0 | 0 | 0 (0 / 0) | 0 | 3 | 66/3774 | 0.17 |
| rooms | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 2 | 124/2872 | 0.17 |
| rooms | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 3 | 113/2730 | 0.17 |
| rooms | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 1 (held 1) | 3 | - | 0.17 |
| aisles | off | 9 | 0 | 0 | 1 (1 / 0) | 0 | 2 | 48/4766 | 0.17 |
| aisles | coverage | 10 | 0 | 0 | 0 (0 / 0) | 0 | 2 | 78/3606 | 0.17 |
| aisles | coverage_field | 10 | 0 | 0 | 0 (0 / 0) | 0 | 2 | 66/3090 | 0.17 |
| aisles | coverage_frozen | 10 | 0 | 0 | 0 (0 / 0) | 0 | 2 | - | 0.17 |

## Learning and communication, paired by seed

Arm minus arm on the same seeds (negative times are faster). Time and distance pair only the seeds both arms covered (both covered), and task time only those both finished; the other columns pair every seed. Learning on - off is coverage - coverage_frozen.

| floor | comparison | seeds | both covered | time to cover (s) | distance (m) | covered by 60 s (points) | task time (s) | avoider on wet floor (s) | bytes |
|---|---|---|---|---|---|---|---|---|---|
| open | learning on - off | 10 | 10 | -3.5 ± 8.1 | -2.0 ± 2.3 | 2 ± 4 | -7.2 ± 26.5 | -3.2 ± 1.8 | -3519 ± 12749 |
| open | coverage messages - nothing | 10 | 10 | -60.4 ± 16.8 | -17.2 ± 4.6 | 10 ± 6 | -36.5 ± 25.8 | 0.0 ± 0.0 | 54796 ± 10678 |
| open | + field packets - coverage messages | 10 | 10 | 11.4 ± 6.1 | 3.2 ± 1.8 | -4 ± 3 | 4.1 ± 20.5 | 0.0 ± 0.0 | 3923894 ± 849080 |
| island | learning on - off | 10 | 10 | 3.6 ± 8.6 | 0.8 ± 2.6 | -3 ± 4 | -11.3 ± 30.5 | -2.7 ± 3.0 | -5491 ± 14640 |
| island | coverage messages - nothing | 10 | 10 | -50.5 ± 10.9 | -14.8 ± 3.1 | 12 ± 6 | -17.2 ± 22.2 | 0.0 ± 0.0 | 57307 ± 11013 |
| island | + field packets - coverage messages | 10 | 10 | 18.2 ± 7.5 | 5.5 ± 2.3 | -0 ± 5 | -4.1 ± 23.6 | 0.0 ± 0.0 | 3876573 ± 633382 |
| islands | learning on - off | 10 | 10 | -1.2 ± 8.1 | -0.3 ± 2.3 | 1 ± 4 | 0.6 ± 17.2 | -3.6 ± 3.5 | 210 ± 8475 |
| islands | coverage messages - nothing | 10 | 10 | -51.1 ± 21.3 | -13.6 ± 5.1 | 21 ± 4 | -25.8 ± 26.7 | -0.8 ± 2.0 | 62053 ± 11693 |
| islands | + field packets - coverage messages | 10 | 10 | 0.5 ± 8.8 | -0.0 ± 2.2 | 2 ± 2 | -10.2 ± 13.8 | -0.0 ± 0.1 | 4235882 ± 934557 |
| rooms | learning on - off | 10 | 10 | -14.6 ± 15.5 | -4.3 ± 4.1 | -0 ± 3 | -0.9 ± 12.4 | 0.6 ± 1.8 | -519 ± 5955 |
| rooms | coverage messages - nothing | 10 | 10 | -55.4 ± 19.2 | -16.3 ± 4.6 | 7 ± 4 | -43.2 ± 27.5 | 1.5 ± 3.1 | 65818 ± 11415 |
| rooms | + field packets - coverage messages | 10 | 10 | 8.1 ± 18.5 | 3.2 ± 4.4 | -1 ± 4 | -6.9 ± 17.1 | -1.1 ± 1.8 | 4578260 ± 753194 |
| aisles | learning on - off | 10 | 10 | 0.5 ± 6.9 | -0.3 ± 2.0 | 0 ± 2 | -1.5 ± 23.3 | -2.6 ± 4.0 | -792 ± 11094 |
| aisles | coverage messages - nothing | 10 | 9 | -73.0 ± 27.2 | -21.5 ± 7.3 | 8 ± 5 | -44.7 ± 27.0 | 1.0 ± 2.3 | 83093 ± 12057 |
| aisles | + field packets - coverage messages | 10 | 10 | -2.6 ± 13.1 | -0.0 ± 3.7 | -2 ± 2 | -24.9 ± 24.6 | -0.7 ± 3.6 | 5116613 ± 584552 |
