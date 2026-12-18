# Demo 2c: episode series

8 series of one episode per floor, in the order open, island, islands, rooms, aisles. Each episode is demo 2c's `coverage` arm (the coverage layer, coverage messages, CoPH learning on), with its own spills. Each arm starts each episode from what its episode before ended with, of one kind of state; `fresh` carries nothing. A series' first episode carries nothing in any arm, so it is shared. Means ± 95 % t intervals over series.

| arm | carries |
|---|---|
| fresh | nothing |
| controller | controller |
| prior | prior |

## Done, episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 75 ± 39 |
| controller | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 75 ± 39 |
| prior | 100 ± 0 | 100 ± 0 | 100 ± 0 | 88 ± 30 | 62 ± 43 |
| controller - fresh | - | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| prior - fresh | - | 0 ± 0 | 0 ± 0 | -12 ± 30 | -12 ± 54 |

## Time to cover (s), episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 99.3 ± 9.9 | 88.8 ± 10.5 | 101.8 ± 18.4 | 115.5 ± 19.1 | 137.9 ± 13.3 |
| controller | 99.3 ± 9.9 | 88.8 ± 10.5 | 101.8 ± 18.4 | 115.5 ± 19.1 | 137.9 ± 13.3 |
| prior | 99.3 ± 9.9 | 98.7 ± 13.5 | 98.5 ± 9.1 | 131.6 ± 33.1 | 177.2 ± 44.3 |
| controller - fresh | - | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| prior - fresh | - | 9.9 ± 12.4 | -3.3 ± 21.6 | 14.0 ± 28.8 | 44.2 ± 49.2 |

## × shortest, episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 1.30 ± 0.13 | 1.27 ± 0.15 | 1.45 ± 0.26 | 1.51 ± 0.25 | 1.25 ± 0.12 |
| controller | 1.30 ± 0.13 | 1.27 ± 0.15 | 1.45 ± 0.26 | 1.51 ± 0.25 | 1.25 ± 0.12 |
| prior | 1.30 ± 0.13 | 1.41 ± 0.19 | 1.41 ± 0.13 | 1.72 ± 0.43 | 1.61 ± 0.40 |
| controller - fresh | - | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| prior - fresh | - | 0.14 ± 0.18 | -0.05 ± 0.31 | 0.18 ± 0.38 | 0.40 ± 0.45 |

## Covered by 60 s (%), episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 78 ± 3 | 84 ± 3 | 80 ± 4 | 64 ± 3 | 62 ± 3 |
| controller | 78 ± 3 | 84 ± 3 | 80 ± 4 | 64 ± 3 | 62 ± 3 |
| prior | 78 ± 3 | 79 ± 5 | 79 ± 4 | 64 ± 6 | 58 ± 3 |
| controller - fresh | - | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| prior - fresh | - | -5 ± 5 | -1 ± 5 | 0 ± 7 | -3 ± 3 |

## Task time (s), episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 113.6 ± 18.1 | 113.1 ± 19.3 | 118.5 ± 16.4 | 132.8 ± 22.1 | 140.6 ± 10.3 |
| controller | 113.6 ± 18.1 | 113.1 ± 19.3 | 118.5 ± 16.4 | 132.8 ± 22.1 | 140.6 ± 10.3 |
| prior | 113.6 ± 18.1 | 107.3 ± 16.4 | 113.1 ± 19.8 | 137.9 ± 28.7 | 214.6 ± 47.1 |
| controller - fresh | - | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| prior - fresh | - | -5.8 ± 14.4 | -5.5 ± 25.7 | 0.7 ± 19.0 | 82.8 ± 51.7 |

## Covered by both (%), episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 22 ± 11 | 31 ± 11 | 35 ± 7 | 27 ± 9 | 17 ± 4 |
| controller | 22 ± 11 | 31 ± 11 | 35 ± 7 | 27 ± 9 | 17 ± 4 |
| prior | 22 ± 11 | 21 ± 12 | 27 ± 17 | 29 ± 9 | 23 ± 8 |
| controller - fresh | - | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| prior - fresh | - | -10 ± 11 | -7 ± 18 | 2 ± 11 | 6 ± 8 |

## Gave way, episode by episode

| arm | 1 (open) | 2 (island) | 3 (islands) | 4 (rooms) | 5 (aisles) |
|---|---|---|---|---|---|
| fresh | 0.1 ± 0.3 | 0.1 ± 0.3 | 1.1 ± 1.8 | 0.5 ± 0.4 | 5.0 ± 9.9 |
| controller | 0.1 ± 0.3 | 0.1 ± 0.3 | 1.1 ± 1.8 | 0.5 ± 0.4 | 5.0 ± 9.9 |
| prior | 0.1 ± 0.3 | 0.1 ± 0.3 | 0.2 ± 0.6 | 1.2 ± 1.2 | 4.4 ± 7.1 |
| controller - fresh | - | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| prior - fresh | - | 0.0 ± 0.4 | -0.9 ± 1.2 | 0.8 ± 1.0 | -0.6 ± 13.1 |

## Each arm against fresh, over episodes 2 on

Per series, the mean over its episodes 2 on of arm minus fresh, then the mean ± 95 % t interval over series (negative times are faster).

| arm | done | time to cover (s) | × shortest | covered by 60 s (%) | task time (s) | covered by both (%) | gave way |
|---|---|---|---|---|---|---|---|
| controller - fresh | 0 ± 0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 |
| prior - fresh | -6 ± 19 | 13.3 ± 13.4 | 0.15 ± 0.18 | -2 ± 3 | 6.9 ± 17.8 | -2 ± 9 | -0.2 ± 3.4 |

## Outcomes, episode by episode

done / touched / wall / timeout, over series.

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 | 6/0/0/2 |
| controller | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 | 6/0/0/2 |
| prior | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 | 7/0/0/1 | 5/0/0/3 |

## What was carried

Per episode, what the robots started from (means over series and robots): damping and the policy's risk and barrier weights, the field cells carried (both robots), and each robot's carried share (cleaner, avoider; blocks). Damping and policy at the episode's end show what the learner made of it.

| arm | episode | damping in | policy in | field cells in | shares in | damping at end | policy at end |
|---|---|---|---|---|---|---|---|
| fresh | 1 | - | - | - | - | 0.850 ± 0.000 | 1.004 ± 0.007 / 2.000 ± 0.000 |
| fresh | 2 | - | - | - | - | 0.850 ± 0.000 | 1.002 ± 0.004 / 2.000 ± 0.000 |
| fresh | 3 | - | - | - | - | 0.850 ± 0.000 | 1.000 ± 0.001 / 2.000 ± 0.000 |
| fresh | 4 | - | - | - | - | 0.850 ± 0.000 | 1.001 ± 0.001 / 2.000 ± 0.000 |
| fresh | 5 | - | - | - | - | 0.850 ± 0.000 | 1.006 ± 0.007 / 2.000 ± 0.000 |
| controller | 1 | - | - | - | - | 0.850 ± 0.000 | 1.004 ± 0.007 / 2.000 ± 0.000 |
| controller | 2 | 0.850 ± 0.000 | 1.004 ± 0.007 / 2.000 ± 0.000 | - | - | 0.850 ± 0.000 | 1.006 ± 0.008 / 2.000 ± 0.000 |
| controller | 3 | 0.850 ± 0.000 | 1.006 ± 0.008 / 2.000 ± 0.000 | - | - | 0.850 ± 0.000 | 1.006 ± 0.008 / 2.000 ± 0.000 |
| controller | 4 | 0.850 ± 0.000 | 1.006 ± 0.008 / 2.000 ± 0.000 | - | - | 0.850 ± 0.000 | 1.007 ± 0.008 / 2.000 ± 0.000 |
| controller | 5 | 0.850 ± 0.000 | 1.007 ± 0.008 / 2.000 ± 0.000 | - | - | 0.850 ± 0.000 | 1.013 ± 0.013 / 2.000 ± 0.000 |
| prior | 1 | - | - | - | - | 0.850 ± 0.000 | 1.004 ± 0.007 / 2.000 ± 0.000 |
| prior | 2 | - | - | - | 21.8 ± 1.4 / 22.2 ± 1.4 | 0.850 ± 0.000 | 1.006 ± 0.010 / 2.000 ± 0.000 |
| prior | 3 | - | - | - | 20.2 ± 2.2 / 19.8 ± 2.2 | 0.850 ± 0.000 | 1.001 ± 0.001 / 2.000 ± 0.000 |
| prior | 4 | - | - | - | 22.6 ± 1.9 / 21.4 ± 1.9 | 0.850 ± 0.000 | 1.007 ± 0.015 / 2.000 ± 0.000 |
| prior | 5 | - | - | - | 24.9 ± 4.4 / 22.2 ± 2.9 | 0.850 ± 0.000 | 1.011 ± 0.012 / 2.000 ± 0.000 |
