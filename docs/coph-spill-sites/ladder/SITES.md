# Demo 2c with spills that recur

24 series of 5 episodes one per floor, in the order open, island, islands, rooms, aisles. Each episode is demo 2c (the coverage layer, coverage messages, CoPH learning on unless frozen). `recurring`: each series has 4 leak sites and each episode's 3 spills come at 3 of them. `fresh`: demo 2c's own spills, anywhere. Means ± 95 % t intervals over series.

The arms that carry sites follow the rule `pull`, with the avoider's early runs at sites off (spill_sites' docstring).

| arm | episode arm | sites |
|---|---|---|
| fresh | coverage | none |
| sites | coverage | remembered |
| oracle | coverage | truth |

## recurring spills

### Done

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 92 ± 12 |
| sites | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 92 ± 12 |
| oracle | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 92 ± 12 |
| sites - fresh | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| oracle - fresh | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

### Task time (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 106.3 ± 11.1 | 108.4 ± 11.7 | 115.0 ± 11.3 | 140.5 ± 11.1 | 188.4 ± 19.1 |
| sites | 106.3 ± 11.1 | 103.5 ± 8.6 | 108.6 ± 8.8 | 132.5 ± 7.3 | 176.6 ± 14.4 |
| oracle | 98.6 ± 4.5 | 98.3 ± 5.3 | 102.3 ± 6.3 | 132.3 ± 7.1 | 172.2 ± 13.7 |
| sites - fresh | 0.0 ± 0.0 | -5.0 ± 10.0 | -6.4 ± 8.8 | -8.0 ± 10.6 | -11.8 ± 18.2 |
| oracle - fresh | -7.6 ± 10.0 | -10.1 ± 9.8 | -12.7 ± 10.9 | -8.2 ± 11.0 | -16.1 ± 16.1 |

### Spill wait, appeared to cleaned (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 32.6 ± 7.0 | 36.6 ± 6.9 | 38.1 ± 7.4 | 45.3 ± 8.5 | 80.1 ± 15.8 |
| sites | 32.6 ± 7.0 | 34.8 ± 6.4 | 33.1 ± 5.7 | 43.3 ± 7.7 | 72.7 ± 13.8 |
| oracle | 29.6 ± 6.0 | 32.5 ± 5.4 | 31.4 ± 5.6 | 42.8 ± 7.3 | 71.4 ± 13.9 |
| sites - fresh | 0.0 ± 0.0 | -1.8 ± 3.5 | -5.0 ± 3.3 | -2.0 ± 5.0 | -7.3 ± 8.5 |
| oracle - fresh | -2.9 ± 4.0 | -4.1 ± 3.8 | -6.7 ± 4.1 | -2.5 ± 5.2 | -8.7 ± 8.0 |

### Spill found after (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 27.8 ± 6.9 | 31.7 ± 6.8 | 33.4 ± 7.2 | 37.9 ± 8.2 | 61.3 ± 12.2 |
| sites | 27.8 ± 6.9 | 29.9 ± 6.2 | 28.4 ± 5.6 | 37.5 ± 7.3 | 54.2 ± 9.5 |
| oracle | 24.9 ± 5.8 | 27.6 ± 5.2 | 26.6 ± 5.4 | 37.0 ± 6.9 | 53.2 ± 9.7 |
| sites - fresh | 0.0 ± 0.0 | -1.8 ± 3.5 | -5.0 ± 3.4 | -0.4 ± 4.6 | -7.2 ± 7.9 |
| oracle - fresh | -2.9 ± 4.0 | -4.1 ± 3.8 | -6.8 ± 4.2 | -0.9 ± 4.9 | -8.1 ± 7.4 |

### Time to cover (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 93.8 ± 3.8 | 90.4 ± 4.5 | 92.6 ± 5.1 | 121.8 ± 9.6 | 163.3 ± 14.5 |
| sites | 93.8 ± 3.8 | 90.9 ± 4.6 | 94.3 ± 4.8 | 124.2 ± 7.6 | 160.0 ± 11.9 |
| oracle | 95.5 ± 4.8 | 88.6 ± 3.4 | 94.3 ± 4.6 | 124.9 ± 7.8 | 160.0 ± 11.9 |
| sites - fresh | 0.0 ± 0.0 | 0.5 ± 4.1 | 1.7 ± 5.1 | 2.4 ± 9.6 | -3.3 ± 8.2 |
| oracle - fresh | 1.7 ± 3.3 | -1.8 ± 3.5 | 1.7 ± 5.1 | 3.1 ± 9.7 | -3.3 ± 8.2 |

### Avoider on wet floor (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 0.5 ± 0.5 | 0.5 ± 0.4 | 0.1 ± 0.2 | 1.1 ± 1.1 | 5.8 ± 3.2 |
| sites | 0.5 ± 0.5 | 0.5 ± 0.4 | 0.2 ± 0.3 | 0.6 ± 0.7 | 5.4 ± 2.9 |
| oracle | 0.3 ± 0.4 | 0.5 ± 0.4 | 0.2 ± 0.3 | 0.6 ± 0.7 | 5.0 ± 2.9 |
| sites - fresh | 0.0 ± 0.0 | -0.1 ± 0.1 | 0.1 ± 0.3 | -0.5 ± 0.6 | -0.4 ± 2.0 |
| oracle - fresh | -0.2 ± 0.4 | -0.1 ± 0.1 | 0.1 ± 0.3 | -0.5 ± 0.6 | -0.8 ± 1.9 |

### Cleaner's site looks

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| sites | 0.0 ± 0.0 | 0.6 ± 0.4 | 1.0 ± 0.5 | 0.8 ± 0.5 | 0.6 ± 0.4 |
| oracle | 0.3 ± 0.3 | 0.9 ± 0.5 | 0.9 ± 0.4 | 0.5 ± 0.3 | 0.5 ± 0.3 |
| sites - fresh | 0.0 ± 0.0 | 0.6 ± 0.4 | 1.0 ± 0.5 | 0.8 ± 0.5 | 0.6 ± 0.4 |
| oracle - fresh | 0.3 ± 0.3 | 0.9 ± 0.5 | 0.9 ± 0.4 | 0.5 ± 0.3 | 0.5 ± 0.3 |

### Distance driven, both (m)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 62.1 ± 5.9 | 62.9 ± 6.7 | 66.3 ± 6.5 | 76.9 ± 5.7 | 109.4 ± 10.3 |
| sites | 62.1 ± 5.9 | 60.3 ± 5.0 | 62.7 ± 4.8 | 73.5 ± 3.9 | 102.9 ± 7.8 |
| oracle | 58.2 ± 2.6 | 57.4 ± 3.1 | 59.1 ± 3.1 | 73.3 ± 3.8 | 100.5 ± 7.2 |
| sites - fresh | 0.0 ± 0.0 | -2.7 ± 5.6 | -3.7 ± 4.6 | -3.4 ± 5.3 | -6.5 ± 9.7 |
| oracle - fresh | -3.9 ± 5.3 | -5.5 ± 5.5 | -7.2 ± 5.9 | -3.6 ± 5.5 | -8.9 ± 8.5 |

### Each arm against fresh, over episodes 2 on

Per series, the mean over its episodes 2 on of arm minus fresh, then the mean ± 95 % t interval over series (negative times are faster).

| arm | done | task time (s) | spill wait, appeared to cleaned (s) | spill found after (s) | time to cover (s) | avoider on wet floor (s) | cleaner's site looks | distance driven, both (m) |
|---|---|---|---|---|---|---|---|---|
| sites - fresh | 0 ± 0 | -7.6 ± 5.9 | -4.0 ± 2.7 | -3.6 ± 2.5 | 0.4 ± 3.9 | -0.2 ± 0.6 | 0.8 ± 0.2 | -4.1 ± 3.2 |
| oracle - fresh | 0 ± 0 | -11.6 ± 5.9 | -5.5 ± 2.6 | -5.0 ± 2.4 | 0.0 ± 3.9 | -0.3 ± 0.6 | 0.7 ± 0.2 | -6.3 ± 3.2 |

Task time counts finished episodes only. Of the 96 pairs, those with a timeout on either side are left out: sites 2, oracle 2.

### Outcomes and sites carried in

done / touched / wall / timeout per episode, and the sites the cleaner started from.

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 24/0/0/0 | 24/0/0/0 | 24/0/0/0 | 24/0/0/0 | 22/0/0/2 |
| sites | 24/0/0/0 | 24/0/0/0, 2.9 ± 0.1 sites | 24/0/0/0, 3.8 ± 0.2 sites | 24/0/0/0, 4.0 ± 0.2 sites | 22/0/0/2, 4.1 ± 0.1 sites |
| oracle | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 22/0/0/2, 4.0 ± 0.0 sites |
