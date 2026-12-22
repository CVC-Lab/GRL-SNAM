# Demo 2c with spills that recur

24 series of 5 episodes on the open floor. Each episode is demo 2c (the coverage layer, coverage messages, CoPH learning on unless frozen). `recurring`: each series has 4 leak sites and each episode's 3 spills come at 3 of them. `fresh`: demo 2c's own spills, anywhere. Means ± 95 % t intervals over series.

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
| fresh | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 |
| sites | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 |
| oracle | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 ± 0 |
| sites - fresh | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| oracle - fresh | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

### Task time (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 112.3 ± 11.9 | 104.6 ± 7.2 | 111.9 ± 11.7 | 120.4 ± 15.8 | 107.2 ± 10.6 |
| sites | 112.3 ± 11.9 | 107.0 ± 8.6 | 105.2 ± 7.9 | 101.2 ± 3.9 | 99.9 ± 6.4 |
| oracle | 98.4 ± 5.0 | 102.2 ± 5.2 | 101.7 ± 4.4 | 100.6 ± 4.1 | 99.8 ± 6.4 |
| sites - fresh | 0.0 ± 0.0 | 2.4 ± 7.5 | -6.7 ± 7.9 | -19.2 ± 15.0 | -7.3 ± 10.1 |
| oracle - fresh | -13.9 ± 9.6 | -2.4 ± 6.8 | -10.2 ± 8.9 | -19.7 ± 14.9 | -7.3 ± 10.1 |

### Spill wait, appeared to cleaned (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 34.7 ± 7.3 | 35.2 ± 6.4 | 38.2 ± 6.5 | 39.2 ± 7.5 | 33.8 ± 5.4 |
| sites | 34.7 ± 7.3 | 35.2 ± 6.1 | 35.2 ± 5.1 | 30.3 ± 4.9 | 31.2 ± 4.0 |
| oracle | 30.0 ± 5.1 | 33.4 ± 5.6 | 34.0 ± 4.8 | 30.2 ± 5.0 | 31.2 ± 4.1 |
| sites - fresh | 0.0 ± 0.0 | -0.1 ± 2.9 | -3.0 ± 2.5 | -8.9 ± 6.2 | -2.6 ± 3.4 |
| oracle - fresh | -4.7 ± 5.0 | -1.8 ± 2.6 | -4.2 ± 2.8 | -9.1 ± 6.1 | -2.6 ± 3.4 |

### Spill found after (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 31.7 ± 7.7 | 30.4 ± 6.3 | 33.6 ± 6.4 | 33.9 ± 7.7 | 29.0 ± 5.4 |
| sites | 31.7 ± 7.7 | 30.3 ± 6.0 | 30.6 ± 5.0 | 24.9 ± 5.0 | 26.4 ± 3.9 |
| oracle | 25.8 ± 5.7 | 28.4 ± 5.4 | 29.4 ± 4.7 | 24.8 ± 5.1 | 26.4 ± 3.9 |
| sites - fresh | 0.0 ± 0.0 | -0.2 ± 2.9 | -3.0 ± 2.5 | -9.0 ± 6.3 | -2.7 ± 3.3 |
| oracle - fresh | -5.9 ± 5.3 | -2.0 ± 2.5 | -4.3 ± 2.8 | -9.1 ± 6.2 | -2.7 ± 3.3 |

### Time to cover (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 96.7 ± 3.9 | 95.1 ± 5.0 | 96.5 ± 3.3 | 94.5 ± 4.6 | 94.1 ± 4.2 |
| sites | 96.7 ± 3.9 | 96.4 ± 5.3 | 96.0 ± 3.6 | 96.0 ± 4.4 | 94.1 ± 6.4 |
| oracle | 94.2 ± 4.1 | 96.3 ± 5.3 | 96.3 ± 3.6 | 96.0 ± 4.4 | 94.1 ± 6.4 |
| sites - fresh | 0.0 ± 0.0 | 1.3 ± 5.2 | -0.5 ± 3.0 | 1.6 ± 2.5 | -0.0 ± 6.5 |
| oracle - fresh | -2.5 ± 3.8 | 1.2 ± 5.2 | -0.3 ± 3.0 | 1.6 ± 2.5 | -0.0 ± 6.5 |

### Avoider on wet floor (s)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 0.3 ± 0.4 | 0.1 ± 0.2 | 0.3 ± 0.3 | 0.5 ± 0.4 | 0.2 ± 0.2 |
| sites | 0.3 ± 0.4 | 0.1 ± 0.2 | 0.4 ± 0.4 | 0.5 ± 0.4 | 0.2 ± 0.2 |
| oracle | 0.3 ± 0.3 | 0.1 ± 0.2 | 0.4 ± 0.4 | 0.5 ± 0.4 | 0.2 ± 0.2 |
| sites - fresh | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.2 | -0.0 ± 0.1 | 0.0 ± 0.0 |
| oracle - fresh | -0.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.2 | -0.0 ± 0.1 | 0.0 ± 0.0 |

### Cleaner's site looks

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| sites | 0.0 ± 0.0 | 0.3 ± 0.3 | 0.7 ± 0.5 | 0.8 ± 0.4 | 0.6 ± 0.4 |
| oracle | 0.5 ± 0.4 | 0.6 ± 0.4 | 0.6 ± 0.4 | 0.8 ± 0.4 | 0.5 ± 0.4 |
| sites - fresh | 0.0 ± 0.0 | 0.3 ± 0.3 | 0.7 ± 0.5 | 0.8 ± 0.4 | 0.6 ± 0.4 |
| oracle - fresh | 0.5 ± 0.4 | 0.6 ± 0.4 | 0.6 ± 0.4 | 0.8 ± 0.4 | 0.5 ± 0.4 |

### Distance driven, both (m)

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 64.6 ± 6.1 | 61.3 ± 4.3 | 65.2 ± 6.6 | 70.6 ± 8.9 | 63.1 ± 6.4 |
| sites | 64.6 ± 6.1 | 62.7 ± 4.9 | 61.4 ± 4.2 | 59.8 ± 2.3 | 58.2 ± 3.2 |
| oracle | 57.4 ± 2.4 | 59.9 ± 2.8 | 59.7 ± 2.6 | 59.4 ± 2.4 | 58.2 ± 3.2 |
| sites - fresh | 0.0 ± 0.0 | 1.4 ± 4.1 | -3.8 ± 4.3 | -10.8 ± 8.4 | -4.9 ± 5.2 |
| oracle - fresh | -7.2 ± 4.9 | -1.4 ± 3.7 | -5.5 ± 4.9 | -11.2 ± 8.3 | -4.9 ± 5.2 |

### Each arm against fresh, over episodes 2 on

Per series, the mean over its episodes 2 on of arm minus fresh, then the mean ± 95 % t interval over series (negative times are faster).

| arm | done | task time (s) | spill wait, appeared to cleaned (s) | spill found after (s) | time to cover (s) | avoider on wet floor (s) | cleaner's site looks | distance driven, both (m) |
|---|---|---|---|---|---|---|---|---|
| sites - fresh | 0 ± 0 | -7.7 ± 5.3 | -3.7 ± 1.9 | -3.7 ± 1.9 | 0.6 ± 1.9 | 0.0 ± 0.1 | 0.6 ± 0.3 | -4.5 ± 2.9 |
| oracle - fresh | 0 ± 0 | -9.9 ± 5.7 | -4.4 ± 2.0 | -4.5 ± 2.0 | 0.6 ± 1.9 | 0.0 ± 0.1 | 0.6 ± 0.2 | -5.7 ± 3.2 |

Task time counts finished episodes only. Of the 96 pairs, those with a timeout on either side are left out: sites 0, oracle 0.

### Outcomes and sites carried in

done / touched / wall / timeout per episode, and the sites the cleaner started from.

| arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| fresh | 24/0/0/0 | 24/0/0/0 | 24/0/0/0 | 24/0/0/0 | 24/0/0/0 |
| sites | 24/0/0/0 | 24/0/0/0, 2.8 ± 0.2 sites | 24/0/0/0, 3.8 ± 0.2 sites | 24/0/0/0, 3.9 ± 0.1 sites | 24/0/0/0, 4.0 ± 0.1 sites |
| oracle | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites | 24/0/0/0, 4.0 ± 0.0 sites |
