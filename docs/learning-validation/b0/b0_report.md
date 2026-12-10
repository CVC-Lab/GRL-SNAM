5 families x 32 validation worlds x 128 pairs, 100 constants; 2000 halvings by world, 2000 nested-bootstrap draws
best single constant on every pair: (1, 0.375, 0.0001) 68.5% clean reach

| family | blocked | best single | family's best | held out: single | held out: family's | headroom, points [95% CI] | per-world oracle | per-world, held out |
|---|---|---|---|---|---|---|---|---|
| open | 16.6% | (1, 0.375, 0.0001) 70.1% | (1, 0.375, 0.0001) 70.1% | 70.2% | 70.0% | **-0.2** [-3.7, +0.5] | +1.5 | -0.6 [-1.3, +0.2] |
| lakes | 40.0% | (1, 0.375, 0.0001) 32.0% | (1, 0.375, 0.0001) 32.0% | 32.1% | 31.9% | **-0.3** [-2.8, +0.7] | +1.1 | -0.4 [-0.9, +0.1] |
| town | 15.7% | (1, 0.375, 0.0001) 75.0% | (1, 0.375, 0.0001) 75.0% | 75.0% | 75.0% | **+0.0** [-2.3, +0.0] | +0.8 | -1.4 [-1.8, -1.0] |
| city | 6.3% | (1, 0.375, 0.0001) 89.5% | (1, 0.375, 0.0001) 89.5% | 89.5% | 89.5% | **-0.0** [-3.0, +0.0] | +1.3 | -1.4 [-2.2, -0.4] |
| shore | 34.6% | (1, 0.375, 0.0001) 76.1% | (1, 0.375, 0.0001) 76.1% | 75.9% | 75.9% | **-0.1** [-2.7, +0.1] | +1.3 | -1.1 [-1.8, -0.3] |
| all (mean of the families) | | | | | | -0.1 [-1.3, +0.2] | | |

pass bar (headroom > 1 point and its CI above 0): in a family: none; over the families' mean: no -> no headroom

each family's top constants:
  open: (1, 0.375, 0.0001) 70.1%; (2, 0.375, 0.0001) 69.6%; (4, 0.375, 0.0001) 69.4%; (8, 0.375, 0.0001) 68.0%; (0.5, 0.375, 0.0001) 67.3%; the bias (1, 3, 4) 48.0%
  lakes: (1, 0.375, 0.0001) 32.0%; (4, 0.375, 0.0001) 31.5%; (2, 0.375, 0.0001) 31.3%; (8, 0.375, 0.0001) 31.2%; (0.5, 0.375, 0.0001) 29.9%; the bias (1, 3, 4) 17.5%
  town: (1, 0.375, 0.0001) 75.0%; (2, 0.375, 0.0001) 73.2%; (4, 0.375, 0.0001) 70.6%; (1, 0.75, 0.0001) 70.5%; (2, 0.75, 0.0001) 70.0%; the bias (1, 3, 4) 45.9%
  city: (1, 0.375, 0.0001) 89.5%; (1, 0.75, 0.0001) 88.4%; (2, 0.75, 0.0001) 86.3%; (2, 0.375, 0.0001) 85.4%; (0.5, 0.75, 0.0001) 84.1%; the bias (1, 3, 4) 68.0%
  shore: (1, 0.375, 0.0001) 76.1%; (2, 0.375, 0.0001) 75.1%; (4, 0.375, 0.0001) 73.2%; (2, 0.75, 0.0001) 71.7%; (1, 0.75, 0.0001) 70.9%; the bias (1, 3, 4) 46.3%
the families' rankings of the constants agree: Spearman 0.76 to 1.00

chaos: top constants (1, 0.375, 0.0001) 68.5%; (2, 0.375, 0.0001) 66.9%; (4, 0.375, 0.0001) 65.5%; (1, 0.75, 0.0001) 64.6%; (2, 0.75, 0.0001) 64.3%
best and second differ on 9.7% of pairs (+1.6 points apart; either of them 72.6%); any of the top: 75.7%; any constant: 77.4%
probe (2, 0.375, 0.0001): alpha +/-0.1% flips 5.5% of pairs (up vs down), 5.2% vs the constant itself; any of the three copies 70.6% against 66.9%
probe (1, 3, 4): alpha +/-0.1% flips 0.1% of pairs (up vs down), 0.0% vs the constant itself; any of the three copies 45.2% against 45.1%
