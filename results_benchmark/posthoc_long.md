# Post-hoc: gate against linear rule in long runs, 52 unseen datasets, 10 seeds

Mean regret:

| budget | gate | linear |
|---|---|---|
| 20 | 0.2371 | 0.2313 |
| 50 | 0.1744 | 0.1675 |
| 100 | 0.1386 | 0.1278 |
| 200 | 0.1134 | 0.1013 |


Difference (positive = the gate is worse), uncorrected p:

| comparison | difference | 95% CI | win/tie/loss | p | budget |
|---|---|---|---|---|---|
| gate vs linear | +0.006 | [-0.003, +0.016] | 25/2/25 | 0.85 | 20 |
| gate vs linear | +0.007 | [-0.001, +0.015] | 19/3/30 | 0.094 | 50 |
| gate vs linear | +0.011 | [+0.002, +0.020] | 17/4/31 | 0.0056 | 100 |
| gate vs linear | +0.012 | [+0.002, +0.022] | 16/4/32 | 0.0048 | 200 |


Per individual: times measured, and share of its bits with a probability within 0.05 of 0 or 1 (3 seeds):

| budget | measured | committed, gate | committed, linear |
|---|---|---|---|
| 20 | 8.8 | 0.61 | 0.17 |
| 50 | 17.6 | 0.89 | 0.44 |
| 100 | 38.2 | 0.96 | 0.73 |
| 200 | 88.1 | 0.98 | 0.92 |
