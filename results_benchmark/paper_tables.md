# Paper tables: 52 distinct unseen datasets

Mean normalised regret (lower is better):

| method | @5 | @10 | @20 | @35 | @50 |
|---|---|---|---|---|---|
| random/full | 0.518 | 0.401 | 0.316 | 0.261 | 0.226 |
| tpe/full | 0.528 | 0.414 | 0.262 | 0.196 | 0.163 |
| notebook QIEO | 0.442 | 0.323 | 0.261 | 0.214 | 0.19 |
| random/hb | 0.39 | 0.323 | 0.242 | 0.213 | 0.185 |
| random-grid/hb | 0.389 | 0.295 | 0.22 | 0.193 | 0.166 |
| pbil/hb | 0.385 | 0.298 | 0.205 | 0.17 | 0.137 |
| qea/hb | 0.385 | 0.3 | 0.211 | 0.177 | 0.144 |

Planned comparisons, Holm-corrected over this table:

| comparison | difference | 95% CI | win/tie/loss | p | budget | p_holm |
|---|---|---|---|---|---|---|
| qea/hb vs random/full | -0.105 | [-0.142, -0.074] | 46/0/6 | 1.3e-08 | 20 | 1.5e-07 |
| qea/hb vs random/hb | -0.031 | [-0.051, -0.012] | 37/1/14 | 0.00031 | 20 | 0.0015 |
| qea/hb vs tpe/full | -0.051 | [-0.082, -0.023] | 40/0/12 | 0.00015 | 20 | 0.0011 |
| qea/hb vs notebook QIEO | -0.050 | [-0.076, -0.024] | 35/1/16 | 0.0006 | 20 | 0.0024 |
| qea/hb vs pbil/hb | +0.006 | [-0.003, +0.017] | 25/2/25 | 0.84 | 20 | 0.84 |
| random/hb vs random/full | -0.074 | [-0.099, -0.052] | 47/0/5 | 2.2e-08 | 20 | 2.2e-07 |
| qea/hb vs random/full | -0.082 | [-0.107, -0.059] | 47/1/4 | 1.7e-08 | 50 | 1.8e-07 |
| qea/hb vs random/hb | -0.041 | [-0.058, -0.024] | 41/3/8 | 1.5e-05 | 50 | 0.00012 |
| qea/hb vs tpe/full | -0.020 | [-0.045, +0.004] | 35/1/16 | 0.02 | 50 | 0.059 |
| qea/hb vs notebook QIEO | -0.046 | [-0.068, -0.024] | 36/1/15 | 0.00021 | 50 | 0.0012 |
| qea/hb vs pbil/hb | +0.007 | [-0.001, +0.016] | 20/3/29 | 0.1 | 50 | 0.2 |
| random/hb vs random/full | -0.041 | [-0.059, -0.025] | 45/1/6 | 1.1e-07 | 50 | 1e-06 |


Post-hoc, uncorrected: the same search grid for random search

| comparison | difference | 95% CI | win/tie/loss | p | budget |
|---|---|---|---|---|---|
| qea/hb vs random-grid/hb | -0.009 | [-0.030, +0.010] | 32/1/19 | 0.12 | 20 |
| pbil/hb vs random-grid/hb | -0.015 | [-0.037, +0.004] | 32/1/19 | 0.08 | 20 |
| random-grid/hb vs random/hb | -0.022 | [-0.036, -0.008] | 32/1/19 | 0.014 | 20 |
| qea/hb vs random-grid/hb | -0.022 | [-0.042, -0.003] | 35/3/14 | 0.0033 | 50 |
| pbil/hb vs random-grid/hb | -0.030 | [-0.051, -0.008] | 37/4/11 | 0.00051 | 50 |
| random-grid/hb vs random/hb | -0.018 | [-0.029, -0.009] | 35/5/12 | 0.0012 | 50 |


Post-hoc, uncorrected: budget = 20 units of predicted training time


lcbench, 10 datasets. Regret: pbil/hb 0.306, random-grid/hb 0.310, qea/hb 0.310, random/hb 0.333, tpe/full 0.343, random/full 0.398, notebook QIEO 0.487

| comparison | difference | 95% CI | win/tie/loss | p |
|---|---|---|---|---|
| qea/hb vs random/full | -0.088 | [-0.141, -0.029] | 9/0/1 | 0.027 |
| qea/hb vs tpe/full | -0.033 | [-0.078, +0.011] | 6/0/4 | 0.38 |
| qea/hb vs random/hb | -0.023 | [-0.075, +0.027] | 5/0/5 | 0.56 |
| qea/hb vs pbil/hb | +0.004 | [-0.012, +0.019] | 3/0/7 | 0.43 |

rbv2_xgboost, 50 datasets. Regret: random/full 0.609, tpe/full 0.620, notebook QIEO 0.789, qea/hb 0.956, pbil/hb 0.956, random-grid/hb 0.959, random/hb 0.964

| comparison | difference | 95% CI | win/tie/loss | p |
|---|---|---|---|---|
| qea/hb vs random/full | +0.347 | [+0.276, +0.413] | 2/0/48 | 9.1e-11 |
| qea/hb vs tpe/full | +0.336 | [+0.265, +0.407] | 3/0/47 | 6.6e-12 |
| qea/hb vs random/hb | -0.008 | [-0.024, +0.008] | 15/26/9 | 0.33 |
| qea/hb vs pbil/hb | -0.000 | [-0.001, +0.000] | 1/49/0 | 0.32 |
