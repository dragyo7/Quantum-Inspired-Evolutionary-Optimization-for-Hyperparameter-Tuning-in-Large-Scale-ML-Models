# Official DEHB: 8 datasets

| data | dehb/hb | gpbil/hb | pbil/hb | qea/hb | random/full | random/hb | tpe/full |
|---|---|---|---|---|---|---|---|
| airline_satisfaction | 0.9575 | 0.9583 | 0.9574 | 0.9569 | 0.9574 | 0.9571 | 0.9581 |
| diabetes130 | 0.5953 | 0.597 | 0.5957 | 0.5962 | 0.5951 | 0.5956 | 0.5962 |
| dota2 | 0.5938 | 0.5955 | 0.5952 | 0.5952 | 0.5948 | 0.5933 | 0.5958 |
| fars | 0.8036 | 0.8018 | 0.8013 | 0.8018 | 0.8021 | 0.8022 | 0.8029 |
| hls4ml_jets | 0.7664 | 0.7662 | 0.7666 | 0.7663 | 0.7659 | 0.7659 | 0.7662 |
| klaverjas | 0.9241 | 0.9244 | 0.9246 | 0.9236 | 0.923 | 0.9235 | 0.925 |
| poker_hand | 0.9716 | 0.9736 | 0.9806 | 0.9786 | 0.963 | 0.9766 | 0.9439 |
| spoken_digit | 0.1558 | 0.1514 | 0.1546 | 0.1515 | 0.1498 | 0.1528 | 0.1507 |

- qea/hb vs DEHB: +0.02 points on average, better on 3 of 8, uncorrected p = 0.95
- gpbil/hb vs DEHB: +0.00 points on average, better on 5 of 8, uncorrected p = 0.74
- random/hb vs DEHB: -0.02 points on average, better on 2 of 8, uncorrected p = 0.25

## All methods, all seeds

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.073 | [-0.160, +0.002] | 2/6 | 0.25 |
| qea/hb vs random/hb | +0.040 | [-0.031, +0.115] | 5/3 | 0.38 |
| qea/hb vs tpe/full | +0.392 | [-0.088, +1.288] | 4/4 | 0.74 |
| qea/hb vs dehb/hb | +0.024 | [-0.168, +0.252] | 3/5 | 0.95 |
| pbil/hb vs random/hb | +0.113 | [+0.023, +0.217] | 7/1 | 0.055 |

Mean rank (1 = best): {'pbil/hb': 3.0, 'gpbil/hb': 3.25, 'tpe/full': 3.38, 'dehb/hb': 3.5, 'qea/hb': 4.0, 'random/hb': 5.0, 'random/full': 5.88}


## Without poker hand

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.055 | [-0.149, +0.017] | 2/5 | 0.47 |
| qea/hb vs random/hb | +0.017 | [-0.047, +0.087] | 4/3 | 0.69 |
| qea/hb vs tpe/full | -0.048 | [-0.103, +0.010] | 3/4 | 0.3 |
| qea/hb vs dehb/hb | -0.072 | [-0.212, +0.043] | 2/5 | 0.47 |
| pbil/hb vs random/hb | +0.072 | [+0.003, +0.138] | 6/1 | 0.11 |

Mean rank (1 = best): {'tpe/full': 2.86, 'gpbil/hb': 3.14, 'pbil/hb': 3.29, 'dehb/hb': 3.29, 'qea/hb': 4.29, 'random/hb': 5.29, 'random/full': 5.86}


All 21 pairs of methods: smallest uncorrected p = 0.023 (gpbil/hb vs random/full), Holm-corrected 0.49


Runs that finished no full training (their result is the best partly trained config): 8, by seed {1: 8}


Runs that tried at most half the usual number of configs: 35 of 52 in the slow period, 0 of 188 outside it


## Without the disturbed block (seed 1, and seed 2 of hls4ml_jets)

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.057 | [-0.131, +0.012] | 3/5 | 0.2 |
| qea/hb vs random/hb | +0.210 | [+0.014, +0.520] | 6/2 | 0.11 |
| qea/hb vs tpe/full | +0.297 | [-0.064, +0.909] | 5/3 | 0.74 |
| qea/hb vs dehb/hb | +0.056 | [-0.088, +0.257] | 3/5 | 1 |
| pbil/hb vs random/hb | +0.267 | [+0.029, +0.638] | 6/2 | 0.055 |

Mean rank (1 = best): {'gpbil/hb': 2.75, 'dehb/hb': 3.38, 'pbil/hb': 3.38, 'qea/hb': 3.5, 'tpe/full': 3.88, 'random/hb': 5.25, 'random/full': 5.88}

