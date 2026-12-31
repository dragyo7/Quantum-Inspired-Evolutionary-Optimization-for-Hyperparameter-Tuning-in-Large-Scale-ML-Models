# Official DEHB: 8 datasets

| data | dehb/hb | gpbil/hb | pbil/hb | qea/hb | random/full | random/hb | tpe/full |
|---|---|---|---|---|---|---|---|
| airline_satisfaction | 0.9575 | 0.9583 | 0.9575 | 0.9568 | 0.9574 | 0.9575 | 0.9581 |
| diabetes130 | 0.5953 | 0.5968 | 0.5954 | 0.5967 | 0.5955 | 0.5956 | 0.596 |
| dota2 | 0.5938 | 0.5955 | 0.5946 | 0.5951 | 0.5948 | 0.5933 | 0.5958 |
| fars | 0.8036 | 0.8032 | 0.8024 | 0.803 | 0.8029 | 0.8035 | 0.8029 |
| hls4ml_jets | 0.7664 | 0.7662 | 0.7666 | 0.7664 | 0.7661 | 0.7657 | 0.766 |
| klaverjas | 0.9241 | 0.9247 | 0.9249 | 0.9239 | 0.9234 | 0.9231 | 0.9253 |
| poker_hand | 0.9716 | 0.9813 | 0.9863 | 0.9852 | 0.963 | 0.9766 | 0.9687 |
| spoken_digit | 0.1558 | 0.1531 | 0.155 | 0.1545 | 0.1506 | 0.1527 | 0.1531 |

- qea/hb vs DEHB: +0.17 points on average, better on 3 of 8, uncorrected p = 0.84
- gpbil/hb vs DEHB: +0.14 points on average, better on 5 of 8, uncorrected p = 0.31
- random/hb vs DEHB: -0.00 points on average, better on 3 of 8, uncorrected p = 0.46

## All methods, all seeds

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.015 | [-0.068, +0.044] | 3/5 | 0.64 |
| qea/hb vs random/hb | +0.171 | [+0.024, +0.386] | 6/2 | 0.039 |
| qea/hb vs tpe/full | +0.196 | [-0.061, +0.628] | 5/3 | 0.64 |
| qea/hb vs dehb/hb | +0.168 | [-0.050, +0.525] | 3/5 | 0.84 |
| pbil/hb vs random/hb | +0.186 | [+0.015, +0.434] | 6/2 | 0.11 |

Mean rank (1 = best): {'gpbil/hb': 2.62, 'pbil/hb': 3.38, 'qea/hb': 3.62, 'tpe/full': 3.62, 'dehb/hb': 3.88, 'random/hb': 5.12, 'random/full': 5.75}


## Without poker hand

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.001 | [-0.055, +0.059] | 3/4 | 0.94 |
| qea/hb vs random/hb | +0.073 | [+0.001, +0.138] | 5/2 | 0.078 |
| qea/hb vs tpe/full | -0.011 | [-0.083, +0.061] | 4/3 | 1 |
| qea/hb vs dehb/hb | -0.002 | [-0.068, +0.069] | 2/5 | 0.81 |
| pbil/hb vs random/hb | +0.074 | [-0.009, +0.154] | 5/2 | 0.22 |

Mean rank (1 = best): {'gpbil/hb': 2.57, 'tpe/full': 3.29, 'pbil/hb': 3.71, 'dehb/hb': 3.71, 'qea/hb': 3.86, 'random/hb': 5.29, 'random/full': 5.57}


All 21 pairs of methods: smallest uncorrected p = 0.008 (gpbil/hb vs random/full), Holm-corrected 0.16


Runs that finished no full training (their result is the best partly trained config): 0, by seed {}


Redone runs: 54. Runs that tried at most half the usual number of configs: 35 before, 1 after


## With the original, disturbed runs

| comparison | difference | 95% CI | win/loss | uncorrected p |
|---|---|---|---|---|
| qea/hb vs pbil/hb | -0.073 | [-0.160, +0.002] | 2/6 | 0.25 |
| qea/hb vs random/hb | +0.040 | [-0.031, +0.115] | 5/3 | 0.38 |
| qea/hb vs tpe/full | +0.392 | [-0.088, +1.288] | 4/4 | 0.74 |
| qea/hb vs dehb/hb | +0.024 | [-0.168, +0.252] | 3/5 | 0.95 |
| pbil/hb vs random/hb | +0.113 | [+0.023, +0.217] | 7/1 | 0.055 |

Mean rank (1 = best): {'pbil/hb': 3.0, 'gpbil/hb': 3.25, 'tpe/full': 3.38, 'dehb/hb': 3.5, 'qea/hb': 4.0, 'random/hb': 5.0, 'random/full': 5.88}

