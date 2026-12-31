# Equal-time study: 8 datasets, 240 runs

Test accuracy, mean over seeds:

| data | random/full | tpe/full | random/hb | pbil/hb | qea/hb | gpbil/hb |
|---|---|---|---|---|---|---|
| airline_satisfaction | 0.9574 | 0.9581 | 0.9575 | 0.9575 | 0.9568 | 0.9583 |
| diabetes130 | 0.5955 | 0.596 | 0.5956 | 0.5954 | 0.5967 | 0.5968 |
| dota2 | 0.5948 | 0.5958 | 0.5933 | 0.5946 | 0.5951 | 0.5955 |
| fars | 0.8029 | 0.8029 | 0.8035 | 0.8024 | 0.803 | 0.8032 |
| hls4ml_jets | 0.7661 | 0.766 | 0.7657 | 0.7666 | 0.7664 | 0.7662 |
| klaverjas | 0.9234 | 0.9253 | 0.9231 | 0.9249 | 0.9239 | 0.9247 |
| poker_hand | 0.963 | 0.9687 | 0.9766 | 0.9863 | 0.9852 | 0.9813 |
| spoken_digit | 0.1506 | 0.1531 | 0.1527 | 0.155 | 0.1545 | 0.1531 |

Mean rank (1 = best): {'random/full': 5.0, 'tpe/full': 3.12, 'random/hb': 4.5, 'pbil/hb': 3.12, 'qea/hb': 3.0, 'gpbil/hb': 2.25}

Spread between seeds (std): {'gpbil/hb': 0.0038, 'pbil/hb': 0.0026, 'qea/hb': 0.0025, 'random/full': 0.0052, 'random/hb': 0.0041, 'tpe/full': 0.0043}

| comparison | mean gain (points) | win/tie/loss | p | p_holm |
|---|---|---|---|---|
| qea/hb vs random/hb | +0.17 | 6/0/2 | 0.039 | 0.12 |
| qea/hb vs pbil/hb | -0.01 | 3/0/5 | 0.64 | 1 |
| qea/hb vs tpe/full | +0.20 | 5/0/3 | 0.64 | 1 |
| gpbil/hb vs qea/hb | -0.03 | 5/0/3 | 0.84 | exploratory |
| gpbil/hb vs pbil/hb | -0.04 | 4/0/4 | 1 | exploratory |
| gpbil/hb vs random/hb | +0.14 | 7/0/1 | 0.016 | exploratory |
| gpbil/hb vs tpe/full | +0.17 | 6/0/2 | 0.35 | exploratory |
| qea/hb vs random/full | +0.35 | 7/0/1 | 0.078 | exploratory |
| random/hb vs random/full | +0.18 | 5/0/3 | 0.55 | exploratory |

