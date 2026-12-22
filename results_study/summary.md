# Equal-time study: 8 datasets, 240 runs

Test accuracy, mean over seeds:

| data | random/full | tpe/full | random/hb | pbil/hb | qea/hb | gpbil/hb |
|---|---|---|---|---|---|---|
| airline_satisfaction | 0.9574 | 0.9581 | 0.9571 | 0.9574 | 0.9569 | 0.9583 |
| diabetes130 | 0.5951 | 0.5962 | 0.5956 | 0.5957 | 0.5962 | 0.597 |
| dota2 | 0.5948 | 0.5958 | 0.5933 | 0.5952 | 0.5952 | 0.5955 |
| fars | 0.8021 | 0.8029 | 0.8022 | 0.8013 | 0.8018 | 0.8018 |
| hls4ml_jets | 0.7659 | 0.7662 | 0.7659 | 0.7666 | 0.7663 | 0.7662 |
| klaverjas | 0.923 | 0.925 | 0.9235 | 0.9246 | 0.9236 | 0.9244 |
| poker_hand | 0.963 | 0.9439 | 0.9766 | 0.9806 | 0.9786 | 0.9736 |
| spoken_digit | 0.1498 | 0.1507 | 0.1528 | 0.1546 | 0.1515 | 0.1514 |

Mean rank (1 = best): {'random/full': 5.0, 'tpe/full': 2.88, 'random/hb': 4.25, 'pbil/hb': 2.62, 'qea/hb': 3.38, 'gpbil/hb': 2.88}

Spread between seeds (std): {'gpbil/hb': 0.0051, 'pbil/hb': 0.0039, 'qea/hb': 0.0045, 'random/full': 0.0051, 'random/hb': 0.0039, 'tpe/full': 0.0077}

| comparison | mean gain (points) | win/tie/loss | p | p_holm |
|---|---|---|---|---|
| qea/hb vs random/hb | +0.04 | 5/0/3 | 0.38 | 0.77 |
| qea/hb vs pbil/hb | -0.07 | 2/0/6 | 0.25 | 0.75 |
| qea/hb vs tpe/full | +0.39 | 4/0/4 | 0.74 | 0.77 |
| gpbil/hb vs qea/hb | -0.02 | 4/0/4 | 0.64 | exploratory |
| gpbil/hb vs pbil/hb | -0.10 | 4/0/4 | 0.95 | exploratory |
| gpbil/hb vs random/hb | +0.02 | 5/0/3 | 0.74 | exploratory |
| gpbil/hb vs tpe/full | +0.37 | 5/0/3 | 0.64 | exploratory |
| qea/hb vs random/full | +0.24 | 6/0/2 | 0.11 | exploratory |
| random/hb vs random/full | +0.19 | 5/0/3 | 0.38 | exploratory |

