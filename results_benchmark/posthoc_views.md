# Post-hoc views (exploratory)

## Budget in predicted training time

| method | regret @5 | regret @10 | regret @20 | lcbench @20 | rbv2_xgboost @20 |
|---|---|---|---|---|---|
| tpe/full | 0.8001 | 0.6581 | 0.5462 | 0.3101 | 0.613 |
| random/full | 0.828 | 0.6744 | 0.5629 | 0.3669 | 0.6184 |
| notebook QIEO | 0.9359 | 0.8454 | 0.711 | 0.4509 | 0.7846 |
| random-grid/hb | 0.9501 | 0.8718 | 0.8059 | 0.2701 | 0.9578 |
| pbil/hb | 0.951 | 0.8762 | 0.8064 | 0.2743 | 0.9572 |
| qea/hb | 0.951 | 0.8762 | 0.8068 | 0.2767 | 0.9569 |
| random/hb | 0.9502 | 0.8762 | 0.8144 | 0.3019 | 0.9596 |


After 5 time units:

- qea/hb vs random/full: advantage -0.1230 on average, negative = worse (median -0.1309), better on 15 of 77 datasets, uncorrected p = 6.2e-07
- qea/hb vs tpe/full: advantage -0.1509 on average, negative = worse (median -0.1266), better on 15 of 77 datasets, uncorrected p = 5.2e-07
- qea/hb vs random/hb: advantage -0.0008 on average, negative = worse (median +0.0000), better on 6 of 77 datasets, uncorrected p = 0.86
- qea/hb vs random-grid/hb: advantage -0.0009 on average, negative = worse (median +0.0000), better on 3 of 77 datasets, uncorrected p = 0.78
- qea/hb vs pbil/hb: advantage +0.0000 on average, negative = worse (median +0.0000), better on 1 of 77 datasets, uncorrected p = 0.32
- qea/hb vs notebook QIEO: advantage -0.0151 on average, negative = worse (median -0.0500), better on 29 of 77 datasets, uncorrected p = 0.079
- random/hb vs random/full: advantage -0.1222 on average, negative = worse (median -0.1297), better on 15 of 77 datasets, uncorrected p = 5.1e-07

After 10 time units:

- qea/hb vs random/full: advantage -0.2018 on average, negative = worse (median -0.1940), better on 16 of 77 datasets, uncorrected p = 6.5e-08
- qea/hb vs tpe/full: advantage -0.2181 on average, negative = worse (median -0.1766), better on 19 of 77 datasets, uncorrected p = 1.1e-07
- qea/hb vs random/hb: advantage -0.0000 on average, negative = worse (median +0.0000), better on 12 of 77 datasets, uncorrected p = 0.59
- qea/hb vs random-grid/hb: advantage -0.0043 on average, negative = worse (median +0.0000), better on 11 of 77 datasets, uncorrected p = 0.74
- qea/hb vs pbil/hb: advantage +0.0000 on average, negative = worse (median +0.0000), better on 3 of 77 datasets, uncorrected p = 0.87
- qea/hb vs notebook QIEO: advantage -0.0308 on average, negative = worse (median -0.0575), better on 34 of 77 datasets, uncorrected p = 0.26
- random/hb vs random/full: advantage -0.2018 on average, negative = worse (median -0.1701), better on 16 of 77 datasets, uncorrected p = 4.5e-08

After 20 time units:

- qea/hb vs random/full: advantage -0.2439 on average, negative = worse (median -0.2971), better on 17 of 77 datasets, uncorrected p = 5.5e-09
- qea/hb vs tpe/full: advantage -0.2606 on average, negative = worse (median -0.1912), better on 14 of 77 datasets, uncorrected p = 2.7e-10
- qea/hb vs random/hb: advantage +0.0076 on average, negative = worse (median +0.0000), better on 29 of 77 datasets, uncorrected p = 0.15
- qea/hb vs random-grid/hb: advantage -0.0008 on average, negative = worse (median +0.0000), better on 27 of 77 datasets, uncorrected p = 0.83
- qea/hb vs pbil/hb: advantage -0.0004 on average, negative = worse (median +0.0000), better on 9 of 77 datasets, uncorrected p = 0.65
- qea/hb vs notebook QIEO: advantage -0.0958 on average, negative = worse (median -0.0723), better on 27 of 77 datasets, uncorrected p = 0.0019
- random/hb vs random/full: advantage -0.2515 on average, negative = worse (median -0.3116), better on 17 of 77 datasets, uncorrected p = 1.1e-09

## LCBench: held-out balanced accuracy (0-1) after 20 full trainings

| method | test balanced accuracy |
|---|---|
| qea/hb | 0.795 |
| pbil/hb | 0.792 |
| random-grid/hb | 0.788 |
| tpe/full | 0.787 |
| random/hb | 0.781 |
| random/full | 0.777 |

- qea/hb vs random/full: advantage +0.0183 on average, negative = worse (median +0.0114), better on 12 of 17 datasets, uncorrected p = 0.017
- qea/hb vs tpe/full: advantage +0.0082 on average, negative = worse (median +0.0013), better on 9 of 17 datasets, uncorrected p = 0.31
- qea/hb vs random/hb: advantage +0.0145 on average, negative = worse (median +0.0094), better on 12 of 17 datasets, uncorrected p = 0.02
- qea/hb vs random-grid/hb: advantage +0.0072 on average, negative = worse (median +0.0026), better on 10 of 17 datasets, uncorrected p = 0.33
- qea/hb vs pbil/hb: advantage +0.0031 on average, negative = worse (median +0.0006), better on 10 of 17 datasets, uncorrected p = 0.35
