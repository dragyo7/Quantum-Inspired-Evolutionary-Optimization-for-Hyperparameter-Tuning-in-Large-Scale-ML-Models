# Overlap check

- Benchmark entries: 153; distinct datasets: 123
- Test entries: 77; distinct: 69; entries whose dataset is also in dev: 17


Budget 20, 52 distinct datasets never seen in dev. Regret: pbil/hb 0.205, qea/hb 0.211, random/hb 0.242, tpe/full 0.262, notebook QIEO 0.261, random/full 0.316

- qea/hb vs random/full: -0.1051, better on 46 of 52, uncorrected p = 1.3e-08
- qea/hb vs random/hb: -0.0307, better on 37 of 52, uncorrected p = 0.00031
- qea/hb vs tpe/full: -0.0514, better on 40 of 52, uncorrected p = 0.00015
- qea/hb vs notebook QIEO: -0.0499, better on 35 of 52, uncorrected p = 0.0006
- qea/hb vs pbil/hb: +0.0062, better on 25 of 52, uncorrected p = 0.84

Budget 50, 52 distinct datasets never seen in dev. Regret: pbil/hb 0.136, qea/hb 0.144, random/hb 0.184, tpe/full 0.163, notebook QIEO 0.190, random/full 0.226

- qea/hb vs random/full: -0.0819, better on 47 of 52, uncorrected p = 1.7e-08
- qea/hb vs random/hb: -0.0407, better on 41 of 52, uncorrected p = 1.5e-05
- qea/hb vs tpe/full: -0.0196, better on 35 of 52, uncorrected p = 0.02
- qea/hb vs notebook QIEO: -0.0460, better on 36 of 52, uncorrected p = 0.00021
- qea/hb vs pbil/hb: +0.0073, better on 20 of 52, uncorrected p = 0.1
