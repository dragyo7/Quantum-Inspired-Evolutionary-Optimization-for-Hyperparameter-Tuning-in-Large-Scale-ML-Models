# Post-hoc: random search on the same 64-level grid as qea

| budget | random/hb | random-grid/hb | qea/hb | pbil/hb |
|---|---|---|---|---|
| 5 | 0.3959 | 0.3891 | 0.3848 | 0.3848 |
| 10 | 0.3295 | 0.2979 | 0.3013 | 0.3019 |
| 20 | 0.2456 | 0.2214 | 0.2125 | 0.2044 |
| 35 | 0.2148 | 0.1949 | 0.1761 | 0.1665 |
| 50 | 0.1856 | 0.1656 | 0.1433 | 0.1314 |

- @20: qea/hb vs random-grid/hb -0.0089, better on 45 of 77 datasets, uncorrected p = 0.091
- @50: qea/hb vs random-grid/hb -0.0223, better on 51 of 77 datasets, uncorrected p = 0.00081
