# Post-hoc: each update rule at its own best step size

Mean regret, dev half (used to choose):

| method | 20 | 50 |
|---|---|---|
| linear 0.025 | 0.255 | 0.186 |
| linear 0.05 | 0.252 | 0.173 |
| linear 0.1 | 0.251 | 0.17 |
| linear 0.2 | 0.274 | 0.206 |
| rotation 0.025 | 0.259 | 0.181 |
| rotation 0.05 | 0.253 | 0.176 |
| rotation 0.1 | 0.251 | 0.175 |
| rotation 0.2 | 0.262 | 0.196 |


Mean regret, 52 unseen test datasets:

| method | 20 | 50 |
|---|---|---|
| linear 0.025 | 0.213 | 0.15 |
| linear 0.05 | 0.21 | 0.136 |
| linear 0.1 | 0.211 | 0.144 |
| linear 0.2 | 0.232 | 0.177 |
| rotation 0.025 | 0.216 | 0.148 |
| rotation 0.05 | 0.213 | 0.143 |
| rotation 0.1 | 0.217 | 0.151 |
| rotation 0.2 | 0.225 | 0.167 |


Chosen on dev: rotation 0.1 and linear 0.1.

- @20: rotation 0.1 vs linear 0.1 +0.006, 95% CI [-0.003, +0.018], win/tie/loss 25/2/25, uncorrected p = 0.84. Gain of 0.02 or more ruled out: yes
- @50: rotation 0.1 vs linear 0.1 +0.007, 95% CI [-0.001, +0.016], win/tie/loss 19/3/30, uncorrected p = 0.1. Gain of 0.02 or more ruled out: yes
