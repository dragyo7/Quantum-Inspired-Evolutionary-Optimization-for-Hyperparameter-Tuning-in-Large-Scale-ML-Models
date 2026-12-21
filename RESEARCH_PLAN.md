# Research plan and status

**Title:** Quantum-Inspired Evolutionary Optimization for Hyperparameter Tuning in Large-Scale ML Models

Updated 2026-12-16. Full tables: `results_benchmark/test.md` and `results_benchmark/posthoc_grid.md`.

## Scope lock (2026-12-16)

**The paper draft is [PAPER.md](PAPER.md).** It holds the claims, the final benchmark numbers and what each study outcome will mean.
Where an older number below differs, PAPER.md is right.

**Goal:** show, at equal time on large data, which parts of quantum-inspired hyperparameter tuning actually help.

| Left to do | Done when |
|---|---|
| 1. Equal-time study (`run_study.py`; all remaining steps run from `run_all.bat`) | 240 runs finished and `results_study/summary.md` written |
| 2. Official DEHB on the same 8 datasets, time limits and seeds | 40 more runs (`run_dehb.py`, starts by itself after the study), `results_study/dehb.md` written |
| 2b. Step-size test of the gate (`posthoc_step.py`, done 2026-12-22: the gate does not help at any step). Added after the literature survey because it tests the main claim | `results_benchmark/posthoc_step.md` written |
| 3. Read the 6 closest papers in full: Han & Kim, Platel et al., Wang et al., DEHB, PF-DFS, plus the 2026 critical analysis (10.3390/pr14233860) | Related-work section written |
| 4. Write the paper | Draft complete |

**Closed:** no new samplers, no re-tuning, no new benchmarks, no more seeds, no user interface. Regression, images, text, parallel
tuning and energy use go in "future work". The results are reported whichever way they fall. Reopen only if a bug is found.

## Foundation: why the rotation gate adds nothing here

1. **A Q-bit string is a vector of probabilities.** Each Q-bit is only ever measured and rotated on its own. There is no
   entanglement or interference between Q-bits, so p = (amplitude of 1) squared describes the state completely. The algorithm
   is a classical one that samples independent bits, as PBIL does. (Platel et al. and Wang et al. argue this in general.)
2. **So the gate is just a step-size rule.** For a target bit of 1 and angle d, while the angle stays below 90 degrees:

   - rotation: p' = p cos(2d) + sin^2(d) + sqrt(p(1-p)) sin(2d)
   - linear:   p' = p + sin(2d) (1 - p)

   They are equal at p = 0.5, which is how our control is matched.
3. **They differ at the ends, in the wrong direction for a small budget** (our d = 0.1 pi, limits 0.02 and 0.98):

   | Start | Update | Step 1 | Step 2 | Step 3 | Step 4 |
   |---|---|---|---|---|---|
   | 0.50, undecided | rotation | 0.794 | 0.976 | 0.980 | 0.980 |
   | | linear | 0.794 | 0.915 | 0.965 | 0.980 |
   | 0.02, settled on the wrong value | rotation | 0.194 | 0.485 | 0.781 | 0.971 |
   | | linear | 0.596 | 0.833 | 0.931 | 0.972 |

   The gate commits sooner and is slower to correct a wrong commitment.
4. **This fits the data but does not prove the cause.** On the 52 unseen datasets the gate gives no gain: regret 0.211 against 0.205
   at 20 trainings and 0.144 against 0.137 at 50 (neither difference is significant).

## 0. Decisions (2026-12-16)

| # | Decision | Why |
|---|---|---|
| D1 | The contribution is an **ablation study**, not a new method | PF-DFS (2025) has public code combining PBIL with partial training, for architecture search; its benchmarks include LCBench |
| D2 | Headline question: which part gives the gain (budget schedule, search grid, population learning, rotation gate)? | Our data already answers much of it, including where it fails |
| D3 | The main budget is **real time** | Counting share of training flattered Hyperband (section 4) |
| D4 | For XGBoost, cheap trials use **fewer trees and continue training when promoted** | Pilot below |
| D5 | Every method searches the **same 64-level grid** | The grid explained most of the lead at 20 trainings |
| D6 | Keep `qea/hb` as the studied method and `pbil/hb` as its control; drop `qieo2` from new runs | The gate is what the title claims, so it must be tested, not removed |
| D7 | The surrogate study is frozen. New claims need new datasets | The 77 test datasets have been used |
| D8 | Add `gpbil/hb` (a model picks among Q-bit samples) as a challenger, not as the main method | It missed the adoption rule on dev; see below |

**Trying to fix the weak part: a model on top of the Q-bits** (dev half only, 5 seeds, every method on the 64-level grid,
`results_benchmark/dev_guided_final.log`). Extra trees learn from every trial, partial ones included, and choose among 64
Q-bit samples. Mean regret:

| Method (all with Hyperband) | @20 | @50 |
|---|---|---|
| Model + linear update (`gpbil`) | 0.252 | 0.168 |
| Model + rotation gate (`gqea`) | 0.250 | 0.185 |
| Model only, no Q-bit learning | 0.255 | 0.194 |
| PBIL | 0.261 | 0.178 |
| QEA | 0.264 | 0.188 |

- Rule set before the second round: adopt only if better than both QEA and PBIL at 20 and not worse at 50. `gqea` beat QEA
  (p = 0.004) but not PBIL (p = 0.14), so it was **not adopted**. `gpbil` was the best overall, chosen after seeing this table.
- At 50 trainings the linear update beats both the rotation gate (p = 0.0006) and the model alone (p = 0.0001). So learning a
  probability vector helps, and the rotation gate is the worse way to do it. All p-values here are uncorrected.
- Tried and dropped: learning raw scores instead of ranks (no gain), searching next to the best configurations (worse).

**Pilot for D4** (Covertype, 348,607 training rows, 16 random configurations, `results_time/fidelity_pilot.csv`):

| Cheap trial at 1/27 | Time, share of a full training | Rank correlation with full training |
|---|---|---|
| Less data | 30% | 0.90 |
| Fewer trees, continued | 6% | 0.81 |

Both picked the best of the 16. Covertype shaped this choice, so it counts as a development dataset from now on.

**Architecture**

```
data (CSV / Parquet) -> tune.py: split 60/20/20, preprocess
                          |
                          v
   mfhpo.optimize = sampler (what to try)  x  schedule (how much to train)  x  budget (time or share)
                    random tpe de pbil qea      full | hb
                          |
                          v
   evaluate: xgboost = fewer trees, continued | other models = fewer rows
                          |
                          v
   results CSV -> one value per dataset -> Wilcoxon + Holm
```

**Decision gates**

| Gate | Test | If yes | If no |
|---|---|---|---|
| G1 (pilot done, see below) | Equal time on Covertype: does Hyperband beat full training? | Go to G2 | Report that partial training does not pay for XGBoost; keep neural networks as the positive case |
| G2 | 8 new large datasets, 5 seeds, equal time: does `qea/hb` beat `random/hb`? | Claim: population learning helps | Claim: the schedule does the work |
| G3 | Same runs: does `qea/hb` beat `pbil/hb`? (Exploratory: does `gpbil/hb` beat both?) | The rotation gate matters after all | Confirmed: the quantum-inspired part adds nothing |
| G4 | Official DEHB on the same runs | Place our result against it | Do not submit without it |

G2 needs 8 datasets because a Wilcoxon test across only 5 cannot go below p = 0.0625. Every outcome of G1-G3 can be published. The comparisons must be fixed before G2 starts.

**G1 pilot: Covertype, 5 minutes of search per run, 3 seeds** (`results_time/covertype_5min.csv`), test accuracy:

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| QEA + Hyperband | 0.9694 | 0.9589 | 0.9706 | **0.9663 ± 0.0064** |
| TPE | 0.9651 | 0.9624 | 0.9360 | 0.9545 ± 0.0161 |
| PBIL + Hyperband | 0.9597 | 0.9346 | 0.9664 | 0.9536 ± 0.0168 |
| Random + Hyperband | 0.9498 | 0.9598 | 0.9388 | 0.9495 ± 0.0105 |
| Random search | 0.9325 | 0.9598 | 0.9388 | 0.9437 ± 0.0143 |

Encouraging, not proof: one dataset that also shaped the design, 3 seeds, and other jobs shared the CPU during seeds 1 and 2.
G1 is treated as passed, so G2 goes ahead.

**Datasets for G2-G4** (OpenML; none is in the surrogate benchmarks). Run: `python run_study.py`, started 2026-12-16.

| Dataset (OpenML id) | Rows | Features | Classes | File | Minutes per run |
|---|---|---|---|---|---|
| hls4ml_lhc_jets_hlf (42468) | 830,000 | 16 | 5 | 79.6 MB | 5 |
| Klaverjas2018 (41228) | 981,541 | 32 | 2 | 164 MB (ARFF) | 5 |
| poker-hand (1567) | 1,025,009 | 10 | 10 | 4.2 MB | 5 |
| spoken-arabic-digit (1503) | 263,256 | 14 | 10 | 22.1 MB | 5 |
| customer_satisfaction_in_airline (46920) | 129,880 | 21 | 2 | 1.4 MB | 2 |
| Dota2-Games-Results (45563) | 102,944 | 116 | 2 | 1.9 MB | 2 |
| Diabetes130US (45069) | 101,766 | 47 | 3 | 1.4 MB | 2 |
| fars (40672) | 100,968 | 29 | 8 | 0.8 MB | 2 |

Klaverjas comes from the 164 MB ARFF copy (checksum verified), because OpenML's Parquet file is damaged. `leaf_count` and
`time_real` are dropped as well as `index`: they record how hard the hand was to solve, which is not known beforehand.

Plan: 6 methods (random/full, tpe/full, random/hb, pbil/hb, qea/hb, gpbil/hb), 5 seeds, test accuracy averaged per dataset, Wilcoxon
across the 8 datasets. Main comparisons, Holm-corrected: qea/hb vs random/hb, vs pbil/hb, vs tpe/full. With 8 datasets only a
near-clean sweep can be significant. Rejected: Higgs (an earlier version is in the benchmarks), credit-card fraud and
porto-seguro (over 96% one class, so accuracy says little), Microsoft ranking (280 MB, too heavy for 16 GB of RAM).

## 1. Question and method

At large scale every full training is expensive. Can quantum-inspired search find good hyperparameters
with few full trainings, and which part of it is responsible?

**Proposed method, `qea/hb`:** Q-bit individuals with a rotation gate (after Han & Kim 2002) propose the
configurations, and Hyperband spends the budget: many configurations get a small share of the training and the
best third moves up each time. The code is `mfhpo.py`.

**Design:** 6 ways to propose x 2 ways to spend the budget, plus the notebook's original QIEO.

## 2. Protocol

- 153 entries (123 distinct datasets) from two YAHPO Gym surrogate benchmarks: `lcbench` (neural networks, 34) and `rbv2_xgboost` (119).
- Random split: 76 dev datasets for design choices, 77 test datasets run once with the method, settings, main budget
  (20 full trainings) and comparisons already fixed. 10 seeds. One value per dataset in every test; Wilcoxon + Holm.
- Score: normalised regret. 0 = best known result on that dataset, 1 = median random configuration.
- Disclosed: on dev, the first tuning round shared seeds between datasets. That was fixed and tuning was repeated.
  The first test launch crashed on start-up before producing any result.

## 3. Results on the 77 test datasets

| Method | Regret @20 | Regret @50 |
|---|---|---|
| PBIL + Hyperband (no rotation gate) | 0.204 | 0.131 |
| **QEA + Hyperband (proposed)** | **0.212** | **0.143** |
| Random + Hyperband | 0.245 | 0.185 |
| TPE (Optuna) | 0.263 | 0.165 |
| Notebook QIEO | 0.268 | 0.198 |
| Random search | 0.323 | 0.232 |

**Overlap found afterwards** (`python check_overlap.py`, `results_benchmark/overlap.md`): the 153 entries are 123 distinct
datasets, and 17 of the 77 test entries use a dataset that is also in dev. On the 52 distinct datasets never seen in dev,
the conclusions hold: at 20 trainings `qea/hb` 0.211, random + Hyperband 0.242, TPE 0.262, random search 0.316 (each
uncorrected p < 0.001), and no difference from `pbil/hb` (p = 0.84). At 50 trainings the lead over TPE is weaker (p = 0.02).
Covertype is also one of the LCBench datasets, so it was never fully new. Use the 52-dataset numbers in the paper.

1. **The proposed method beats every standard baseline tested at 20 trainings.** On the 52 unseen datasets the lead over TPE at 50 is
   not significant after correction (Holm p = 0.059).
2. **Hyperband is the largest single factor, when cost is counted as share of training** (see section 4 for time). It cuts random search from 0.323 to 0.245 at 20 trainings.
3. **The rotation gate does not help.** The linear update is as good at both budgets. Its small lead at 50 on the 77 entries
   (Holm p = 0.014) is not significant on the 52 unseen datasets (Holm p = 0.20).
4. **Part of the win is a grid effect (post-hoc check).** QEA searches a 64-level grid that includes the exact edge
   of every range. Random search on that same grid, with Hyperband, scores 0.221 at 20 trainings: most of QEA's lead
   over random + Hyperband disappears and the rest is not significant (p = 0.09). At 50 trainings QEA is still
   better (p = 0.0008, uncorrected). TPE and DE did not have this grid, so QEA's lead over them may be inflated too.

## 4. Real training check: Covertype (581,012 rows, XGBoost, budget 10)

Budget = 10 full trainings, counted as share of training data. 3 seeds, test accuracy.

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± std | Mean seconds |
|---|---|---|---|---|---|
| **QEA + Hyperband (proposed)** | 0.9225 | 0.9627 | 0.9633 | **0.9495 ± 0.0234** | 596 |
| Random + Hyperband | 0.9500 | 0.9533 | 0.9393 | 0.9475 ± 0.0073 | 583 |
| Random search | 0.9303 | 0.9419 | 0.9393 | 0.9372 ± 0.0061 | 254 |
| QEA, no Hyperband | 0.9173 | 0.9046 | 0.9374 | 0.9198 ± 0.0165 | 216 |

- **Inconclusive.** The proposed method won on 2 of 3 seeds and lost clearly on the other. Its mean lead over random +
  Hyperband (0.002) is far smaller than its spread, and 3 seeds cannot reach significance.
- It is the least consistent method here. QEA without Hyperband was the worst on every seed.
- The Hyperband runs took about 2.3x as long as plain random search, so the gain over it is not at equal time. Timings are
  rough: other programs were using the machine.
- Raw rows: `results_benchmark/covertype_real.csv`.

### Post-hoc: budget in predicted training time

Exploratory, on the same 77 datasets (`results_benchmark/posthoc_views.md`). Regret after 20 time units:

| Method | Neural networks (17) | XGBoost (60) |
|---|---|---|
| QEA + Hyperband | 0.277 | 0.957 |
| Random + Hyperband | 0.302 | 0.960 |
| TPE | 0.310 | 0.613 |
| Random search | 0.367 | 0.618 |

- **Neural networks (fewer epochs): the gain holds** against random search (15 of 17 datasets, p = 0.003). The leads over
  TPE and random + Hyperband are not significant.
- **XGBoost (less data): the result reverses.** The proposed method beats random search on 2 of 60 datasets. Training on
  1/27 of the data still costs about 1/3 of the time, and 93% of its runs had not fully trained any model by then.
- On neural networks, held-out balanced accuracy after 20 full trainings is 0.795 for QEA + Hyperband, 0.787 for TPE and
  0.777 for random search.

## 5. What can be claimed

| Claim | Status |
|---|---|
| Quantum-inspired search + Hyperband beats random search and TPE per unit of training share | Supported on surrogates; see finding 4 |
| It also beats random search per unit of training time | Neural networks: supported (exploratory). XGBoost: **contradicted** |
| It learns something beyond its grid | Supported at 50 trainings, not at 20 |
| The quantum-inspired rotation gate is what helps | **Contradicted** |
| It works in real large-scale training | **Not shown**: one dataset, 3 seeds, inconclusive |
| A new method | **No**: PBIL with partial training already exists (PF-DFS) |
| First to test what the rotation gate adds under Hyperband | Unconfirmed; only a short search was done |

**Closest work found:** Takenaga et al. 2025 (PF-DFS) add fidelity selection to ranking-based evolutionary algorithms and
report CMA-ES with it beating Hyperband and DEHB. Their public code includes a PBIL sampler with that fidelity selection, for
architecture search (NAS-Bench-201/301). So PBIL with partial training is not new. Differences we can see: their PBIL code is
not used for hyperparameters, and it has no rotation gate. Read: the abstract and parts of the code, not the full paper.

**Suggested paper angle:** an ablation of quantum-inspired HPO that shows where its gains really come from
(budget schedule, encoding grid, population learning) and that the rotation gate is not one of them.

## 6. Related work

DOIs were checked for existence on Crossref or ADS. **TODO:** read the papers in full before citing.

| Paper | Relevance | DOI |
|---|---|---|
| Han & Kim 2002 | Original QEA | 10.1109/tevc.2002.804320 |
| Platel et al. 2009 | Frames QEA as an EDA | 10.1109/tevc.2008.2003010 |
| Wang et al. 2014 | Q-individual equivalent to a PBIL-style vector | 10.1109/cec.2014.6900410 |
| Li et al. 2017 | QEA for HPO; the abstract says it optimised test-set accuracy | 10.1109/isc2.2017.8090826 |
| Xiong et al. 2018 | Review of rotation gates | 10.1016/j.swevo.2018.02.020 |
| Peng et al. 2019 | Surrogate-assisted QEA for HPO | 10.1109/cec.2019.8790256 |
| Szwarcman et al. 2022 | Quantum-inspired neural architecture search | 10.1016/j.asoc.2022.108674 |
| Awad et al. 2021, DEHB | Evolution + Hyperband, the closest competitor | 10.24963/ijcai.2021/296 |
| Takenaga et al. 2025, PF-DFS | Evolutionary algorithms + fidelity selection | 10.1016/j.asoc.2025.112750 |
| Zimmer et al. 2021 | Source of LCBench | 10.1109/tpami.2021.3067763 |
| Akiba et al. 2019 | Optuna | 10.1145/3292500.3330701 |
| Pfisterer et al. 2022 | YAHPO Gym | PMLR 188:3/1-39 |

Hyperband: Li et al., arXiv:1603.06560. BOHB: Falkner et al., arXiv:1807.01774. Both checked on arXiv.

## 7. Limitations

- Surrogates predict accuracy; they are not real training, and may be least reliable near the edges of a range.
- `de/hb` is a simplified stand-in for DEHB, and `tpe/hb` is Optuna TPE fed partial results, not official BOHB.
- `qea` leaves out Han & Kim's migration step. The main budget counts training share, not time (section 4).
- The two benchmarks share 30 datasets (section 3).

## 8. Next steps

See the scope lock at the top. Nothing else is planned.

Demo for a viva or interview: `python tune.py --data your.csv --target label --minutes 2 --compare`.
