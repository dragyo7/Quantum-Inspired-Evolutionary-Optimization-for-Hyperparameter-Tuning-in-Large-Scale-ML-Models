# Quantum-Inspired Evolutionary Optimization for Hyperparameter Tuning in Large-Scale ML Models: Where Do the Gains Come From?

Draft, 2026-12-16. Authors: TODO. Anything marked TODO is not known yet and must not be guessed.

## Abstract

Quantum-inspired evolutionary algorithms (QEAs) are proposed for hyperparameter tuning, but their gains are rarely traced to a
specific part. We combine a Q-bit evolutionary search with Hyperband and switch its parts on and off: the budget schedule,
the search grid, the learned probabilities and the rotation gate. On 52 unseen surrogate datasets the combination has lower
regret than random search, random search with Hyperband and TPE after 20 full trainings. Most of that comes from Hyperband and
the grid. The learned probabilities add a gain by 50 trainings. The rotation gate brings no measurable gain, and in runs of 100 to 200 trainings it is slightly but significantly worse than a linear update. We show why it is not special:
without entanglement it is only a step-size rule on independent bit probabilities. The gains depend on how cost is counted: in
predicted training time they reverse for XGBoost on our small benchmark datasets when cheap trials use less data. Using fewer trees, and continuing them,
cuts the cheapest trial from 30% to 6% of a full training. In real training at equal time on 8 large datasets (280 runs), the gate again does not help (it loses to the
linear rule on 6 of 8), and no tuned method, including TPE and the official DEHB, is significantly better than another after correction for multiple comparisons.

## 1. Contributions

1. **A matched test of the rotation gate in hyperparameter tuning.** Gate and linear update have equal strength at p = 0.5 and share
   everything else. On 52 unseen datasets the 95% intervals rule out a gain from the gate above 0.003 regret at 20 trainings and
   0.001 at 50, against 0.074 for Hyperband. We found no earlier test of this kind for tuning (section 2 says how far we looked).
2. **Theory, checked against the code**: the exact gate update beside the linear one and where they differ (P1 to P4), and
   a count of how many configurations Hyperband can try for a given cost of cheap trials (P5).
3. **An open protocol** for judging such methods: matched parts, distinct unseen datasets, a fixed grid for random search too, and a
   budget in real time.
4. **An equal-time study** with real training on 8 large datasets (100,968 to 1,025,009 rows), including the official DEHB.

Supporting results, not claimed as new: Hyperband helps, cost can be sublinear, and fewer trees make cheap trials.

We do **not** claim a new optimizer, a quantum speed-up, or state-of-the-art results.

## 2. Related work

How much of each source was read is stated in the last table. Do not cite details beyond that.

**Quantum-inspired evolutionary algorithms.** Han and Kim (2002) introduced the Q-bit representation and the Q-gate, and tested them
on the knapsack problem. Platel et al. (2009) showed that QEA belongs to the estimation-of-distribution algorithms. Wang et al.
(2014) describe its individuals as probability vectors that struggle when variables interact. So the view in section 3 is not new.
What we add is the exact gate update beside a matched linear one, and a test of the difference in hyperparameter tuning.
Platel et al. also report that QEA adapts its learning speed and converges smoothly. We find no benefit from the gate here. Our
budgets are short and the problem differs, so this does not contradict their result.

**Multi-fidelity tuning.** Hyperband (Li et al.) tries many configurations cheaply and trains the best ones further. BOHB (Falkner et
al.) replaces its random sampling with a model. DEHB (Awad et al. 2021) uses differential evolution: after the first bracket, good
cheap configurations become parents for new ones instead of being promoted unchanged. PF-DFS (Takenaga et al. 2025) adds fidelity
selection to ranking-based evolutionary algorithms and reports results on 38 problems. Combining evolution with partial training is
therefore established, and we do not claim it.

**Quantum-inspired hyperparameter tuning already exists.** A 2017 paper (10.1109/isc2.2017.8090826) tunes a neural network on MNIST with
such an algorithm and compares it with random search. SA-QEA (2019, 10.1109/cec.2019.8790256) adds a surrogate model, close to our
model-guided variant. Q-NAS (2019, 10.1109/ijcnn.2019.8852453) searches network architectures. QIBONN (2025, arXiv:2511.08940) tunes
networks on 13 tabular datasets and reports being competitive. None of the parts we could read isolates the gate.

**Doubts about the quantum part are not new either.** Sorensen (2013) and Camacho-Villalon et al. (2022) criticise algorithms
whose novelty is mostly a metaphor; the second takes six of them apart and finds only known ideas. Closest to us, a 2026 critical
analysis (10.3390/pr14233860) benchmarks two quantum-inspired multi-objective algorithms at equal budgets. Its abstract reports that
they lose most comparisons and credits their one clear win to the binary encoding, not the quantum-inspired operator. Our result
points the same way in another setting: single-objective tuning, partial training and a matched control.

**Taking tuners apart is an established method.** Moosbauer et al. (2021, arXiv:2111.14756) ablate multi-fidelity tuners on YAHPO
Gym, the benchmark family we use, and already show that partial training improves results early in a run and that simple
components do well. Their design space has no Q-bit or PBIL sampler, which is the part we add.

**Counting cost.** Li et al. already report that training on a subset gave sublinear speed-ups, and that start-up costs reduced
Hyperband's gain across 117 datasets. The DEHB experiments count the cost of evaluations and leave out the optimizer's own time.
Kapoor and Perrone (2021, arXiv:2111.06924) tune XGBoost on datasets of 15 to 70 GB and find training time roughly linear in the number
of rows, so there Hyperband on subsets works well. They also warn that the number of trees changes model capacity. Our
benchmark datasets are far smaller, and there the savings are sublinear. **So our reversal for XGBoost holds at our scale, not in general.**

| Source | Read |
|---|---|
| Hyperband, arXiv:1603.06560 | Sections 1 to 4.4, through a reading assistant. TODO: check against the PDF |
| DEHB, arXiv:2105.09821 | Sections 1 to 5.3, through a reading assistant. TODO: check against the PDF |
| Kapoor & Perrone, arXiv:2111.06924 | Main text |
| Moosbauer et al., arXiv:2111.14756 | Introduction, related work and research questions; other parts by keyword |
| QIBONN, arXiv:2511.08940 | Introduction and method; results by keyword |
| 2017 paper, SA-QEA, Q-NAS, Sorensen, Camacho-Villalon et al., 2026 critical analysis | Abstract only. TODO: read the last one in full |
| BOHB, Han & Kim, Platel et al., Wang et al., PF-DFS | Abstract only (PF-DFS: also part of its code). TODO: read in full |

Search on 2026-12-16: about 25 keyword queries on OpenAlex, 3 web searches, and the papers citing the two earliest tuning papers and
Platel et al. We found no work combining quantum-inspired tuning with Hyperband and none with a matched gate test for tuning.
This is not proof that none exists.

## 3. Method

**Search.** Each parameter is 6 Q-bits, giving 64 levels that include both ends of its range. Ten individuals are measured in
turn. A measured solution that is worse than the best so far moves its individual toward the best.

**Theory.** Full proofs are in FINDINGS.md; `proofs.py` checks each against the implementation.

- *P1 (no quantum state is left).* Rotations act on one Q-bit at a time, so the register stays a product state. Measuring it
  gives independent bits with probabilities p_i = sin^2(t_i). The algorithm is therefore a univariate estimation-of-distribution
  algorithm, as Platel et al. argued; we prove it for this update directly.
- *P2 (the gate as an update rule).* For target bit 1 and angle d, while t + d <= pi/2:
  p' = p cos 2d + sin^2 d + sqrt(p(1-p)) sin 2d. The linear control (PBIL) is p' = p + sin 2d (1 - p).
- *P3 (fair control).* The two rules give the same step at p = 1/2, where every probability starts.
- *P4 (where they differ).* Near the wrong end the gate's step tends to sin^2 d, against sin 2d for the linear rule (0.095 and
  0.588 at d = 0.1 pi). Near the right end the gate reaches the cap 0.98 in a fixed number of steps, while the linear rule closes
  the gap geometrically. From 0.5 the gate needs 3 steps to reach the cap, the linear rule 4. From 0.02 both need 5. But a
  bit is updated only when it is measured different from the best (probability 1 - p), so in measurements the gap is large: from 0.5
  to at least 0.95 the gate needs 6.9 on average, the linear rule 18.6. The gate commits much earlier and explores less.

**Schedule.** Hyperband with shares 1/27, 1/9, 1/3 and 1. Only fully trained configurations count as results, unless a run
finishes none; its best partly trained one is then used.

**Cheap trials for XGBoost.** Share of trees instead of rows. A promoted configuration keeps its trees and adds the rest.

- *P5 (what a cheap trial buys).* One round of our Hyperband starts 49 configurations. Configurations per unit of time = 49 /
  total cost of the round's trainings. This is 3.13 when cost equals share, the usual assumption, and 1 for plain random search.

## 4. Protocol

| Study | Data | Cost unit | Role |
|---|---|---|---|
| A. Surrogate | YAHPO Gym `lcbench` and `rbv2_xgboost`: 123 distinct datasets; 52 unseen ones used for the tests | Share of training | Ablation |
| B. Surrogate, time | Same runs' datasets | Predicted training time | Post-hoc cost check |
| C. Pilot | Covertype, 581,012 rows | 5 minutes | Development only |
| D. Equal-time | 8 OpenML datasets, 100,968 to 1,025,009 rows | 2 or 5 minutes | Final test |

Settings were chosen on the dev half of A. One value per dataset, Wilcoxon signed-rank, Holm correction, bootstrap 95% intervals.

## 5. Results

### 5.1 Ablation (study A, 52 unseen datasets, 10 seeds)

Mean normalised regret: 0 = best known, 1 = median random configuration.

| Method | Adds | @20 | @50 |
|---|---|---|---|
| Random search | | 0.316 | 0.226 |
| + Hyperband | schedule | 0.242 | 0.185 |
| + 64-level grid | grid | 0.220 | 0.166 |
| + learned probabilities, linear (PBIL) | learning | 0.205 | 0.137 |
| + learned probabilities, rotation gate (QEA) | gate instead of linear | 0.211 | 0.144 |
| TPE, full trainings | reference | 0.262 | 0.163 |
| Notebook QIEO, full trainings | reference | 0.261 | 0.190 |

- **Schedule:** 0.074 lower at 20 (Holm p < 0.001).
- **Grid:** 0.022 lower at 20 (post-hoc, uncorrected p = 0.014).
- **Learning:** not clear at 20 (QEA p = 0.12, PBIL p = 0.08); lower by 0.022 and 0.030 at 50 (p = 0.003 and 0.0005).
  Post-hoc, uncorrected.
- **Rotation gate:** no gain. QEA is 0.006 worse than PBIL at 20 (p = 0.84) and 0.007 worse at 50 (Holm p = 0.20).
- **Whole method against TPE:** better at 20 (Holm p = 0.001), not significant at 50 (Holm p = 0.059).

### 5.2 Cost matters (study B, post-hoc)

After 20 units of predicted training time, QEA + Hyperband beats random search on 9 of 10 neural-network datasets (p = 0.03) and
loses on 48 of 50 XGBoost datasets (p < 0.001). There, training on 1/27 of the rows still takes about a third of the time.

### 5.3 Cheaper trials for XGBoost (study C, 16 configurations)

| Cheapest trial | Time | Rank correlation with full training |
|---|---|---|
| 1/27 of the rows | 30% | 0.90 |
| 1/27 of the trees, continued | 6% | 0.81 |

With this change, 5 minutes and 3 seeds on Covertype gave 0.966 for QEA + Hyperband, 0.955 for TPE, 0.954 for PBIL + Hyperband,
0.950 for random + Hyperband and 0.944 for random search. This is a pilot on a development dataset, not a test.

Putting the measured costs into P5 (counted by running the scheduler): fewer rows give 1.62 configurations per full training
of time, fewer trees from scratch 2.69, and fewer trees continued 3.28. This explains 5.2: with fewer rows, Hyperband tries
only 1.6 times as many configurations as random search, not 3 times.

### 5.4 Equal-time study (study D)

8 OpenML datasets, XGBoost, 2 or 5 minutes per run, 5 seeds, 240 runs plus 40 for DEHB. Results arriving after the time
limit do not count. Differences are in accuracy points, mean over datasets, with 95% bootstrap intervals over datasets.

| Main comparison (Holm over the three) | Difference | 95% CI | Wins/losses | Holm p |
|---|---|---|---|---|
| QEA + HB vs PBIL + HB | −0.07 | [−0.16, +0.00] | 2/6 | 0.75 |
| QEA + HB vs random + HB | +0.04 | [−0.03, +0.12] | 5/3 | 0.77 |
| QEA + HB vs TPE | +0.39 | [−0.09, +1.29] | 4/4 | 0.77 |
| QEA + HB vs DEHB (separate, uncorrected) | +0.02 | [−0.17, +0.25] | 3/5 | 0.95 |

Mean ranks: PBIL + HB 3.0, model-guided PBIL + HB 3.25, TPE 3.38, DEHB 3.5, QEA + HB 4.0, random + HB 5.0, random 5.88.
By section 6 these read: no evidence that learning helps beyond Hyperband at this scale, agreement with section 3 on the
gate (it wins on 2 of 8 datasets and its interval ends at +0.002), and no clear winner against TPE or DEHB. Except on poker
hand (where PBIL + HB reached 98.06% and TPE 94.39%), the best and worst of the seven methods differ by at most 0.60 points on any dataset, so
these datasets leave little room for any tuner. Per-dataset tables: `results_study/summary.md`, `results_study/dehb.md`.
Over all 21 pairs of methods none is significant after Holm (smallest uncorrected p = 0.023, model-guided PBIL + HB vs random search).

**Disturbed block.** In 8 of the 280 runs, all with seed 1, nothing was fully trained within the limit, so their result is a partly trained
configuration. The run log shows a slow period from 11:09 to about 15:30 on 2026-12-20, covering seed 1 and the start of seed 2 on
hls4ml_jets; 35 of the 52 runs in it tried at most half the usual number of configurations, against 0 of the other 188. We suspect other load on the laptop but cannot confirm it. Without that block (post hoc): QEA + HB minus PBIL + HB −0.06 (−0.13 to +0.01, 3/5), minus random + HB +0.21
(+0.01 to +0.52, 6/2, uncorrected p = 0.11), minus TPE +0.30 (−0.06 to +0.91), minus DEHB +0.06 (−0.09 to +0.26). The gate result
does not depend on that block; the size of the gain from learning does. The block should be rerun on an idle machine.

### 5.4b Each rule at its own best step (post-hoc, rule fixed before running)

Steps 0.025π, 0.05π, 0.1π and 0.2π, 10 seeds, chosen on the dev datasets. Both rules chose 0.1π. On the 52 unseen
datasets the gate minus the linear rule is +0.006 regret at 20 trainings (95% CI −0.003 to +0.018, 25/2/25) and +0.007
at 50 (−0.001 to +0.016, 19/3/30). A gate gain of 0.02 is ruled out at both budgets. The best test setting was the linear
rule at 0.05π, which the dev rule did not select. Source: `results_benchmark/posthoc_step.md`.

### 5.4c Long runs (post-hoc)

Both rules continued to 200 trainings, criterion fixed before running (`posthoc_long.py`, `results_benchmark/posthoc_long.md`).
The gate is worse by 0.011 at 100 (95% CI +0.002 to +0.020, 17/4/31) and by 0.012 at 200 (+0.002 to +0.022, 16/4/32), Holm
p = 0.019 for both over the four budgets. After 20 trainings 61% of the gate's bits are within 0.05 of 0 or 1, against 17% for the
linear rule. This fits early commitment as the cause but does not prove it. The step 0.1π was chosen at 20 and 50 trainings, not at 200.

### 5.5 Attempts that did not work

A model choosing among Q-bit samples gave small gains on dev and missed our adoption rule, so it is only a challenger in study D.
Training that model on raw scores, searching near the best configurations, and our own redesign of QIEO (on dev) did not help.

## 6. What each outcome of study D will mean

Written with 4 of 240 runs finished, all on one dataset, and not changed since.

| Main comparison (8 datasets, Holm) | If significant in favour | If not significant | If significant against |
|---|---|---|---|
| QEA + HB vs random + HB | Learning helps in real training | No evidence that learning helps beyond Hyperband at this scale | Learning hurts in real training |
| QEA + HB vs PBIL + HB | The gate helps in practice; section 3 is incomplete | Agrees with section 3, does not prove equality | The gate hurts |
| QEA + HB vs TPE | Competitive with a standard tool, for XGBoost at these budgets | No clear winner | Recommend TPE |

With 8 datasets, "not significant" is a likely result and is weak evidence. Report effect sizes and intervals beside p-values.

**The paper's main conclusion does not need study D to go our way.** It is: *the gains of quantum-inspired tuning come from the
budget schedule, the grid and the learned probabilities, not from the quantum-inspired gate.* Study D tests whether that holds in
real training. If it does not, the conclusion is limited to the surrogates and says so.

## 7. Limitations

- Study A uses predicted accuracies. Study D uses one model family (XGBoost) on one laptop GPU.
- The grid, time and model analyses are post-hoc.
- Entries in the benchmark shared datasets between dev and test. We found this later and removed the overlap (17 of 77 test entries).
- "Large-scale" here means 100,000 to 1 million rows on one laptop GPU. Industrial datasets are far larger and behave differently in cost.
- Spoken Arabic digit is classified one 10 ms sound frame at a time, so accuracy is near chance (about 15% against 10%). It was
  chosen before any result and stays in, but it can hardly separate the methods.
- Only tabular classification. No entanglement-based quantum-inspired method was tested, so the gate result covers only
  independent Q-bits.
- Times come from a shared machine, which disturbed one block of study D (section 5.4).
- Continued training favours methods that promote a configuration unchanged. DEHB usually creates a new one at the next level, so it
  mostly trains from scratch there. This is how DEHB is designed, but it means study D compares whole methods, not samplers alone.

## 8. Reproduce

`proofs.py` (section 3), `paper_tables.py` (5.1, 5.2), `tune.py` (5.3), `run_study.py` and `run_dehb.py` (5.4). See README.
