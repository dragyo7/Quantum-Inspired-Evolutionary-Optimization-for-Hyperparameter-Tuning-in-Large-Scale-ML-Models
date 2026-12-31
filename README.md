# Quantum-Inspired Evolutionary Optimization for Hyperparameter Tuning in Large-Scale ML Models

[![CI](https://github.com/dragyo7/Quantum-Inspired-Evolutionary-Optimization-for-Hyperparameter-Tuning-in-Large-Scale-ML-Models/actions/workflows/ci.yml/badge.svg)](https://github.com/dragyo7/Quantum-Inspired-Evolutionary-Optimization-for-Hyperparameter-Tuning-in-Large-Scale-ML-Models/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b.svg)](LICENSE)

> **Scope.** The main study covers 153 benchmark entries (123 distinct datasets) through two published surrogate benchmarks (neural networks
> and XGBoost), plus real training on Covertype (581,012 rows) and 8 OpenML datasets. The notebooks and `results/` are the earlier
> single-dataset study on Breast Cancer (569 rows). See [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## 0. How to reproduce

```
pip install -r requirements.txt
pytest test_hpo.py -q                      # sanity checks (budget, reproducibility, bounds)
python run_experiments.py                  # 4 models x 6 optimizers x 20 seeds, 100 evals each; resumable
python analyze.py                          # -> results/summary.md, results/anytime.png

# main study: 153 datasets, 13 methods
pytest test_mfhpo.py -q
python run_benchmark.py --split test       # -> results_benchmark/test.md, test.png

# tune a classifier on your own data (CSV or Parquet), or on covertype / digits / breast_cancer
python tune.py --data my.csv --target label --model random_forest --budget 20
python tune.py --data my.csv --target label --minutes 5 --compare                 # methods compared at equal real time
python tune.py --data covertype --model xgboost --budget 10 --compare --seeds 3   # faster with an NVIDIA GPU
```

The notebooks are single-seed demos. To try another dataset, change `DATASET` in their data-loading cell (`digits`,
`covertype`, or a CSV/Parquet path plus `TARGET`). Their saved outputs are for Breast Cancer. The scripts are the actual experiment.

| File | Purpose |
|---|---|
| `hpo.py` | Search spaces, budget-enforcing objective, optimizers: `rs`, `qieo_eda`, `eda_logfix`, `qea`, `pbil`, `tpe` |
| `run_experiments.py` | Paired multi-seed runner (same split per seed for every method) |
| `analyze.py` | Mean ± std tables, paired Wilcoxon with Holm correction, ranks, anytime curves |
| `mfhpo.py` | **Proposed method** (Q-bit search + Hyperband) and its baselines: 9 samplers x 2 budget schedules |
| `run_benchmark.py` | Main study on 153 datasets, with statistics across datasets |
| `posthoc_grid.py` | Check of how much of the win comes from QEA's search grid |
| `paper/` | IEEE conference version (`main.tex`, `refs.bib`, figures from `figures.py`); compile with `tectonic main.tex`, pdflatex or Overleaf |
| `FINDINGS.md` | **What is proven and how**: the maths, its predictions and the evidence, in detail and in simple terms |
| `proofs.py` | Checks every formula in FINDINGS.md against the real code |
| `PAPER.md` | **Paper draft**: claims, results, limitations |
| `paper_tables.py` | Benchmark numbers used in the paper |
| `posthoc_step.py` | Gives the rotation gate and the linear update each their best step size |
| `posthoc_long.py` | Gate against linear update in long runs, up to 200 full trainings |
| `check_overlap.py` | Main results again, on test datasets that never appear in the development half |
| `posthoc_views.py` | Same comparison by training time, and on held-out accuracy |
| `run_study.py` | Equal-time study with real XGBoost training on 8 large datasets (resumable) |
| `run_all.bat` | **Runs the long experiments** (study, DEHB, step-size test) in its own window. Start it again after a crash: finished runs are skipped |
| `run_dehb.py` | Official DEHB on the same datasets as `run_study.py`. Its packages live in `.dehb_pkgs` because DEHB needs a newer `dask` (used: `dehb==0.1.2`) |
| `test_dehb.py` | Checks the DEHB runner on a toy problem |
| `tune.py` | Tune a model on any classification dataset |
| `benchmarks/` | Surrogate models from YAHPO Gym (Pfisterer et al., 2022), `lcbench` and `rbv2_xgboost`. Apache 2.0 licence, see `benchmarks/lcbench/LICENSE-2.0.txt` |
| `results_benchmark/` | Results of the main study |
| `results_time/`, `results_study/` | Equal-time pilot and study |
| `test_hpo.py`, `test_mfhpo.py` | Tests |
| `results/` | Raw CSVs, `summary.md`, `anytime.png` |
| `figures/` | Figures saved by the notebooks |
| `RESEARCH_PLAN.md` | What this is, what can be published, what is still TODO |


### Getting the data for `run_study.py`

The 8 datasets are not in this repository (406 MB). Download each one's Parquet file from its OpenML page and save it as
`data/raw/<id>.pq`: [42468](https://www.openml.org/d/42468), [41228](https://www.openml.org/d/41228),
[1567](https://www.openml.org/d/1567), [1503](https://www.openml.org/d/1503), [46920](https://www.openml.org/d/46920),
[45563](https://www.openml.org/d/45563), [45069](https://www.openml.org/d/45069), [40672](https://www.openml.org/d/40672).
OpenML's Parquet file for 41228 (Klaverjas) is cut short, so use its ARFF file and convert it.
We checked that ARFF file against the MD5 checksum OpenML lists. The DEHB packages go in `.dehb_pkgs` (see `run_dehb.py`).

## 1. Project Overview

This project implements a Quantum-Inspired Evolutionary Optimization (QIEO) framework for
hyperparameter tuning and compares it against a Random Search baseline across multiple
machine learning models (Random Forest, SVM, Gradient Boosting, Logistic Regression).

**What the "QIEO" actually is.** Algorithmically, the notebook's QIEO is a univariate
Estimation-of-Distribution Algorithm (EDA): it fits an independent Gaussian or frequency
model to the top 30% of configurations and samples the next generation from it. It has no
Q-bits or rotation gates. For a true quantum-inspired comparison, `hpo.py` also implements
a Han & Kim (2002)-style QEA (Q-bit individuals + rotation gate), plus TPE as a
state-of-practice baseline.

What is hyperparameter tuning?

- Hyperparameters are external configuration values (e.g., number of trees, learning rate)
  that govern model training but are not learned during training.
- Hyperparameter tuning is the process of searching for values that produce the best
  model performance on validation data.

Why is it important?

- Good hyperparameters can dramatically improve model accuracy and generalization.
- Poor hyperparameters lead to underfitting, overfitting, or wasted compute budget.

Limitations of traditional methods

- Grid Search: exhaustive, combinatorial explosion as search space grows.
- Random Search: simpler and often more efficient than grid search, but it still
  scales poorly for very large or structured spaces and provides no adaptive learning.

Introduction to Quantum-Inspired Evolutionary Optimization (QIEO)

- QIEO uses quantum computing as an analogy (sampling as "measurement") and borrows from
  evolutionary algorithms (population, selection, mutation) to
  build a probability-driven optimizer that adaptively focuses search on promising
  hyperparameter regions.
- It uses probabilistic representation and update rules to guide the generation of
  candidate hyperparameter sets over generations.

Why evolutionary optimization is useful for large search spaces

- Evolutionary methods work with populations of solutions and use selection to retain
  promising candidates, enabling efficient exploration and exploitation.
- They are robust to noisy evaluation functions and can handle discrete, continuous,
  and mixed-type hyperparameters.

---

## 2. Problem Statement

Traditional hyperparameter tuning methods become inefficient when the hyperparameter
search space grows large. This project proposes a Quantum-Inspired Evolutionary
Optimization framework to efficiently search for near-optimal hyperparameters across
multiple machine learning models.

In simple terms: when there are many hyperparameters and many possible values, naive
search becomes too slow. QIEO aims to find good settings faster by learning which
regions of the search space are promising and guiding sampling accordingly.

---

## 3. Expected Goals vs What Was Implemented

**Expected Goals**

- Build a reusable hyperparameter optimization framework
- Compare optimization methods (QIEO vs Random Search)
- Demonstrate optimization convergence across generations
- Visualize optimization and model performance
- Support tuning for multiple ML models (RF, SVM, GB, LR)

**Actual Implementation**

- Implemented a QIEO optimizer inside a Jupyter Notebook
- Implemented Random Search as a baseline
- Defined search spaces for Random Forest, SVM, Gradient Boosting, Logistic Regression
- Evaluated models using cross-validation and recorded accuracy/runtime
- Produced convergence plots, accuracy-vs-generation plots, and model comparison charts
- Provided visualization of hyperparameter progression and selected best settings

- Equal-budget, multi-seed experiment pipeline with statistical tests (`hpo.py`,
  `run_experiments.py`, `analyze.py`)

Notes: the notebooks are single-seed research demos. Reproducible results (fixed seeds,
equal budgets, raw CSVs) come from the scripts.

---

## 4. System Architecture

Overall pipeline:

Dataset → Model Selection → Hyperparameter Search Space → QIEO Optimizer → Model Training → Evaluation → Visualization

Simple ASCII pipeline:

```
[Dataset]
     ↓
[Model Selection (RF, SVM, GB, LR)]
     ↓
[Search Space Definitions]
     ↓
[QIEO Optimizer] ↔ [Random Search Baseline]
     ↓
[Train / Cross-Validate Model with chosen hyperparameters]
     ↓
[Evaluation Metrics + Runtime Measurement]
     ↓
[Visualizations & Convergence Plots]
```

Components explained:

- Dataset: a preprocessed dataset loaded in the notebook (train/test splits or CV folds)
- Model Selection: the list of ML algorithms to tune and evaluate
- Search Space: parameter definitions (ranges, types, distributions)
- QIEO Optimizer: quantum-inspired population optimizer with probabilistic updates
- Evaluation: cross-validation, accuracy, confusion matrix, runtime logging
- Visualization: convergence, performance comparison charts

---

## 5. QIEO Algorithm Explanation (Beginner-Friendly)

QIEO merges quantum-inspired probability updates with evolutionary operators. Steps:

1. Population initialization

   - Create an initial population of candidate hyperparameter vectors.
   - Instead of deterministic encoding, maintain a probability distribution over
     each hyperparameter value.

2. Candidate solutions

   - Sample candidate hyperparameter sets from the current probability distributions.

3. Fitness evaluation

   - For each candidate, train (or partially train) the selected model and evaluate
     performance using a metric (e.g., validation accuracy).

4. Evolutionary selection

   - Rank candidates by fitness and select the top performers (elite set) to guide updates.

5. Probability updates

   - The notebook's QIEO sets the next distribution to the elite's mean/std (numeric)
     or elite frequencies + 0.1 pseudocount (categorical). This is an EDA update, not
     a rotation gate. Each hyperparameter is modelled independently, so interactions
     between parameters are not captured.
   - The separate `qea` optimizer in `hpo.py` uses a real rotation gate: it rotates the
     Q-bit angle θ (P(1) = sin²θ) toward the best solution's bit.

6. Generation of new candidates

   - Sample a new population from the updated probabilities and (optionally)
     inject mutation or random exploration to preserve diversity.

7. Convergence

   - Repeat evaluation and updates for a fixed number of generations or until
     improvements become negligible.

Key intuition: the optimizer learns where to sample more often while keeping
diversity to avoid local optima.

---

## 6. Code Structure and Review

The notebook is organized into several logical sections. Below is a code-review style
walkthrough of each major section.

- Dataset loading

  - Loads the dataset, runs minimal preprocessing, and sets up cross-validation.
  - Well done: clear separation of data and experiment code.
  - Improve: add reproducible seeding and data pipeline functions for reuse.

- Model selection

  - Defines model constructors and default arguments for RF, SVM, GB, LR.
  - Well done: uses scikit-learn models (or compatible wrappers).
  - Improve: factor models into a dict-of-configs for better extensibility.

- Search space definitions

  - Uses dictionaries describing name, type (int/float/categorical), and ranges.
  - Well done: search spaces defined per model.
  - Improve: use a small helper to validate sampled values and support conditional params.

- Optimizer class (QIEO)

  - Core of the implementation: initialization, sampling, fitness evaluation, update rules.
  - Fixed: an unused `learning_rate` parameter was removed.
  - Known bug, kept in the notebooks and in `hpo.py::qieo_eda` so results describe the
    original method: log-scale parameters (C, gamma) are fitted in linear space, which
    pulls the search toward large values. `eda_logfix` is the corrected version.
  - Elites are re-evaluated every generation in the notebooks. In `hpo.py`, repeats are
    cached and do not consume budget.

- Random Search baseline

  - Straightforward sampling of hyperparameters uniformly/randomly and evaluation.
  - Fixed: it now gets the same number of evaluations as QIEO. Previously it got 100
    against QIEO's 300 (original notebook) or 500 (Improved notebook), while a code
    comment claimed the budgets matched.

- Evaluation pipeline

  - Runs CV, collects accuracy and runtime for each trial, and stores results in DataFrames.
  - Well done: records both performance and time for fair comparison.
  - Improve: add more metrics (precision/recall/F1) and aggregated confidence intervals.

- Visualization modules

  - Plots convergence, best-so-far accuracy, model comparisons, and hyperparameter traces.
  - Well done: clear, annotated plots.
  - Improve: export figures to a `figures/` folder and use consistent color palettes.

Code quality suggestions

- Extract reusable functions and classes into separate .py modules for testing and reuse.
- Add logging and error handling for failed training runs.
- Provide a small config file or cell to set experiment-wide parameters (seed, CV folds).

---

## 7. Results and Experiment Analysis

All numbers below were measured. None are estimates.

### Main study: 52 unseen datasets

Normalised regret after 20 and 50 full trainings (0 = best known, 1 = median random configuration; lower is better).
10 seeds. Tests: `results_benchmark/paper_tables.md`. Write-up: [PAPER.md](PAPER.md).

| Method | @20 | @50 |
|---|---|---|
| PBIL + Hyperband (no rotation gate) | 0.205 | 0.137 |
| **QEA + Hyperband (studied method)** | **0.211** | **0.144** |
| Random + Hyperband, same 64-level grid | 0.220 | 0.166 |
| Random + Hyperband | 0.242 | 0.185 |
| Notebook QIEO | 0.261 | 0.190 |
| TPE (Optuna) | 0.262 | 0.163 |
| Random search | 0.316 | 0.226 |

![Regret against budget, all 77 test entries](results_benchmark/test.png)

- At 20 trainings the studied method beats random search, random + Hyperband, TPE and the notebook's QIEO (Holm p <= 0.003).
  At 50 its lead over TPE is not significant (Holm p = 0.059).
- Hyperband gives the largest gain, then the grid. Learning adds a gain by 50 trainings. The rotation gate adds nothing measurable, and is slightly worse in runs of 100 or more trainings.
- The benchmark has 77 test entries, but 17 of them use a dataset that was also in the development half. They are left out of
  the table. The figure shows all 77.
- **Caveat: the budget above is share of training, not time.** Counted in predicted time, the gain over random search holds
  for neural networks but reverses for XGBoost, where training on less data saves too little time
  (`results_benchmark/posthoc_views.md`).
- **Caveat:** these accuracies are predicted by surrogate models, so real training is the check that matters.

### Real training at equal time: 8 large datasets (280 runs)

XGBoost, 100,968 to 1,025,009 rows, 2 or 5 minutes per run, 5 seeds. Mean test accuracy difference in points
(`results_study/summary.md`, `results_study/dehb.md`):

| Comparison | Difference | Wins/losses | Holm p |
|---|---|---|---|
| QEA + HB vs PBIL + HB (gate vs no gate) | −0.01 | 3/5 | 1.0 |
| QEA + HB vs Random + HB | +0.17 | 6/2 | 0.12 |
| QEA + HB vs TPE | +0.20 | 5/3 | 1.0 |
| QEA + HB vs official DEHB | +0.17 | 3/5 | 0.84 (uncorrected) |

No difference is significant after correction. The gate shows no gain; random search ranks last. 54 runs from a period when the machine was slow
were redone (old rows in `results_study/raw_disturbed.csv`, comparison in `results_study/dehb.md`).
On the benchmark, in long runs (100 and 200 trainings), the gate is slightly but significantly worse (`results_benchmark/posthoc_long.md`). Full reasoning: [FINDINGS.md](FINDINGS.md).

### Real training: Covertype (581,012 rows, XGBoost)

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

### Earlier study: Breast Cancer only

**Before the fixes** (original notebook, 1 seed, QIEO 300 evals vs RS 100, 3-fold CV):

| Model | RS CV | QIEO CV | RS test | QIEO test | QIEO / RS time |
|---|---|---|---|---|---|
| Random Forest | 0.9604 | 0.9538 | 0.9474 | 0.9474 | 1.41× |
| SVM | 0.9802 | 0.9802 | 0.9737 | 0.9737 | 1.82× |
| Gradient Boosting | 0.9627 | 0.9649 | 0.9561 | 0.9561 | 2.85× |
| Logistic Regression | 0.9802 | 0.9824 | 0.9825 | 0.9825 | 1.93× |

Even with 3× the evaluations, QIEO's mean CV change was −0.06% and test accuracy was identical.

**Equal-budget, multi-seed study** (`results/summary.md`):

Setup: 100 evaluations per method, 5-fold CV, 20 paired seeds, Holm-corrected Wilcoxon tests.

| Method | SVM CV | SVM test | LogReg CV | LogReg test | RF CV | RF test |
|---|---|---|---|---|---|---|
| Random search | 0.9768 ± 0.0041 | 0.9781 ± 0.0144 | 0.9798 ± 0.0040 | 0.9807 ± 0.0119 | 0.9591 ± 0.0061 | 0.9627 ± 0.0173 |
| QIEO (as in the notebook) | 0.9735 ± 0.0099 | 0.9706 ± 0.0174 | 0.9790 ± 0.0049 | 0.9785 ± 0.0119 | 0.9585 ± 0.0061 | 0.9614 ± 0.0176 |
| QIEO, log-scale bug fixed | 0.9757 ± 0.0095 | 0.9759 ± 0.0153 | 0.9795 ± 0.0044 | 0.9807 ± 0.0112 | 0.9585 ± 0.0061 | 0.9614 ± 0.0176 |
| QEA (rotation gate) | 0.9782 ± 0.0042 | 0.9732 ± 0.0152 | 0.9809 ± 0.0033 | 0.9781 ± 0.0122 | 0.9600 ± 0.0053 | 0.9632 ± 0.0181 |
| PBIL (no rotation gate) | 0.9782 ± 0.0043 | 0.9724 ± 0.0151 | 0.9807 ± 0.0031 | 0.9781 ± 0.0122 | 0.9598 ± 0.0055 | 0.9636 ± 0.0185 |
| TPE (Optuna) | 0.9779 ± 0.0054 | 0.9772 ± 0.0138 | 0.9814 ± 0.0031 | 0.9811 ± 0.0122 | 0.9613 ± 0.0058 | 0.9614 ± 0.0157 |

- Only one difference from random search is significant after Holm correction: TPE's CV score on Random Forest (p = 0.019).
  It does not carry over to test accuracy.
- The notebook's QIEO has the lowest mean CV score on every model (tied with its fixed version on Random Forest).
- QEA and PBIL reached the same CV score in 53 of 60 runs, so the rotation gate made little visible difference.
- Gradient Boosting was stopped on purpose at 25 of 120 runs, to free the CPU for the timed study. Its partial rows are in
  `results/partial_gradient_boosting_raw.csv` and are not analysed.

**Interpretation and caveat.** With 455 training samples, mean CV accuracy moves in
steps of 1/455 ≈ 0.0022. Differences of that size are a single sample. All
of the best configurations found sit near a 0.96–0.98 ceiling, so this dataset cannot separate
optimizers well. See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) §4.

---

## 8. Visualizations Explained

- Accuracy vs Generation

  - Shows best-so-far (or average) accuracy across generations. Insight: how quickly
    an optimizer finds high-quality hyperparameters.

- Optimization Convergence

  - Plots the distribution of population fitness each generation. Insight: whether
    the population is converging (tightening distribution) or staying diverse.

- Model Comparison Charts

  - Bar charts or grouped plots comparing final accuracy and runtime for each model
    under QIEO and Random Search. Insight: which model benefitted most from optimization.

- Confusion Matrix

  - One confusion matrix, for the best model, chosen by CV accuracy (not test accuracy).

- Hyperparameter Convergence Plots

  - Trace plots that show how sampled values for each hyperparameter evolve.
  - Insight: which ranges the optimizer explored and eventually favored.

Each plot includes:

- Axis labels and legend
- A clear caption describing what the plot shows and how to interpret it

---

## 9. Literature Review (Short)

- Grid Search

  - Exhaustive search over a fixed grid. Simple but suffers from exponential growth
    with dimensionality.

- Random Search (Bergstra & Bengio, 2012)

  - Samples hyperparameters at random and often outperforms grid search when only a
    small number of hyperparameters matter.

- Bayesian Optimization

  - Builds a surrogate model (e.g., Gaussian Process) of the objective and uses an
    acquisition function to select promising points. Very effective for expensive
    evaluations but can struggle with high-dimensional or categorical spaces.

- Evolutionary Algorithms

  - Population-based optimizers (GA, CMA-ES, PSO) that use selection, mutation, and
    recombination to evolve solutions. Good for mixed-type, noisy, or multi-modal spaces.

- Quantum-Inspired Optimization

  - Uses Q-bit encodings and rotation-gate updates (Han & Kim, 2002). It does not need
    quantum hardware. Note: since P = sin²θ, a rotation is a reparameterised
    probability-vector update (PBIL-like), and QEA has been analysed as an EDA
    (Platel et al., 2009). DOIs are in RESEARCH_PLAN.md.

Where this project fits

- The notebook's QIEO is a univariate EDA. Whether quantum-inspired updates help HPO at
  all, under equal budgets, is the open question. See [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

---

## 10. IEEE Paper Writing Guide

Use the following sections for an IEEE-format paper and map notebook content accordingly.

- Abstract

  - One-paragraph summary of the problem, proposed method (QIEO), experiments, and
    main quantitative results (e.g., relative improvement and runtime savings).

- Introduction

  - Motivation for hyperparameter optimization, limitations of current methods,
    and contributions of this work.

- Related Work

  - Short survey: Grid Search, Random Search, Bayesian Optimization, Evolutionary
    Algorithms, and prior quantum-inspired methods.

- Methodology

  - Formal description of QIEO, including algorithm pseudocode, sampling/rotation
    operators, and parameter settings.

- Experimental Setup

  - Dataset(s) used, preprocessing steps, model descriptions, search spaces,
    evaluation protocol (CV folds, seeds), and compute environment.

- Results and Discussion

  - Report accuracy, runtime, convergence plots, statistical tests (e.g., paired t-test
    or Wilcoxon), and qualitative analysis of hyperparameter settings discovered.

- Conclusion

  - Summary of findings, limitations, and future work.

- Appendix (optional)

  - Hyperparameter search space tables, additional plots, and pseudocode listings.

Tips:

- Include tables of numeric results and clear captions for all figures.
- Report reproducibility details: random seeds, package versions, and exact CV splits.

---

## 11. Limitations of the Current Project

- The main study uses surrogate benchmarks. Real training covers one model family (XGBoost) on Covertype and 8 OpenML datasets.
- The Breast Cancer study is one small dataset with a ceiling near 0.98. It cannot separate optimizers reliably.
- The notebook's QIEO is not quantum-inspired in the technical sense (see §1).
- `qea` omits the migration step of Han & Kim (2002).
- Baselines still missing: CMA-ES, GA, and BOHB.
- In the Breast Cancer study, seeds re-split one dataset, so significance there says nothing about other datasets.
- In the original notebook's saved output, the Gradient Boosting QIEO time (39,725 s) includes
  hours when the laptop was asleep. Ignore that runtime and the averages based on it.

---

## 12. Future Improvements

- Run experiments on larger, more diverse datasets (e.g., UCI + public benchmarks).
- Tune more complex models, including deep neural networks and their hyperparameters.
- Add GPU acceleration for training and batch evaluations.
- Increase population size and number of generations; enable distributed evaluations.
- Compare with the official BOHB package.
- Implement parallel, asynchronous evaluation and checkpointing for long runs.

---

## 13. User Interface Ideas

- Streamlit dashboard

  - Launch experiments, visualize live convergence, and interactively inspect hyperparameter traces.

- Web interface

  - Submit datasets and configurations, run optimizations remotely, and download results.

- Visualization dashboard

  - Interactive plots (plotly) to zoom into convergence regions and compare models.

- Experiment configuration UI

  - Allow researchers to configure search spaces, optimizer settings, and parallel budgets
    without editing notebook cells.

These interfaces improve usability and reproducibility for non-expert users.

---

## 14. Educational Explanation (For Students)

- What are hyperparameters?

  - Settings you choose before training (e.g., number of trees, regularization strength).

- What does optimization mean in ML?

  - Finding the settings (weights or hyperparameters) that minimize an objective, such
    as validation error.

- Why evolutionary algorithms work well for search problems?

  - They explore many candidate solutions at once, use selection to keep good ones,
    and use variation (mutation/recombination) to explore new areas, making them
    robust in complex landscapes.

Simple analogy: imagine many explorers (population) searching a mountainous landscape.
Each explorer reports their height (fitness). The group gradually focuses on regions
that produce higher heights while keeping some explorers roaming to find unseen peaks.

---

## 15. Final Summary

- Achievements

  - Implemented QIEO (EDA-style), a Han & Kim-style QEA, Random Search and TPE behind one
    budget-enforcing objective, with a paired multi-seed runner and statistical tests.

- What was demonstrated

  - See §7 and `results/summary.md`.

- Where to go next

  - [RESEARCH_PLAN.md](RESEARCH_PLAN.md): decisions, what can be claimed, related work and next steps.

---

## License and citation

The code is under the [MIT licence](LICENSE). Two things are not covered by it:

- The surrogate models in `benchmarks/` come from YAHPO Gym and are Apache 2.0 ([licence](benchmarks/lcbench/LICENSE-2.0.txt)).
- The paper text and figures (`PAPER.md`, `paper/`) are all rights reserved until publication.

To cite this work, use the "Cite this repository" button on GitHub or [CITATION.cff](CITATION.cff).
