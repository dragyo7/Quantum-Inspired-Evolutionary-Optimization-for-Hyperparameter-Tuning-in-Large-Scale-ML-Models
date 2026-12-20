# Problem statement analysis

**Project:** Quantum-Inspired Evolutionary Optimization for Hyperparameter Tuning in Large-Scale ML Models

Short version: setup and code are in [README.md](README.md), results in README §7 and
`results/summary.md`, and the research direction in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## 1. The problem

Models need hyperparameters chosen before training. Grid search grows exponentially with the number
of parameters, and random search does not learn from past evaluations. The project asks whether a
quantum-inspired evolutionary search (QIEO) can do better for the same number of evaluations.

## 2. What the notebooks' QIEO does

1. Sample a random population of configurations.
2. Score each one by cross-validation accuracy.
3. Keep the top 30% (the elite).
4. Fit a distribution to the elite, one parameter at a time: a Gaussian for numbers, frequencies for categories.
5. Carry the elite over, sample the rest of the next generation, and repeat.

This is a univariate Estimation-of-Distribution Algorithm (EDA). "Superposition" and "measurement" are
analogies for a probability distribution and for sampling from it. There are no Q-bits, rotation gates
or quantum hardware. `hpo.py` has a separate `qea` optimizer that does use a rotation gate.

## 3. Requirements vs what was delivered

| Requirement | Status | Notes |
|---|---|---|
| Search large spaces | Met | Mixed continuous, integer and categorical spaces |
| Learn from evaluations | Met | Sampling is updated from the elite each generation |
| Balance exploration and exploitation | Partly | Can narrow too early. In the Improved notebook the best score never improved after generation 1 |
| Work across several models | Met | Random Forest, SVM, Gradient Boosting, Logistic Regression |
| **Improve on baselines** | **Partly** | The notebook's QIEO showed no significant gain on Breast Cancer. The new QEA + Hyperband beats random search on 52 unseen benchmark datasets, and TPE at 20 trainings but not clearly at 50 (README §7) |
| Scale to large problems | Partly | 153 surrogate datasets; real training on 581,012 rows is inconclusive (3 seeds) |
| Quantum-inspired | Analogy only | See §2 |

## 4. Limitations

- The notebooks use one small, easy dataset. The main study relies on surrogate benchmarks, so "Large-Scale" still needs more real training.
- Parameters are modelled independently, so interactions such as C with gamma are not captured.
- The notebooks fit log-scale parameters in linear space, which is a bug. `eda_logfix` in `hpo.py` is the corrected version.
- Each notebook shows a single seed. Use the multi-seed study for any claim.
- CMA-ES, a genetic algorithm and Hyperband are not compared yet.

## 5. Viva questions

**Is this quantum computing?** No. It runs on a normal CPU and borrows quantum ideas only as an analogy.

**Does QIEO beat random search?** The notebook's version did not on Breast Cancer. The new version (QEA + Hyperband)
does on 52 unseen benchmark datasets at equal share of training, mostly because of Hyperband and its search grid, not the
rotation gate. At equal training time it wins only on the neural-network half. An early claim of about 2% was not reproduced when the notebooks were run.

**Then what is the contribution?** A fair, reproducible comparison: equal budgets, 20 paired seeds,
corrected significance tests, and a check of whether the rotation gate itself matters.

**Why does random search do so well here?** Many configurations already score close to the best, and one
training sample shifts accuracy by 1/455 ≈ 0.0022, so there is little room to separate methods.

**Why not Bayesian optimization?** It is included as a baseline: TPE, through Optuna.

**What next?** More real large datasets, the official DEHB baseline, and the same grid for every method (see RESEARCH_PLAN.md).
