# QIEO: Quantum-Inspired Evolutionary Hyperparameter Optimization

A quantum-inspired evolutionary optimizer (QIEO) for tuning machine-learning hyperparameters, compared against random search on classic scikit-learn models.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

Machine Learning course project, Computer Engineering.

## Idea

Grid and random search spend most of their budget on poor settings. QIEO keeps a probability distribution over each hyperparameter (the "quantum-inspired" part: every candidate is sampled from these probabilities, like measuring a qubit), evaluates a population, and shifts the probabilities towards the best candidates each generation. The goal is to reach good settings in fewer evaluations.

```
initialise probabilities → sample population → cross-validate each candidate
        ↑                                                  │
        └──── update probabilities towards the elite ◄─────┘
```

## What's in the repo

| File | Contents |
|---|---|
| [`Quantum_Inspired_Hyperparameter_Optimization_Improved.ipynb`](Quantum_Inspired_Hyperparameter_Optimization_Improved.ipynb) | Main notebook: QIEO optimizer, random-search baseline, search spaces, experiments and plots |
| [`Quantum_Inspired_Hyperparameter_Optimization.ipynb`](Quantum_Inspired_Hyperparameter_Optimization.ipynb) | First version (also tried the Iris dataset) |
| [`PROBLEM_STATEMENT_ANALYSIS.md`](PROBLEM_STATEMENT_ANALYSIS.md) | Breakdown of the problem statement |
| [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md) | Long-form notes: algorithm walkthrough, literature, paper outline |

**Models tuned:** Random Forest, SVM, Gradient Boosting, Logistic Regression
**Dataset:** Breast Cancer Wisconsin (`sklearn.datasets.load_breast_cancer`)
**Compared on:** cross-validated accuracy, runtime, best-so-far accuracy per generation

## Run it

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Quantum_Inspired_Hyperparameter_Optimization_Improved.ipynb
```

Run all cells. The notebook prints the best hyperparameters per model and draws convergence curves, accuracy by generation and a QIEO vs random-search comparison. Outputs aren't saved in the repo, so run it to see the results.

## Limitations

- Small dataset and modest population sizes, chosen to keep runs fast
- Simplified QIEO: no parallel evaluation or adaptive update rates yet
- Only compared with random search so far

## Next steps

- Compare with Bayesian optimisation and Hyperband
- Larger datasets and deeper models
- Package the optimizer as a reusable module and write up the results as a paper

## Author

[Abhyudaya Aware](https://github.com/dragyo7) · Computer Engineering, SVPCET Nagpur
