"""Run: pytest test_hpo.py -q"""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

import hpo

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)


def test_every_optimizer_uses_exact_budget_and_is_reproducible():
    for method in hpo.OPTIMIZERS:
        a = hpo.run('logistic_regression', method, X, y, budget=12, seed=3, cv=3)
        b = hpo.run('logistic_regression', method, X, y, budget=12, seed=3, cv=3)
        assert a.n_evals == 12 and len(a.trace) == 12, method
        assert a.trace == b.trace, f'{method} not reproducible'
        assert all(x <= y for x, y in zip(a.trace, a.trace[1:])), 'trace must be best-so-far'


def test_invalid_config_costs_budget_and_scores_zero():
    obj = hpo.Objective('logistic_regression', X, y, budget=5, seed=0, cv=3)
    assert obj({'C': 1.0, 'solver': 'lbfgs', 'penalty': 'l1'}) == 0.0
    assert obj.n_evals == 1 and obj.n_failed == 1


def test_cache_makes_repeats_free():
    obj = hpo.Objective('logistic_regression', X, y, budget=1, seed=0, cv=3)
    p = {'C': 1.0, 'solver': 'liblinear', 'penalty': 'l2'}
    obj(p)
    obj(p)  # would raise BudgetExhausted if charged
    assert obj.n_evals == 1


def test_cv1_uses_one_stratified_holdout():
    obj = hpo.Objective('logistic_regression', X, y, budget=1, seed=0, cv=1)
    (fit, val), = obj.cv.split(X, y)
    assert len(val) == round(0.2 * len(y)) and not set(fit) & set(val)
    assert 0.9 < obj({'C': 1.0, 'solver': 'liblinear', 'penalty': 'l2'}) <= 1


def test_qea_decode_stays_in_bounds():
    rng = np.random.default_rng(0)
    for model, space in hpo.SPACES.items():
        n = hpo.BITS * len(space)
        for bits in [np.zeros(n, int), np.ones(n, int), rng.integers(0, 2, n)]:
            p = hpo.decode(bits, space)
            for name, info in space.items():
                if info['type'] == 'categorical':
                    assert p[name] in info['choices']
                else:
                    assert info['range'][0] <= p[name] <= info['range'][1], (model, name, p[name])


def test_collapsed_optimizer_stops_instead_of_looping_forever():
    # 4 possible configs but budget 50: every optimizer must run out of new configs and stop
    space = {'degree': {'type': 'int', 'range': (2, 5)}}
    for method, opt in hpo.OPTIMIZERS.items():
        obj = hpo.Objective('svm', X[:60], y[:60], budget=50, seed=0, cv=3)
        with pytest.raises(hpo.BudgetExhausted):
            opt(obj, space, np.random.default_rng(0))
        assert obj.n_evals <= 4, method


def test_qea_initial_categorical_sampling_is_uniform():
    rng = np.random.default_rng(0)
    space = {'kernel': hpo.SPACES['svm']['kernel']}
    seen = [hpo.decode(rng.integers(0, 2, hpo.BITS), space)['kernel'] for _ in range(6000)]
    for c in space['kernel']['choices']:
        assert abs(seen.count(c) / 6000 - 1 / 3) < 0.04, c


def test_holm_matches_hand_computed_example():
    from analyze import holm
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
