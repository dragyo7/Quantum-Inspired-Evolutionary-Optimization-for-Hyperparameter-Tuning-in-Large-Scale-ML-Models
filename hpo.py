"""Hyperparameter optimizers compared under an identical evaluation budget.

Optimizers:
  rs        Random search (Bergstra & Bengio, 2012).
  qieo_eda  The notebook's "QIEO": fit Gaussian / frequency model to the top 30%,
            sample the next population, keep half the elites. Algorithmically this
            is an Estimation-of-Distribution Algorithm (cross-entropy-method style).
  qea       A genuinely quantum-inspired EA in the style of Han & Kim (2002):
            Q-bit individuals, observation, rotation gate toward the best solution.
  eda_logfix  Ablation: qieo_eda with its log-scale bug fixed.
  pbil        Ablation: qea with the rotation gate replaced by a linear probability update.
  tpe       Optuna's Tree-structured Parzen Estimator (state-of-practice baseline).

Every optimizer talks to the same Objective, which enforces the budget, caches
repeated configurations (so re-evaluating an elite is free for everyone), and
records the best-so-far trace after every evaluation. An optimizer that only proposes
already-seen configurations (MAX_REPEATS in a row) has converged and is stopped.
"""
import math
import time
from functools import partial

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score

# Same search spaces as Quantum_Inspired_Hyperparameter_Optimization_Improved.ipynb
SPACES = {
    'random_forest': {
        'n_estimators': {'type': 'int', 'range': (50, 500)},
        'max_depth': {'type': 'int', 'range': (3, 30)},
        'min_samples_split': {'type': 'int', 'range': (2, 20)},
        'min_samples_leaf': {'type': 'int', 'range': (1, 10)},
        'max_features': {'type': 'categorical', 'choices': ['sqrt', 'log2', None]},
    },
    'svm': {
        'C': {'type': 'float', 'range': (0.001, 1000), 'log': True},
        'gamma': {'type': 'float', 'range': (1e-5, 10), 'log': True},
        'kernel': {'type': 'categorical', 'choices': ['rbf', 'poly', 'sigmoid']},
        'degree': {'type': 'int', 'range': (2, 5)},
    },
    'gradient_boosting': {
        'n_estimators': {'type': 'int', 'range': (50, 400)},
        'learning_rate': {'type': 'float', 'range': (0.001, 0.5)},
        'max_depth': {'type': 'int', 'range': (2, 10)},
        'subsample': {'type': 'float', 'range': (0.6, 1.0)},
    },
    'logistic_regression': {
        'C': {'type': 'float', 'range': (0.0001, 100), 'log': True},
        'solver': {'type': 'categorical', 'choices': ['lbfgs', 'liblinear', 'saga']},
        'penalty': {'type': 'categorical', 'choices': ['l2', 'l1']},
    },
    # large-scale model (GPU); not in the notebooks
    'xgboost': {
        'n_estimators': {'type': 'int', 'range': (50, 300)},
        'max_depth': {'type': 'int', 'range': (3, 10)},
        'learning_rate': {'type': 'float', 'range': (0.01, 0.5), 'log': True},
        'min_child_weight': {'type': 'float', 'range': (0.1, 100), 'log': True},
        'subsample': {'type': 'float', 'range': (0.5, 1.0)},
        'colsample_bytree': {'type': 'float', 'range': (0.3, 1.0)},
        'reg_lambda': {'type': 'float', 'range': (0.001, 100), 'log': True},
    },
}


def _xgboost(**kw):
    from xgboost import XGBClassifier
    return XGBClassifier(device='cuda', tree_method='hist', **kw)


MODELS = {
    'random_forest': RandomForestClassifier,
    'svm': SVC,
    'gradient_boosting': GradientBoostingClassifier,
    # max_iter raised so saga/lbfgs evaluations converge instead of failing silently
    'logistic_regression': lambda **kw: LogisticRegression(max_iter=2000, **kw),
    'xgboost': _xgboost,
}


MAX_REPEATS = 1000  # consecutive already-seen proposals before a run counts as converged
BITS = 6  # bits per parameter in qea/pbil: 64 levels, near-uniform even for 3 choices


class BudgetExhausted(Exception):
    """Budget used up, or the optimizer stopped proposing new configurations."""


def is_valid(params):
    # lbfgs has no L1 penalty; such a config is a failed evaluation (score 0, costs budget)
    return not (params.get('penalty') == 'l1' and params.get('solver') == 'lbfgs')


class Objective:
    """Stratified k-fold CV accuracy (cv=1: one 80/20 holdout), with a hard evaluation budget."""

    def __init__(self, model, X, y, budget, seed, cv=5):
        self.model, self.X, self.y = model, X, y
        self.budget, self.seed = budget, seed
        self.cv = (StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed) if cv > 1
                   else StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed))
        self.cache, self.trace = {}, []
        self.best_score, self.best_params = -1.0, None
        self.n_evals = self.n_failed = self.repeats = 0

    def __call__(self, params):
        key = tuple(sorted(params.items(), key=lambda kv: kv[0]))
        if key in self.cache:
            self.repeats += 1
            if self.repeats >= MAX_REPEATS:
                raise BudgetExhausted
            return self.cache[key]
        if self.n_evals >= self.budget:
            raise BudgetExhausted
        self.n_evals += 1
        self.repeats = 0
        score = 0.0
        if is_valid(params):
            try:
                est = MODELS[self.model](**params, random_state=self.seed)
                score = float(cross_val_score(est, self.X, self.y, cv=self.cv,
                                              error_score='raise').mean())
            except ValueError:
                self.n_failed += 1
        else:
            self.n_failed += 1
        self.cache[key] = score
        if score > self.best_score:
            self.best_score, self.best_params = score, dict(params)
        self.trace.append(self.best_score)
        return score


# ---------------------------------------------------------------- sampling helpers

def sample_uniform(space, rng):
    p = {}
    for name, info in space.items():
        if info['type'] == 'int':
            p[name] = int(rng.integers(info['range'][0], info['range'][1] + 1))
        elif info['type'] == 'float':
            lo, hi = info['range']
            p[name] = float(math.exp(rng.uniform(math.log(lo), math.log(hi)))
                            if info.get('log') else rng.uniform(lo, hi))
        else:
            p[name] = info['choices'][int(rng.integers(len(info['choices'])))]
    return p


# ---------------------------------------------------------------- optimizers

def random_search(obj, space, rng):
    while True:
        obj(sample_uniform(space, rng))


def qieo_eda(obj, space, rng, pop_size=10, selection_ratio=0.3, log_fix=False):
    """Port of the notebook's QuantumInspiredOptimizer (Improved version).

    Same update rule; pop_size is 10 instead of 25 so a 100-evaluation budget
    still allows about 10 generations. log_fix=True fits log-scale parameters in
    log space, which the notebook does not do.
    """
    n_elite = max(1, int(pop_size * selection_ratio))
    pop = [sample_uniform(space, rng) for _ in range(pop_size)]
    while True:
        fit = [obj(p) for p in pop]
        order = np.argsort(fit)[::-1][:n_elite]
        elite = [pop[i] for i in order]
        dist = {}
        for name, info in space.items():
            vals = [e[name] for e in elite]
            if info['type'] == 'categorical':
                dist[name] = [vals.count(c) + 0.1 for c in info['choices']]
            else:
                if log_fix and info.get('log'):
                    vals = np.log(vals)
                std = np.std(vals) if len(vals) > 1 else 0.1 * (info['range'][1] - info['range'][0])
                dist[name] = (float(np.mean(vals)), max(float(std), 0.01))
        pop = elite[:max(1, n_elite // 2)]
        while len(pop) < pop_size:
            ind = {}
            for name, info in space.items():
                lo, hi = info.get('range', (None, None))
                if info['type'] == 'int':
                    m, s = dist[name]
                    ind[name] = int(np.clip(round(rng.normal(m, s)), lo, hi))
                elif info['type'] == 'float':
                    m, s = dist[name]
                    if log_fix and info.get('log'):
                        v = math.exp(rng.normal(m, s))
                    elif info.get('log'):
                        # notebook quirk kept on purpose: linear-space std used as log-space std
                        v = math.exp(rng.normal(math.log(max(m, 1e-10)), s / max(m, 1e-10)))
                    else:
                        v = rng.normal(m, s)
                    ind[name] = float(np.clip(v, lo, hi))
                else:
                    w = np.array(dist[name]) / sum(dist[name])
                    ind[name] = info['choices'][int(rng.choice(len(w), p=w))]
            pop.append(ind)


def decode(bits, space):
    """Binary string -> configuration. Each parameter owns a contiguous bit block."""
    p = {}
    for i, (name, info) in enumerate(space.items()):
        u = int(''.join(map(str, bits[i * BITS:(i + 1) * BITS])), 2) / 2 ** BITS  # in [0, 1)
        if info['type'] == 'categorical':
            p[name] = info['choices'][int(u * len(info['choices']))]
        elif info['type'] == 'int':
            lo, hi = info['range']
            p[name] = lo + int(u * (hi - lo + 1))
        else:
            lo, hi = info['range']
            u = u + 0.5 / 2 ** BITS  # bin centre
            p[name] = float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
                            if info.get('log') else lo + u * (hi - lo))
    return p


def qea(obj, space, rng, pop_size=10, delta=0.025 * math.pi, eps=0.02, rotate=True):
    """Quantum-inspired EA after Han & Kim (2002).

    Each Q-bit has P(1) = sin^2(theta), so storing P is equivalent to storing theta.
    Each individual is observed (sampled) to a bit string, then bits that differ from
    the best solution so far are rotated toward it by delta. P is clamped to
    [eps, 1-eps] in the spirit of the H_eps gate (Han & Kim, 2004).

    rotate=False is the PBIL-style ablation: a linear step toward the best bit, sized
    to equal the rotation at P = 0.5. Everything else is identical, so any performance
    difference is due to the rotation gate.
    ponytail: local/global migration from the original paper omitted; add it before
    claiming results about the full Han & Kim algorithm.
    """
    prob = np.full((pop_size, BITS * len(space)), 0.5)  # equal superposition
    best_bits, best_fit = None, -1.0
    while True:
        bits = (rng.random(prob.shape) < prob).astype(int)
        fit = [obj(decode(b, space)) for b in bits]
        j = int(np.argmax(fit))
        if fit[j] > best_fit:
            best_fit, best_bits = fit[j], bits[j].copy()
        worse = np.array(fit)[:, None] < best_fit
        if rotate:
            theta = np.arcsin(np.sqrt(prob)) + np.where(best_bits == 1, delta, -delta)
            new = np.sin(np.clip(theta, 0, math.pi / 2)) ** 2
        else:
            new = prob + math.sin(2 * delta) * (best_bits - prob)
        prob = np.clip(np.where(worse & (bits != best_bits), new, prob), eps, 1 - eps)


def tpe(obj, space, rng):
    import optuna
    from optuna.distributions import IntDistribution, FloatDistribution, CategoricalDistribution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {}
    for name, info in space.items():
        if info['type'] == 'int':
            dists[name] = IntDistribution(*info['range'])
        elif info['type'] == 'float':
            dists[name] = FloatDistribution(*info['range'], log=bool(info.get('log')))
        else:
            dists[name] = CategoricalDistribution(info['choices'])
    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=int(rng.integers(2**31))))
    while True:
        trial = study.ask(dists)
        study.tell(trial, obj(trial.params))


OPTIMIZERS = {
    'rs': random_search,
    'qieo_eda': qieo_eda,
    'eda_logfix': partial(qieo_eda, log_fix=True),
    'qea': qea,
    'pbil': partial(qea, rotate=False),
    'tpe': tpe,
}


def run(model: str, method: str, X, y, budget: int, seed: int, cv: int = 5) -> Objective:
    """Run one optimizer to budget. Returns the Objective (holds best + trace)."""
    obj = Objective(model, X, y, budget, seed, cv)
    rng = np.random.default_rng(seed)
    t0 = time.process_time()  # CPU time: unaffected by laptop sleep
    try:
        OPTIMIZERS[method](obj, SPACES[model], rng)
    except BudgetExhausted:
        pass
    obj.runtime = time.process_time() - t0
    return obj
