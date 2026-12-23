"""Tune a classifier on any dataset, with any method in mfhpo.

    python tune.py --data my.csv --target label
    python tune.py --data covertype --model xgboost --budget 10
    python tune.py --data my.csv --target label --compare --seeds 3     # compare methods

--data is a CSV/Parquet file, or breast_cancer / digits / covertype. Text columns are one-hot encoded and
missing values are filled in. Set the budget in full trainings (--budget) or, better, in real time (--minutes).
With --minutes, xgboost's cheap trials use fewer trees and promoted configs continue training where they
stopped; otherwise cheap trials use a share of the training rows. Data is split 60/20/20: fit / choose the config / final test score.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import hpo
import mfhpo

COMPARE = ['random/full', 'random/hb', 'qea/full', 'qea/hb']
COMPARE_TIME = ['random/full', 'tpe/full', 'random/hb', 'pbil/hb', 'qea/hb']


def load_data(data: str, target: str | None):
    if not os.path.exists(data):
        from sklearn import datasets
        loaders = {'breast_cancer': datasets.load_breast_cancer, 'digits': datasets.load_digits,
                   'covertype': datasets.fetch_covtype}
        if data not in loaders:
            raise SystemExit(f'{data}: no such file, and not one of {list(loaders)}')
        X, y = loaders[data](return_X_y=True)
        return pd.DataFrame(X.astype('float32')), np.unique(y, return_inverse=True)[1]
    df = pd.read_parquet(data) if data.endswith('.parquet') else pd.read_csv(data)
    if target not in df:
        raise SystemExit(f'--target must be one of the columns: {list(df.columns)}')
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target])
    y = df.pop(target)
    if y.nunique() < 2:
        raise SystemExit(f'{target} has only one class; there is nothing to learn')
    if y.nunique() > 100:
        raise SystemExit(f'{target} has {y.nunique()} distinct values; only classification is supported')
    if y.value_counts().min() < 5:
        raise SystemExit(f'every class of {target} needs at least 5 rows')
    for c in df.columns.difference(df.select_dtypes('number').columns):  # text, bool, dates -> plain strings
        df[c] = df[c].astype(object).where(df[c].notna(), 'missing').astype(str).astype(object)
    return df, np.unique(y.astype(str), return_inverse=True)[1]


def tune(X: pd.DataFrame, y, model: str, sampler: str, schedule: str, budget: float, seed: int,
         minutes: float | None = None) -> dict:
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=seed)
    num = list(X.select_dtypes('number').columns)
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
        ('cat', OneHotEncoder(handle_unknown='ignore', max_categories=30, sparse_output=False),
         cat)])
    A = prep.fit_transform(X_fit).astype('float32')  # fitted on the fit part only
    B, C = prep.transform(X_val).astype('float32'), prep.transform(X_test).astype('float32')
    rng, n_class, rest = np.random.default_rng(seed), len(np.unique(y)), np.arange(len(y_fit))
    # nested subsets: one row per class first (so every class is always present), then random rows
    first = np.array([rng.choice(rest[y_fit == c]) for c in range(n_class)])
    order = np.concatenate([first, rng.permutation(np.setdiff1d(rest, first))])

    boosters = {}  # ponytail: kept in memory for the whole run; drop eliminated ones if models get huge

    def evaluate_trees(params, frac):
        key, want = tuple(params.values()), max(1, round(params['n_estimators'] * frac))
        done, booster = boosters.pop(key, (0, None))
        if want > done:
            m = hpo.MODELS[model](**{**params, 'n_estimators': want - done}, random_state=seed)
            booster = m.fit(A, y_fit, xgb_model=booster)
        if frac < 1.0:
            boosters[key] = (max(want, done), booster)
        return booster.score(B, y_val)

    def evaluate(params, frac):
        if not hpo.is_valid(params):
            return 0.0
        rows = order[:max(2 * n_class, round(frac * len(order)))]
        try:
            return hpo.MODELS[model](**params, random_state=seed).fit(A[rows], y_fit[rows]).score(B, y_val)
        except ValueError:  # a config this model rejects
            return 0.0

    t0 = time.perf_counter()
    if minutes:
        r = mfhpo.optimize(evaluate_trees if model == 'xgboost' else evaluate, hpo.SPACES[model], sampler, schedule,
                           minutes * 60, seed, clock=time.perf_counter, levels=64)
    else:
        r = mfhpo.optimize(evaluate, hpo.SPACES[model], sampler, schedule, budget, seed)
    best, best_params = (r.best, r.best_params) if r.best_params else r.partial[1:]
    if best_params is None:
        raise SystemExit('the time budget ended before any trial finished; use more --minutes')
    final = hpo.MODELS[model](**best_params, random_state=seed).fit(np.vstack([A, B]), np.r_[y_fit, y_val])
    return dict(model=model, method=f'{sampler}/{schedule}', seed=seed, budget=f'{minutes:g} min' if minutes else budget,
                val_acc=round(best, 5),
                test_acc=round(final.score(C, y_test), 5), seconds=round(time.perf_counter() - t0, 1),
                n_configs=len(r.seen), n_full=len(r.trace), best_params=json.dumps(best_params))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--target')
    ap.add_argument('--model', choices=list(hpo.SPACES), default='xgboost')
    ap.add_argument('--method', default='qea/hb', help='sampler/schedule, e.g. qea/hb, tpe/full')
    ap.add_argument('--budget', type=float, default=20)
    ap.add_argument('--minutes', type=float, help='search time per run; replaces --budget')
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--compare', action='store_true', help=f'run {COMPARE}, or with --minutes {COMPARE_TIME}')
    ap.add_argument('--out', help='CSV to append results to')
    a = ap.parse_args()
    if a.minutes is not None and a.minutes <= 0:
        ap.error('--minutes must be positive')
    if a.budget < 4:
        ap.error('--budget must be at least 4 (the cost of one Hyperband bracket)')
    X, y = load_data(a.data, a.target)
    print(f'{len(y)} rows, {X.shape[1]} columns, {len(np.unique(y))} classes', flush=True)
    for s in range(a.seeds):
        for m in ((COMPARE_TIME if a.minutes else COMPARE) if a.compare else [a.method]):
            row = tune(X, y, a.model, *m.split('/'), a.budget, s, a.minutes)
            print(row, flush=True)
            if a.out:
                pd.DataFrame([{'data': a.data, **row}]).to_csv(a.out, mode='a', index=False,
                                                              header=not os.path.exists(a.out))
