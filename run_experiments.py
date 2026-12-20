"""Equal-budget, multi-seed comparison of HPO methods.

    python run_experiments.py                      # full run (all models, 20 seeds)
    python run_experiments.py --models svm --seeds 3 --budget 30   # quick check
    python run_experiments.py --dataset covertype  # large-scale pilot: 581k rows, XGBoost on GPU

Resumable: finished (model, method, seed) jobs already in <out>/raw.csv are skipped.

Per seed: a fresh stratified 80/20 split (same split for every method -> paired
comparison), scaler fit on the training part only, each optimizer gets at most
`budget` distinct CV evaluations (fewer only if it converges), the chosen config is refit on the training part and
scored once on the held-out test part.
"""
import argparse
import csv
import json
import os

from joblib import Parallel, delayed
from sklearn.datasets import fetch_covtype, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import hpo

# per-dataset defaults; covertype trains one model at a time because it has to fit on one GPU
DEFAULTS = {
    'breast_cancer': dict(models=['svm', 'logistic_regression', 'random_forest', 'gradient_boosting'],
                          seeds=20, budget=100, cv=5, out='results', jobs=max(1, (os.cpu_count() or 2) - 2)),
    'covertype': dict(models=['xgboost'], seeds=5, budget=50, cv=1, out='results_covertype', jobs=1),
}


def load(dataset):
    if dataset == 'breast_cancer':
        return load_breast_cancer(return_X_y=True)
    X, y = fetch_covtype(return_X_y=True)  # downloads once, then cached
    return X.astype('float32'), y - 1  # XGBoost needs labels from 0


def job(dataset, model, method, seed, budget, cv):
    X, y = load(dataset)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    obj = hpo.run(model, method, Xtr, ytr, budget, seed, cv)
    est = hpo.MODELS[model](**obj.best_params, random_state=seed).fit(Xtr, ytr)
    row = dict(model=model, method=method, seed=seed, budget=budget, cv=cv, best_cv=obj.best_score,
               test_acc=est.score(Xte, yte), n_evals=obj.n_evals, n_failed=obj.n_failed,
               cpu_s=round(obj.runtime, 2), best_params=json.dumps(obj.best_params))
    return row, obj.trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=list(DEFAULTS), default='breast_cancer')
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--methods', nargs='+', default=list(hpo.OPTIMIZERS))
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--budget', type=int)
    ap.add_argument('--cv', type=int, help='folds; 1 = single 80/20 holdout')
    ap.add_argument('--out')
    ap.add_argument('--jobs', type=int)
    a = ap.parse_args()
    for k, v in DEFAULTS[a.dataset].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    os.makedirs(a.out, exist_ok=True)

    raw_path, tr_path = os.path.join(a.out, 'raw.csv'), os.path.join(a.out, 'traces.csv')
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path, newline='') as f:
            for r in csv.DictReader(f):
                if (int(r['budget']), int(r['cv'])) != (a.budget, a.cv):
                    raise SystemExit(f'{raw_path} holds runs with a different budget/cv; use another --out')
                done.add((r['model'], r['method'], int(r['seed'])))
    tasks = [t for t in ((m, k, s) for m in a.models for s in range(a.seeds) for k in a.methods)
             if t not in done]
    print(f'{len(done)} jobs already done, {len(tasks)} to run', flush=True)
    raw_f, tr_f = open(raw_path, 'a', newline=''), open(tr_path, 'a', newline='')
    raw_w, tr_w = None, csv.writer(tr_f)
    if not done:
        tr_w.writerow(['model', 'method', 'seed', 'eval', 'best_so_far'])
    results = Parallel(n_jobs=a.jobs, return_as='generator_unordered')(
        delayed(job)(a.dataset, m, k, s, a.budget, a.cv) for m, k, s in tasks)
    for i, (row, trace) in enumerate(results, 1):
        if raw_w is None:
            raw_w = csv.DictWriter(raw_f, fieldnames=list(row))
            if not done:
                raw_w.writeheader()
        tr_w.writerows([row['model'], row['method'], row['seed'], e + 1, v] for e, v in enumerate(trace))
        tr_f.flush()
        raw_w.writerow(row)  # last, so a job only counts as done once its trace is saved
        raw_f.flush()
        print(f"[{i}/{len(tasks)}] {row['model']:20s} {row['method']:9s} seed={row['seed']} "
              f"cv={row['best_cv']:.4f} test={row['test_acc']:.4f} n={row['n_evals']} {row['cpu_s']}s", flush=True)
    raw_f.close(); tr_f.close()


if __name__ == '__main__':
    main()
