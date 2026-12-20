"""Equal-time study on 8 large OpenML datasets with real XGBoost training. Resumable: finished runs are skipped.

    python run_study.py            # about 2.5 minutes to 5.5 minutes per run
    python run_study.py --report   # tables and tests only

Files are expected in data/raw/<OpenML id>.pq (see RESEARCH_PLAN.md, section 0).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import tune
from analyze import holm, md

OUT = 'results_study'
# OpenML id: (name, target, minutes per run, columns to drop)
DATASETS = {
    42468: ('hls4ml_jets', 'class', 5, []),
    41228: ('klaverjas', 'outcome', 5, ['index', 'leaf_count', 'time_real']),
    1567: ('poker_hand', 'Class', 5, []),
    1503: ('spoken_digit', 'Class', 5, []),
    46920: ('airline_satisfaction', 'satisfaction', 2, []),
    45563: ('dota2', 'Team_won', 2, []),
    45069: ('diabetes130', 'class', 2, []),
    40672: ('fars', 'class', 2, []),
}
METHODS = ['random/full', 'tpe/full', 'random/hb', 'pbil/hb', 'qea/hb', 'gpbil/hb']
# fixed before the first run: the main tests share one Holm correction, the rest are exploratory
MAIN = [('qea/hb', 'random/hb'), ('qea/hb', 'pbil/hb'), ('qea/hb', 'tpe/full')]
EXPLORATORY = [('gpbil/hb', 'qea/hb'), ('gpbil/hb', 'pbil/hb'), ('gpbil/hb', 'random/hb'), ('gpbil/hb', 'tpe/full'),
               ('qea/hb', 'random/full'), ('random/hb', 'random/full')]
SEEDS = 5


def load(i: int):
    """Clean copy (no id columns) -> the same loader that tune.py uses."""
    name, target, _, drop = DATASETS[i]
    path = f'data/{name}.parquet'
    if not os.path.exists(path):
        pd.read_parquet(f'data/raw/{i}.pq').drop(columns=drop).to_parquet(path)
    return tune.load_data(path, target)


def readable(i: int) -> bool:
    import pyarrow.parquet as pq
    try:
        pq.ParquetFile(f'data/raw/{i}.pq')
        return True
    except (OSError, ValueError):  # missing or damaged
        return False


def run():
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/raw.csv'
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path)[['data', 'method', 'seed']].itertuples(index=False, name=None))
    for seed in range(SEEDS):  # seed by seed, so an early stop still covers every dataset
        for k, (i, (name, _, minutes, _)) in enumerate(DATASETS.items()):
            shift = (seed + k) % len(METHODS)  # rotate the order so no method always runs first
            todo = [m for m in METHODS[shift:] + METHODS[:shift] if (name, m, seed) not in done]
            if not todo:
                continue
            if not readable(i):
                print(f'{name}: no readable file in data/raw, skipped', flush=True)
                continue
            X, y = load(i)
            for m in todo:
                row = {'data': name, **tune.tune(X, y, 'xgboost', *m.split('/'), 20, seed, minutes)}
                pd.DataFrame([row]).to_csv(path, mode='a', index=False, header=not os.path.exists(path))
                print({k: v for k, v in row.items() if k != 'best_params'}, flush=True)


def report():
    d = pd.read_csv(f'{OUT}/raw.csv')
    full = d.groupby(['data', 'seed']).method.nunique() == len(METHODS)  # only seeds that every method finished
    d = d.set_index(['data', 'seed'])[full.reindex(d.set_index(['data', 'seed']).index).to_numpy()].reset_index()
    p = d.pivot_table(index='data', columns='method', values='test_acc')[METHODS]
    rows = []
    for a, m in MAIN + EXPLORATORY:
        x = p[a] - p[m]
        rows.append((f'{a} vs {m}', f'{100 * x.mean():+.2f}', f'{(x > 0).sum()}/{(x == 0).sum()}/{(x < 0).sum()}',
                     wilcoxon(x).pvalue if x.any() else 1.0))
    c = pd.DataFrame(rows, columns=['comparison', 'mean gain (points)', 'win/tie/loss', 'p'])
    c['p_holm'] = [f'{v:.2g}' for v in holm(c.p[:len(MAIN)])] + ['exploratory'] * len(EXPLORATORY)
    c['p'] = [f'{v:.2g}' for v in c.p]
    out = [f'# Equal-time study: {len(p)} datasets, {len(d)} runs\n', 'Test accuracy, mean over seeds:\n',
           md(p.round(4).reset_index()), '', f'Mean rank (1 = best): {p.rank(axis=1, ascending=False).mean().round(2).to_dict()}',
           f'\nSpread between seeds (std): {d.groupby(["data", "method"]).test_acc.std().groupby("method").mean().round(4).to_dict()}\n',
           md(c), '']
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', action='store_true')
    if not ap.parse_args().report:
        run()
    report()
