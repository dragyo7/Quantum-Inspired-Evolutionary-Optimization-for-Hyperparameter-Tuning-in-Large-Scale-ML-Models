"""Official DEHB (Awad et al. 2021, package `dehb`) on the run_study.py datasets: same splits, model, grid and time limit.

    python run_dehb.py [folder with dehb and its dependencies, default .dehb_pkgs]     # resumable

Kept out of requirements.txt because dehb needs a newer dask than many setups have. Install it in its own folder:
    pip install --target <folder> dehb==0.1.2
"""
import os
import sys
from itertools import combinations
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import mfhpo
import run_study as study
from analyze import md

RAW = f'{study.OUT}/dehb_raw.csv'


def optimize(evaluate, space, sampler, schedule, budget, seed, clock=None, levels=None):
    """Stands in for mfhpo.optimize: DEHB proposes configs and fidelities, the Runner keeps the same time rules."""
    from dehb import DEHB
    sp = mfhpo.Space(space, levels)
    r = mfhpo.Runner(evaluate, sp, mfhpo.Random(sp, np.random.default_rng(seed)), budget, clock)
    opt = DEHB(f=lambda *a, **k: None, dimensions=sp.dim, configspace=False, min_fidelity=mfhpo.FRACTIONS[0],
               max_fidelity=1.0, eta=mfhpo.ETA, seed=seed, n_workers=1, output_path=tempfile.mkdtemp())
    try:
        while True:
            job = opt.ask()
            x = np.asarray(job['config'])
            frac = min(mfhpo.FRACTIONS, key=lambda f: abs(np.log(f / job['fidelity'])))
            r.seen.add(tuple(sp.decode(x).values()))
            score = r.train(x, frac)
            opt.tell(job, {'fitness': -score, 'cost': frac})  # DEHB minimises
    except mfhpo.Done:
        return r


def compare(d):
    """Accuracy points, mean over datasets, with 95% bootstrap intervals over datasets; and mean ranks of all methods."""
    p, rows = d.pivot_table(index='data', columns='method', values='test_acc'), []
    for a, m in [('qea/hb', m) for m in ('pbil/hb', 'random/hb', 'tpe/full', 'dehb/hb')] + [('pbil/hb', 'random/hb')]:
        x = 100 * (p[a] - p[m]).to_numpy()
        lo, hi = np.percentile(np.random.default_rng(0).choice(x, (100000, len(x))).mean(1), [2.5, 97.5])
        rows.append((f'{a} vs {m}', f'{x.mean():+.3f}', f'[{lo:+.3f}, {hi:+.3f}]', f'{(x > 0).sum()}/{(x < 0).sum()}',
                     f'{wilcoxon(x).pvalue:.2g}'))
    t = pd.DataFrame(rows, columns=['comparison', 'difference', '95% CI', 'win/loss', 'uncorrected p'])
    return [md(t), '', f'Mean rank (1 = best): {p.rank(axis=1, ascending=False).mean().round(2).sort_values().to_dict()}\n']


def report():
    d = pd.concat([pd.read_csv(f'{study.OUT}/raw.csv'), pd.read_csv(RAW)])
    keep = d[d.method == 'dehb/hb'].set_index(['data', 'seed']).index
    d = d[d.set_index(['data', 'seed']).index.isin(keep)]
    p = d.pivot_table(index='data', columns='method', values='test_acc')
    out = [f'# Official DEHB: {len(p)} datasets\n', md(p.round(4).reset_index()), '']
    for m in ('qea/hb', 'gpbil/hb', 'random/hb'):
        x = (p[m] - p['dehb/hb']).dropna()
        out.append(f'- {m} vs DEHB: {100 * x.mean():+.2f} points on average, better on {(x > 0).sum()} of {len(x)}, '
                   f'uncorrected p = {wilcoxon(x).pvalue:.2g}')
    out += ['\n## All methods, all seeds\n', *compare(d), '\n## Without poker hand\n', *compare(d[d.data != 'poker_hand'])]
    p = d.pivot_table(index='data', columns='method', values='test_acc')
    pairs = sorted((wilcoxon(p[a] - p[b]).pvalue, a, b) for a, b in combinations(p.columns, 2))
    out.append(f'\nAll {len(pairs)} pairs of methods: smallest uncorrected p = {pairs[0][0]:.3f} ({pairs[0][1]} vs {pairs[0][2]}), '
               f'Holm-corrected {min(1, len(pairs) * pairs[0][0]):.2f}\n')
    none = d[d.n_full == 0]
    out.append(f'\nRuns that finished no full training (their result is the best partly trained config): {len(none)}, '
               f'by seed {none.seed.value_counts().to_dict()}\n')
    # run.log: from 11:09 to about 15:30 on 2026-12-20 the machine was slow
    slow = (d.seed == 1) | ((d.seed == 2) & (d.data == 'hls4ml_jets'))
    s = d[slow & ~((d.seed == 2) & d.method.isin(['random/full', 'tpe/full'])) & (d.method != 'dehb/hb')]  # runs inside that period
    r = d[d.method != 'dehb/hb']
    usual = r.drop(s.index).groupby(['data', 'method']).n_configs.median()
    few = r.n_configs.to_numpy() <= 0.5 * usual.loc[list(zip(r.data, r.method))].to_numpy()
    out.append(f'\nRuns that tried at most half the usual number of configs: {few[r.index.isin(s.index)].sum()} of {len(s)} in the slow '
               f'period, {few[~r.index.isin(s.index)].sum()} of {len(r) - len(s)} outside it\n')
    out += ['\n## Without the disturbed block (seed 1, and seed 2 of hls4ml_jets)\n', *compare(d[~slow])]
    open(f'{study.OUT}/dehb.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '.dehb_pkgs'))
    from loguru import logger
    logger.remove()
    mfhpo.optimize = optimize
    done = set()
    if os.path.exists(RAW):
        done = set(pd.read_csv(RAW)[['data', 'seed']].itertuples(index=False, name=None))
    for seed in range(study.SEEDS):
        for i, (name, _, minutes, _) in study.DATASETS.items():
            if (name, seed) in done:
                continue
            X, y = study.load(i)
            row = {'data': name, **study.tune.tune(X, y, 'xgboost', 'dehb', 'hb', 20, seed, minutes)}
            pd.DataFrame([row]).to_csv(RAW, mode='a', index=False, header=not os.path.exists(RAW))
            print({k: v for k, v in row.items() if k != 'best_params'}, flush=True)
    report()
