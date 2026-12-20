"""Benchmark numbers for the paper: only test datasets that never occur in the dev half, one value per distinct dataset.

    python paper_tables.py     # -> results_benchmark/paper_tables.md
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import run_benchmark as b
from analyze import holm, md
from check_overlap import lcbench_datasets

GRID = f'{b.OUT}/posthoc_grid.csv'
METHODS = ['random/full', 'tpe/full', 'notebook QIEO', 'random/hb', 'random-grid/hb', 'pbil/hb', 'qea/hb']


def real_ids(d):
    ids = lcbench_datasets()
    return [ids[i] if n == 'lcbench' else i for n, i in zip(d.benchmark, d.dataset)]


def versus(p, pairs):
    """Negative difference = the first method has lower regret (better)."""
    rng, rows = np.random.default_rng(0), []
    for x, y in pairs:
        e = (p[x] - p[y]).to_numpy()
        lo, hi = np.percentile(rng.choice(e, (10000, len(e))).mean(1), [2.5, 97.5])
        rows.append((f'{x} vs {y}', f'{e.mean():+.3f}', f'[{lo:+.3f}, {hi:+.3f}]',
                     f'{(e < 0).sum()}/{(e == 0).sum()}/{(e > 0).sum()}', wilcoxon(e).pvalue if e.any() else 1.0))
    return pd.DataFrame(rows, columns=['comparison', 'difference', '95% CI', 'win/tie/loss', 'p'])


if __name__ == '__main__':
    if not os.path.exists(GRID):
        from posthoc_grid import one
        pd.concat([one(n, i) for n, i in b.splits('test')]).to_csv(GRID, index=False)
    kw = dict(dtype={'dataset': str})
    d = b.add_regret(pd.concat([pd.read_csv(f'{b.OUT}/test.csv', **kw).drop(columns='regret'),
                                pd.read_csv(GRID, **kw)], ignore_index=True))
    dev = set(real_ids(pd.DataFrame([(n, str(i)) for n, i in b.splits('dev')], columns=['benchmark', 'dataset'])))
    d['real'] = real_ids(d)
    d = d[~d.real.isin(dev)]
    p = d.groupby(['real', 'budget', 'method']).regret.mean().unstack()
    n = len(p.xs(20, level='budget'))
    out = [f'# Paper tables: {n} distinct unseen datasets\n', 'Mean normalised regret (lower is better):\n',
           md(p.groupby('budget')[METHODS].mean().T.round(3).rename(columns=lambda c: f'@{c}').reset_index()), '']
    main = [('qea/hb', m) for m in ('random/full', 'random/hb', 'tpe/full', 'notebook QIEO', 'pbil/hb')] + [
        ('random/hb', 'random/full')]
    c = pd.concat([versus(p.xs(B, level='budget'), main).assign(budget=B) for B in (20, 50)])
    c['p_holm'] = [f'{v:.2g}' for v in holm(c.p)]
    c['p'] = [f'{v:.2g}' for v in c.p]
    out += ['Planned comparisons, Holm-corrected over this table:\n', md(c), '',
            '\nPost-hoc, uncorrected: the same search grid for random search\n']
    c = pd.concat([versus(p.xs(B, level='budget'), [('qea/hb', 'random-grid/hb'), ('pbil/hb', 'random-grid/hb'),
                                                     ('random-grid/hb', 'random/hb')]).assign(budget=B) for B in (20, 50)])
    out += [md(c.assign(p=[f'{v:.2g}' for v in c.p])), '\n\nPost-hoc, uncorrected: budget = 20 units of predicted training time\n']
    t = pd.read_csv(f'{b.OUT}/posthoc_views.csv', **kw)
    t = b.add_regret(t[(t['view'] == 'time') & (t.budget == 20)])
    t['real'] = real_ids(t)
    t = t[~t.real.isin(dev)]
    for name, g in t.groupby('benchmark'):
        q = g.groupby(['real', 'method']).regret.mean().unstack()
        c = versus(q, [('qea/hb', m) for m in ('random/full', 'tpe/full', 'random/hb', 'pbil/hb')])
        out += [f'\n{name}, {len(q)} datasets. Regret: ' + ', '.join(f'{m} {v:.3f}' for m, v in q.mean().sort_values().items()) + '\n',
                md(c.assign(p=[f'{v:.2g}' for v in c.p]))]
    open(f'{b.OUT}/paper_tables.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
