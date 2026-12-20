"""Post-hoc check (added after seeing the test results): how much of qea/hb's win comes from its 64-level
grid, which includes the exact edges of every range, rather than from learning?

    python posthoc_grid.py      # needs results_benchmark/test.csv
"""
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

import mfhpo
import run_benchmark as b


class GridRandom(mfhpo.Random):
    """Random search on exactly the grid that qea and pbil use."""

    def ask(self):
        return self.rng.integers(0, 64, self.space.dim) / 63


def one(name, instance):
    mfhpo.SAMPLERS['random-grid'] = GridRandom
    return b.run_instance(name, instance, {'random-grid/hb': ('random-grid', 'hb', {})}, 10)


if __name__ == '__main__':
    from posthoc_grid import one as job  # importable by worker processes
    grid = pd.concat(Parallel(n_jobs=8)(delayed(job)(n, i) for n, i in b.splits('test')))
    test = pd.read_csv(f'{b.OUT}/test.csv', dtype={'dataset': str}).drop(columns='regret')
    d = b.add_regret(pd.concat([test, grid], ignore_index=True))
    piv = d.groupby(['benchmark', 'dataset', 'budget', 'method']).regret.mean().unstack()
    out = ['# Post-hoc: random search on the same 64-level grid as qea\n',
           b.md(piv.groupby('budget')[['random/hb', 'random-grid/hb', 'qea/hb', 'pbil/hb']].mean().round(4).reset_index()), '']
    for budget in (20, 50):
        q = piv.xs(budget, level='budget')
        x = q['qea/hb'] - q['random-grid/hb']
        out.append(f'- @{budget}: qea/hb vs random-grid/hb {x.mean():+.4f}, better on {(x < 0).sum()} of {len(x)} '
                   f'datasets, uncorrected p = {wilcoxon(x).pvalue:.2g}')
    open(f'{b.OUT}/posthoc_grid.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
