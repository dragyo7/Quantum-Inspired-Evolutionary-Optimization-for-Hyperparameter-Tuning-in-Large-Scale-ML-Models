"""Do the main study's results survive removing test datasets that also occur in the dev half?

LCBench names its datasets by OpenML task id and rbv2_xgboost by dataset id, so the overlap is not visible in the
files. The mapping below was read from the OpenML API on 2026-12-16 and is cached in benchmarks/.

    python check_overlap.py
"""
import json
import os
import urllib.request

import pandas as pd
from scipy.stats import wilcoxon

import run_benchmark as b

CACHE = 'benchmarks/lcbench_task_to_dataset.json'


def lcbench_datasets() -> dict:
    if not os.path.exists(CACHE):
        out = {}
        for _, t in [x for s in ('dev', 'test') for x in b.splits(s) if x[0] == 'lcbench']:
            req = urllib.request.Request(f'https://www.openml.org/api/v1/json/task/{t}', headers={'User-Agent': 'python'})
            inputs = json.load(urllib.request.urlopen(req, timeout=60))['task']['input']
            out[str(t)] = str(next(i for i in inputs if i['name'] == 'source_data')['data_set']['data_set_id'])
        json.dump(out, open(CACHE, 'w'), indent=1)
    return json.load(open(CACHE))


if __name__ == '__main__':
    ids = lcbench_datasets()
    real = lambda n, i: ids[str(i)] if n == 'lcbench' else str(i)
    dev, test = ([real(*x) for x in b.splits(s)] for s in ('dev', 'test'))
    out = ['# Overlap check\n', f'- Benchmark entries: {len(dev) + len(test)}; distinct datasets: {len(set(dev + test))}',
           f'- Test entries: {len(test)}; distinct: {len(set(test))}; entries whose dataset is also in dev: '
           f'{sum(t in set(dev) for t in test)}', '']
    d = pd.read_csv(f'{b.OUT}/test.csv', dtype={'dataset': str})
    d['real'] = [real(n, i) for n, i in zip(d.benchmark, d.dataset)]
    clean = d[~d.real.isin(dev)]
    for budget in (20, 50):
        # one value per distinct dataset
        p = clean[clean.budget == budget].groupby(['real', 'method']).regret.mean().unstack()
        out.append(f'\nBudget {budget}, {len(p)} distinct datasets never seen in dev. Regret: ' + ', '.join(
            f'{m} {p[m].mean():.3f}' for m in ('pbil/hb', 'qea/hb', 'random/hb', 'tpe/full', 'notebook QIEO', 'random/full')) + '\n')
        for m in ('random/full', 'random/hb', 'tpe/full', 'notebook QIEO', 'pbil/hb'):
            x = p['qea/hb'] - p[m]
            out.append(f'- qea/hb vs {m}: {x.mean():+.4f}, better on {(x < 0).sum()} of {len(x)}, '
                       f'uncorrected p = {wilcoxon(x).pvalue:.2g}')
    open(f'{b.OUT}/overlap.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
