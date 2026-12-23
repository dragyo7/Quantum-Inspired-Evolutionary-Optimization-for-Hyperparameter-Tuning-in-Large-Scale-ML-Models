"""Does the rotation gate pay off in long runs? Same comparison as the benchmark, continued to 200 full trainings.

Rule fixed on 2026-12-23, before any run: the gate "helps in long runs" only if the 95% interval of gate minus linear at 200
trainings lies entirely below 0. Both rules use their dev choice, 0.1 pi (posthoc_step.py). 100 trainings is reported too.
Also counts how committed the bits are, i.e. how many have a probability within 0.05 of 0 or 1.

    python posthoc_long.py     # about 3 minutes -> results_benchmark/posthoc_long.md and .csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import mfhpo
import run_benchmark as b
from analyze import md
from paper_tables import real_ids, versus

METHODS = {'gate': ('qea', 'hb', {}), 'linear': ('pbil', 'hb', {})}
BUDGETS = [20, 50, 100, 200]


def one(name, instance):
    b.CHECKPOINTS = BUDGETS  # set here because each worker process has its own copy
    evaluate, space, rows = b.surrogate(name, instance), b.load(name)[2], []
    for m, (sampler, schedule, options) in METHODS.items():
        for budget in BUDGETS:
            for seed in range(3):
                s = mfhpo.optimize(evaluate, space, sampler, schedule, budget, seed, **options).sampler
                rows.append((name, instance, budget, m, s.turn / s.POP, (np.minimum(s.prob, 1 - s.prob) < 0.05).mean()))
    return b.run_instance(name, instance, METHODS, 10), pd.DataFrame(
        rows, columns=['benchmark', 'dataset', 'budget', 'method', 'measurements', 'committed'])


if __name__ == '__main__':
    from posthoc_long import one as job  # importable by worker processes, unlike __main__
    dev = set(real_ids(pd.DataFrame(b.splits('dev'), columns=['benchmark', 'dataset'])))
    test = pd.DataFrame(b.splits('test'), columns=['benchmark', 'dataset'])
    test = test[~pd.Series(real_ids(test), index=test.index).isin(dev)]
    regret, bits = zip(*Parallel(n_jobs=8)(delayed(job)(n, i) for n, i in test.itertuples(index=False)))
    d, bits = b.add_regret(pd.concat(regret, ignore_index=True)), pd.concat(bits)
    d['real'] = real_ids(d)
    d.to_csv(f'{b.OUT}/posthoc_long.csv', index=False)
    p = d.groupby(['real', 'budget', 'method']).regret.mean().unstack()
    c = pd.concat([versus(p.xs(k, level='budget'), [('gate', 'linear')]).assign(budget=k) for k in BUDGETS])
    t = bits.groupby(['budget', 'method'])[['measurements', 'committed']].mean().unstack()
    out = [f'# Post-hoc: gate against linear rule in long runs, {d.real.nunique()} unseen datasets, 10 seeds\n',
           'Mean regret:\n', md(p.groupby('budget').mean().round(4).reset_index().rename(columns=str)), '',
           '\nDifference (positive = the gate is worse), uncorrected p:\n', md(c.assign(p=[f'{v:.2g}' for v in c.p])), '',
           '\nPer individual: times measured, and share of its bits with a probability within 0.05 of 0 or 1 (3 seeds):\n',
           md(pd.DataFrame({'budget': t.index, 'measured': t['measurements']['gate'].round(1).to_numpy(),
                            'committed, gate': t['committed']['gate'].round(2).to_numpy(),
                            'committed, linear': t['committed']['linear'].round(2).to_numpy()}))]
    open(f'{b.OUT}/posthoc_long.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
