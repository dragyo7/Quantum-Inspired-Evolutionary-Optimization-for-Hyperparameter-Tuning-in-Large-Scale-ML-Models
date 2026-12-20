"""Two post-hoc checks on the 77 test datasets (exploratory: those datasets had already been used).

  time      budget = predicted training TIME instead of share of training, where 1 unit is the median time
            of a random full training on that dataset
  held-out  LCBench only: balanced accuracy on the TEST split for the config chosen after 20 full trainings

    python posthoc_views.py
"""
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

import hpo
import mfhpo
import run_benchmark as b
from posthoc_grid import GridRandom

TIME_INDEX = {'lcbench': 0, 'rbv2_xgboost': 6}
TEST_BAC = 5  # lcbench only
UNITS = [5, 10, 20]
METHODS = {'random/full': ('random', 'full'), 'tpe/full': ('tpe', 'full'), 'random/hb': ('random', 'hb'),
           'random-grid/hb': ('random-grid', 'hb'), 'qea/hb': ('qea', 'hb'), 'pbil/hb': ('pbil', 'hb'),
           'notebook QIEO': None}


def output(name, instance, params, frac, index):
    """Any raw output of the surrogate, not just the validation accuracy."""
    keep, b.BENCH[name]['target'] = b.BENCH[name]['target'], index
    try:
        return np.asarray(b.surrogate(name, instance)(params, frac)) * b.BENCH[name]['scale']
    finally:
        b.BENCH[name]['target'] = keep


def one(name, instance, seeds=10):
    mfhpo.SAMPLERS['random-grid'] = GridRandom
    space, ev = b.load(name)[2], b.surrogate(name, instance)
    sp, rng = mfhpo.Space(space), np.random.default_rng(12345)
    configs = [sp.decode(x) for x in rng.random((20000, sp.dim))]
    ref = ev(configs, 1.0)
    unit = max(float(np.median(output(name, instance, configs[:2000], 1.0, TIME_INDEX[name]))), 1e-6)
    rows = []
    for m, spec in METHODS.items():
        for k in range(seeds):
            seed = zlib.crc32(f'{name}/{instance}/{k}'.encode())
            clock, trace = [0.0], []

            def timed(p, frac):
                t = float(output(name, instance, p, frac, TIME_INDEX[name])) / unit
                clock[0] += max(t, 1e-4)  # a surrogate can predict a time below zero
                if clock[0] > UNITS[-1]:
                    raise hpo.BudgetExhausted if spec is None else mfhpo.Done
                s = ev(p, frac)
                if frac == 1.0:
                    trace.append((clock[0], s))
                return s
            if spec is None:
                try:
                    hpo.qieo_eda(b.NotebookObjective(timed, 300), space, np.random.default_rng(seed))
                except hpo.BudgetExhausted:
                    pass
            else:
                mfhpo.optimize(timed, space, *spec, 300, seed)
            for u in UNITS:  # nothing fully trained yet counts as a median random config
                s = max([v for t, v in trace if t <= u], default=float(np.median(ref)))
                rows.append((name, instance, m, k, 'time', u, s))
            if name == 'lcbench' and spec is not None:
                best = mfhpo.optimize(ev, space, *spec, 20, seed).best_params
                rows.append((name, instance, m, k, 'test_bac', 20, float(output(name, instance, best, 1.0, TEST_BAC))))
    return pd.DataFrame(rows, columns=['benchmark', 'dataset', 'method', 'seed', 'view', 'budget', 'score']
                        ).assign(ref_max=ref.max(), ref_median=np.median(ref))


def versus(piv, pairs, sign):
    for x, y in pairs:
        d = sign * (piv[x] - piv[y])  # positive = first is better
        yield (f'- {x} vs {y}: advantage {d.mean():+.4f} on average, negative = worse (median {d.median():+.4f}), better on {(d > 0).sum()} of '
               f'{len(d)} datasets, uncorrected p = {wilcoxon(d).pvalue:.2g}')


if __name__ == '__main__':
    from posthoc_views import one as job  # importable by worker processes
    d = pd.concat(Parallel(n_jobs=10)(delayed(job)(n, i) for n, i in b.splits('test')), ignore_index=True)
    d.to_csv(f'{b.OUT}/posthoc_views.csv', index=False)
    t = b.add_regret(d[d.view == 'time'])
    piv = t.groupby(['benchmark', 'dataset', 'budget', 'method']).regret.mean().unstack()
    table = piv.groupby('budget').mean().T.add_prefix('regret @')
    for n in b.BENCH:
        table[f'{n} @20'] = piv.xs(20, level='budget').loc[n].mean()
    out = ['# Post-hoc views (exploratory)\n', '## Budget in predicted training time\n',
           b.md(table.sort_values('regret @20').round(4).reset_index(names='method')), '']
    for u in UNITS:
        out += [f'\nAfter {u} time units:\n', *versus(piv.xs(u, level='budget'), [
            ('qea/hb', m) for m in ('random/full', 'tpe/full', 'random/hb', 'random-grid/hb', 'pbil/hb', 'notebook QIEO')]
            + [('random/hb', 'random/full')], -1)]
    h = d[d.view == 'test_bac'].groupby(['dataset', 'method']).score.mean().unstack()
    out += ['\n## LCBench: held-out balanced accuracy (0-1) after 20 full trainings\n',
            b.md(h.mean().sort_values(ascending=False).round(3).rename('test balanced accuracy').reset_index()), '',
            *versus(h, [('qea/hb', m) for m in ('random/full', 'tpe/full', 'random/hb', 'random-grid/hb', 'pbil/hb')], 1)]
    open(f'{b.OUT}/posthoc_views.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
