"""Is the rotation gate useless, or did we just give it a bad step size? Each update rule gets its own best step.

Rule fixed on 2026-12-16, before any run: each rule's step is the one with the lowest mean dev regret (average of budgets 20
and 50). The two winners meet once on the unseen test datasets. The gate counts as "no meaningful help" at a budget if the 95%
interval rules out a gain of 0.02 regret or more (about a quarter of what Hyperband gives at budget 20).

    python posthoc_step.py     # -> results_benchmark/posthoc_step.md
"""
import math

import pandas as pd

import run_benchmark as b
from analyze import md
from paper_tables import real_ids, versus

STEPS, MARGIN = (0.025, 0.05, 0.1, 0.2), 0.02  # steps in units of pi; 0.1 is the value used everywhere else
METHODS = {f'{rule} {s}': (sampler, 'hb', {'delta': s * math.pi})
           for rule, sampler in (('rotation', 'qea'), ('linear', 'pbil')) for s in STEPS}


def table(d):
    return d[d.budget.isin([20, 50])].groupby(['real', 'budget', 'method']).regret.mean().unstack()


if __name__ == '__main__':
    parts = {}
    for split in ('dev', 'test'):
        parts[split] = b.run(split, METHODS, 10, 8).assign(real=lambda d: real_ids(d))
        parts[split].to_csv(f'{b.OUT}/posthoc_step_{split}.csv', index=False)
    dev = table(parts['dev'])
    test = table(parts['test'][~parts['test'].real.isin(set(parts['dev'].real))])
    score = dev.groupby('budget').mean().mean()
    win = {rule: score[[m for m in METHODS if m.startswith(rule)]].idxmin() for rule in ('rotation', 'linear')}
    out = ['# Post-hoc: each update rule at its own best step size\n', 'Mean regret, dev half (used to choose):\n',
           md(dev.groupby('budget').mean().T.round(3).reset_index().rename(columns=str)), '',
           f'\nMean regret, {len(test.xs(20, level="budget"))} unseen test datasets:\n',
           md(test.groupby('budget').mean().T.round(3).reset_index().rename(columns=str)),
           f'\n\nChosen on dev: {win["rotation"]} and {win["linear"]}.\n']
    for budget in (20, 50):
        r = versus(test.xs(budget, level='budget'), [(win['rotation'], win['linear'])]).iloc[0]
        low = float(r['95% CI'].strip('[]').split(',')[0])
        out.append(f'- @{budget}: {r.comparison} {r.difference}, 95% CI {r["95% CI"]}, win/tie/loss {r["win/tie/loss"]}, '
                   f'uncorrected p = {r.p:.2g}. Gain of {MARGIN} or more ruled out: {"yes" if low > -MARGIN else "NO"}')
    open(f'{b.OUT}/posthoc_step.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))
