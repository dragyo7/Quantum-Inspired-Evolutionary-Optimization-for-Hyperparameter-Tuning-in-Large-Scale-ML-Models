"""Turn results/raw.csv + results/traces.csv into tables, tests and a figure.

    python analyze.py [results_dir]
Writes <dir>/summary.md and <dir>/anytime.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

METHODS = ['rs', 'qieo_eda', 'eda_logfix', 'qea', 'pbil', 'tpe']
# (a, b): does a differ from b?
PAIRS = [(m, 'rs') for m in METHODS[1:]] + [('qea', 'pbil'), ('eda_logfix', 'qieo_eda')]


def md(df):
    """DataFrame -> markdown table (avoids a tabulate dependency)."""
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(map(str, r)) + ' |' for r in df.itertuples(index=False)])


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order, n = np.argsort(p), len(p)
    adj = np.empty(n)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * (n - np.arange(n))))
    return adj


def compare(piv, pairs):
    rows = []
    for model in piv.index.unique('model'):
        for a, b in pairs:
            d = (piv.loc[model, a] - piv.loc[model, b]).round(10)  # drop float noise so ties are ties
            p = 1.0 if (d == 0).all() else wilcoxon(d, zero_method='zsplit').pvalue
            rows.append([model, f'{a} vs {b}', f'{d.mean():+.4f}',
                         f'{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}', p])
    df = pd.DataFrame(rows, columns=['model', 'comparison', 'mean_diff', 'win/tie/loss', 'p'])
    df['p_holm'] = holm(df.p).round(4)
    df['p'] = df.p.round(4)
    return df


def main(d='results'):
    raw, tr = pd.read_csv(f'{d}/raw.csv'), pd.read_csv(f'{d}/traces.csv')
    g = raw.groupby(['model', 'method'])
    fmt = lambda c: g[c].mean().map('{:.4f}'.format) + ' ± ' + g[c].std().map('{:.4f}'.format)
    tab = pd.DataFrame({'best_cv': fmt('best_cv'), 'test_acc': fmt('test_acc'),
                        'evals_used': g.n_evals.mean().round(1), 'cpu_s': g.cpu_s.mean().round(1),
                        'seeds': g.seed.nunique()}).reindex(METHODS, level='method').reset_index()
    out = ['## Mean ± std over seeds\n', md(tab), '']

    for col, title in [('best_cv', 'Best CV accuracy (what the optimizers maximise)'),
                       ('test_acc', 'Held-out test accuracy of the chosen configuration')]:
        piv = raw.pivot(index=['model', 'seed'], columns='method', values=col)[METHODS].dropna()
        ranks = piv.round(10).rank(axis=1, ascending=False).mean().round(2)
        out += [f'## {title}\n', 'Paired Wilcoxon signed-rank by seed; Holm-corrected over all rows of this table.\n',
                md(compare(piv, PAIRS)), '', 'Average rank (1 = best): '
                + ', '.join(f'{m} {r}' for m, r in ranks.sort_values().items()), '',
                'Friedman test over (model, seed) blocks: p = '
                f'{friedmanchisquare(*[piv[m].round(10) for m in METHODS]).pvalue:.4g}. Seeds share one dataset, '
                'so this does not generalise beyond it.', '']
    open(f'{d}/summary.md', 'w', encoding='utf-8').write('\n'.join(out))
    print('\n'.join(out))

    models = list(raw.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 3.8), squeeze=False)
    for ax, model in zip(axes[0], models):
        for m in METHODS:
            # a converged run keeps its last value up to the full budget
            c = (tr[(tr.model == model) & (tr.method == m)]
                 .pivot(index='eval', columns='seed', values='best_so_far')
                 .reindex(range(1, raw.budget.max() + 1)).ffill())
            mu, se = c.mean(axis=1), c.sem(axis=1)
            ax.plot(mu.index, mu, label=m)
            ax.fill_between(mu.index, mu - se, mu + se, alpha=0.15)
        ax.set(title=model, xlabel='evaluations', ylabel='best CV accuracy so far (mean ± s.e.)')
        ax.set_ylim(bottom=max(mu.iloc[-1] - 0.06, ax.get_ylim()[0]))  # hide the poor first evaluations
        ax.grid(alpha=0.3)
    axes[0][0].legend()
    plt.tight_layout()
    plt.savefig(f'{d}/anytime.png', dpi=200)


if __name__ == '__main__':
    main(*sys.argv[1:2])
