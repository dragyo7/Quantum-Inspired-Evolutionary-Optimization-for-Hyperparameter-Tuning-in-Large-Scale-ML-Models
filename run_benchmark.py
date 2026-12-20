"""Many-dataset comparison on two YAHPO Gym surrogate benchmarks (Pfisterer et al. 2022):

  lcbench        neural networks, 34 datasets,  partial training = fewer epochs
  rbv2_xgboost   XGBoost,        119 datasets,  partial training = fewer rows

    python run_benchmark.py --split test      # the reported comparison
    python run_benchmark.py --split dev       # datasets used for design choices only

Each dataset is in exactly one half (fixed random split). A surrogate predicts the validation accuracy
of a config on a dataset, so one run takes about a second instead of hours of training.
Writes results_benchmark/<split>.csv and <split>.md / .png
"""
import argparse
import json
import os
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare, wilcoxon

import hpo
import mfhpo
from analyze import holm, md

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results_benchmark')
CHECKPOINTS = [5, 10, 20, 35, 50]  # in full trainings
PRIMARY = 20  # fixed before looking at any test result: large models allow few full trainings
BENCH = {
    'lcbench': dict(instance='OpenML_task_id', fidelity='epoch', fid_range=(1, 52), target=1, scale=100,
                    cat=['OpenML_task_id'],
                    cont=['epoch', 'batch_size', 'learning_rate', 'momentum', 'weight_decay', 'num_layers',
                          'max_units', 'max_dropout']),
    'rbv2_xgboost': dict(instance='task_id', fidelity='trainsize', fid_range=(0.03, 1.0), target=0, scale=1,
                         cat=['task_id', 'booster', 'num.impute.selected.cpo'],
                         cont=['nrounds', 'eta', 'gamma', 'lambda', 'alpha', 'subsample', 'max_depth',
                               'min_child_weight', 'colsample_bytree', 'colsample_bylevel', 'rate_drop',
                               'skip_drop', 'trainsize', 'repl']),
}


@lru_cache(None)
def load(name):
    import onnxruntime as ort
    d = os.path.join(HERE, 'benchmarks', name)
    with open(f'{d}/config_space.json') as f:
        cs = json.load(f)
    with open(f'{d}/encoding.json') as f:
        enc = json.load(f)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(f'{d}/model.onnx', opt, providers=['CPUExecutionProvider'])
    b, space, instances = BENCH[name], {}, None
    for h in cs['hyperparameters']:
        if h['name'] == b['instance']:
            instances = sorted(h['choices'], key=int)
        elif h['name'] not in (b['fidelity'], 'repl'):
            if h['type'] == 'categorical':
                space[h['name']] = {'type': 'categorical', 'choices': sorted(h['choices'])}
            else:
                space[h['name']] = {'type': 'int' if h['type'] == 'uniform_int' else 'float',
                                    'range': (h['lower'], h['upper']), 'log': h['log']}
    active = {c['child']: c.get('values') or [c['value']] for c in cs['conditions']}
    return sess, enc, space, instances, active


def surrogate(name, instance):
    """evaluate(params or list of params, fraction) -> predicted validation accuracy in [0, 1]."""
    sess, enc, _, _, active = load(name)
    b = BENCH[name]
    inputs = [i.name for i in sess.get_inputs()]
    lo, hi = b['fid_range']

    def evaluate(params, frac):
        batch = params if isinstance(params, list) else [params]
        fid = max(lo, frac * hi)
        fid = round(fid) if name == 'lcbench' else fid
        cont, cat = [], []
        for p in batch:
            # parameters of an unused booster are passed as 0, as YAHPO Gym does
            p = {k: (0 if k in active and p['booster'] not in active[k] else v) for k, v in p.items()}
            p = {**p, b['instance']: instance, b['fidelity']: fid, 'repl': 10}
            cont.append([p[k] for k in b['cont']])
            cat.append([enc[k][p[k]] for k in b['cat']])
        y = sess.run(None, {inputs[0]: np.array(cat, np.int32), inputs[1]: np.array(cont, np.float32)})[0]
        y = y[:, b['target']] / b['scale']
        return y if isinstance(params, list) else float(y[0])
    return evaluate


def splits(split):
    out = []
    for name in BENCH:
        ids = load(name)[3]
        order = np.random.default_rng(0).permutation(len(ids))
        half = len(ids) // 2
        out += [(name, ids[i]) for i in (order[:half] if split == 'dev' else order[half:])]
    return out


class NotebookObjective:
    """Lets hpo.qieo_eda (the notebook's original QIEO) run on a benchmark, full trainings only."""

    def __init__(self, evaluate, budget):
        self.evaluate, self.budget, self.cache, self.trace, self.repeats = evaluate, budget, {}, [], 0

    def __call__(self, params):
        key = tuple(params.values())
        if key in self.cache:
            self.repeats += 1
            if self.repeats >= hpo.MAX_REPEATS:
                raise hpo.BudgetExhausted
            return self.cache[key]
        if len(self.trace) >= self.budget:
            raise hpo.BudgetExhausted
        self.repeats = 0
        self.cache[key] = s = self.evaluate(params, 1.0)
        self.trace.append((len(self.trace) + 1, max(s, self.trace[-1][1] if self.trace else -np.inf)))
        return s


# method -> (sampler, schedule, sampler options)
METHODS = {'notebook QIEO': None}
METHODS.update({f'{s}/{sch}': (s, sch, {}) for sch in ('full', 'hb') for s in mfhpo.SAMPLERS})


def run_instance(name, instance, methods, seeds):
    evaluate, space = surrogate(name, instance), load(name)[2]
    sp, rng = mfhpo.Space(space), np.random.default_rng(12345)
    ref = evaluate([sp.decode(x) for x in rng.random((20000, sp.dim))], 1.0)
    rows = []
    for m, spec in methods.items():
        for k in range(seeds):
            # seed depends on the dataset too: otherwise all datasets share the same starting configs and
            # one lucky start is counted once per dataset
            seed = zlib.crc32(f'{name}/{instance}/{k}'.encode())
            if spec is None:
                obj = NotebookObjective(evaluate, CHECKPOINTS[-1])
                try:
                    hpo.qieo_eda(obj, space, np.random.default_rng(seed))
                except hpo.BudgetExhausted:
                    pass
                trace = obj.trace
            else:
                trace = mfhpo.optimize(evaluate, space, spec[0], spec[1], CHECKPOINTS[-1], seed, **spec[2]).trace
            for c in CHECKPOINTS:
                done = [v for t, v in trace if t <= c + 1e-9]
                rows.append((name, instance, m, k, c, done[-1]))
    df = pd.DataFrame(rows, columns=['benchmark', 'dataset', 'method', 'seed', 'budget', 'score'])
    return df.assign(ref_max=ref.max(), ref_median=np.median(ref))


def add_regret(df):
    """0 = best score ever seen on that dataset, 1 = a typical (median) random config."""
    best = np.maximum(df.groupby(['benchmark', 'dataset']).score.transform('max'), df.ref_max)
    return df.assign(regret=(best - df.score) / (best - df.ref_median))


def run(split, methods, seeds, jobs):
    from run_benchmark import run_instance as job  # importable by worker processes, unlike __main__
    parts = Parallel(n_jobs=jobs)(delayed(job)(n, i, methods, seeds) for n, i in splits(split))
    return add_regret(pd.concat(parts, ignore_index=True))


PAIRS = [('qea/hb', m) for m in ('notebook QIEO', 'random/full', 'random/hb', 'tpe/full', 'tpe/hb', 'de/hb',
                                'qieo2/hb', 'pbil/hb', 'qea/full')] + [
    ('qea/full', 'notebook QIEO'), ('qea/full', 'pbil/full'), ('random/hb', 'random/full')]


def report(df, split):
    """Averages over seeds first, so every test has one value per DATASET."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    piv = df.groupby(['benchmark', 'dataset', 'budget', 'method']).regret.mean().unstack()
    methods = list(METHODS)
    out = [f'# Benchmark results: {split} datasets\n',
           f'{df.groupby("benchmark").dataset.nunique().to_dict()} datasets, {df.seed.nunique()} seeds. '
           'Values are normalised regret: 0 = best known score on that dataset, 1 = median random config. '
           'Lower is better. Budget is in full trainings.\n']
    t = pd.concat([piv.groupby('budget').mean().T.add_prefix('mean regret @'),
                   piv.xs(PRIMARY, level='budget').groupby('benchmark').mean().T.add_suffix(f' @{PRIMARY}')], axis=1)
    t[f'rank @{PRIMARY}'] = piv.xs(PRIMARY, level='budget').round(10).rank(axis=1).mean()
    t = t.loc[methods].sort_values(f'rank @{PRIMARY}')
    out += [md(t.round(4).reset_index(names='method')), '']
    rows, rng = [], np.random.default_rng(0)
    for b in (PRIMARY, CHECKPOINTS[-1]):
        p = piv.xs(b, level='budget')
        for x, y in PAIRS:
            d = (p[x] - p[y]).round(10)
            rows.append([b, f'{x} vs {y}', f'{d.mean():+.4f}',
                         '[{:+.4f}, {:+.4f}]'.format(*np.percentile(
                             rng.choice(d.to_numpy(), (10000, len(d))).mean(axis=1), [2.5, 97.5])),
                         f'{(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}',
                         1.0 if (d == 0).all() else wilcoxon(d, zero_method='zsplit').pvalue])
    c = pd.DataFrame(rows, columns=['budget', 'comparison', 'regret diff (neg = first better)', '95% CI', 'win/tie/loss', 'p'])
    c['p_holm'] = [f'{v:.2g}' for v in holm(c.p)]
    c['p'] = [f'{v:.2g}' for v in c.p]
    fr = friedmanchisquare(*[piv.xs(PRIMARY, level='budget')[m] for m in methods]).pvalue
    out += [f'Friedman test across datasets @{PRIMARY}: p = {fr:.2g}\n',
            'Paired Wilcoxon across datasets, Holm-corrected over this table:\n', md(c), '']
    with open(f'{OUT}/{split}.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print('\n'.join(out))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    show = ['notebook QIEO', 'random/full', 'tpe/full', 'random/hb', 'tpe/hb', 'de/hb', 'qea/hb']
    for ax, bench in zip(axes, BENCH):
        for m in show:
            ax.plot(CHECKPOINTS, piv.loc[bench][m].groupby('budget').mean(), marker='o', ms=4, label=m,
                    lw=3 if m == 'qea/hb' else 1.5, ls='-' if m.endswith('hb') else '--')
        ax.set(title=f'{bench} ({df[df.benchmark == bench].dataset.nunique()} datasets)', yscale='log',
               xlabel='budget (full trainings)', ylabel='mean normalised regret (lower is better)')
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{OUT}/{split}.png', dpi=200)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/{a.split}.csv'
    if not a.report_only:
        run(a.split, METHODS, a.seeds, a.jobs).to_csv(path, index=False)
    report(pd.read_csv(path, dtype={'dataset': str}), a.split)
