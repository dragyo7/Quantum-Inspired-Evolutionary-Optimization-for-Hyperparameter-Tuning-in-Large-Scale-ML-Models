"""Run: pytest test_mfhpo.py -q"""
import numpy as np
import pytest

import mfhpo

SPACE = {'a': {'type': 'float', 'range': (1e-4, 1), 'log': True}, 'b': {'type': 'int', 'range': (1, 50)},
         'c': {'type': 'categorical', 'choices': ['x', 'y', 'z']}}


def toy(p, frac):  # best at a=0.01, b=30, c='y'; partial training is a noisy-but-useful hint
    s = -abs(np.log10(p['a']) + 2) - abs(p['b'] - 30) / 25 - (p['c'] != 'y')
    return s - 0.3 * (1 - frac) * np.sin(p['b'])


@pytest.mark.parametrize('sampler', list(mfhpo.SAMPLERS))
@pytest.mark.parametrize('schedule', ['full', 'hb'])
def test_budget_reproducibility_and_trace(sampler, schedule):
    calls = []

    def f(p, frac):
        calls.append(frac)
        assert 1e-4 <= p['a'] <= 1 and 1 <= p['b'] <= 50 and p['c'] in 'xyz'
        return toy(p, frac)
    r = mfhpo.optimize(f, SPACE, sampler, schedule, budget=20, seed=1)
    assert 18 < sum(calls) <= 20 + 1e-9 and abs(sum(calls) - r.spent) < 1e-9
    best = [v for _, v in r.trace]
    assert best == sorted(best) and r.best == toy(r.best_params, 1.0)  # only full trainings count
    assert mfhpo.optimize(toy, SPACE, sampler, schedule, budget=20, seed=1).trace == r.trace


def test_exhausted_space_stops():
    r = mfhpo.optimize(lambda p, f: p['d'], {'d': {'type': 'int', 'range': (1, 3)}}, 'qieo2', 'full', 50)
    assert r.best == 3 and r.spent <= 3


def test_hyperband_bracket_costs_and_promotes_the_best():
    seen = []
    r = mfhpo.optimize(lambda p, f: seen.append((f, p['a'])) or p['a'], SPACE, 'random', 'hb', budget=4)
    by = {f: [a for g, a in seen if g == f] for f in mfhpo.FRACTIONS}
    assert [len(by[f]) for f in mfhpo.FRACTIONS] == [27, 9, 3, 1] and abs(r.spent - 4) < 1e-9
    assert by[1.0] == [max(by[mfhpo.FRACTIONS[0]])]


def test_qieo2_beats_random_on_toy_problem():
    score = {s: np.mean([mfhpo.optimize(toy, SPACE, s, 'full', 40, k).best for k in range(15)])
             for s in ('random', 'qieo2')}
    assert score['qieo2'] > score['random']


def test_time_budget_ignores_late_results_and_falls_back_to_partial():
    now = [0.0]

    def f(p, frac):
        now[0] += 10 * frac + 1
        return p['a']
    r = mfhpo.optimize(f, SPACE, 'random', 'full', budget=35, clock=lambda: now[0])
    assert len(r.trace) == 3 and all(t <= 35 for t, _ in r.trace)  # the 4th ends at 44 s: too late
    now[0] = 0.0
    r = mfhpo.optimize(f, SPACE, 'random', 'hb', budget=20, clock=lambda: now[0])
    assert r.best_params is None and r.partial[0] == 1 / 27 and r.partial[2]


def test_levels_is_a_shared_grid_that_leaves_qea_unchanged():
    plain, grid = mfhpo.Space(SPACE), mfhpo.Space(SPACE, 64)
    for k in range(64):
        assert plain.decode([k / 63, 0.5, 0.5]) == grid.decode([k / 63, 0.5, 0.5])
    u = np.random.default_rng(0).random(5000)
    assert len({grid.decode([v, 0, 0])['a'] for v in u}) == 64


def test_tune_handles_text_missing_values_and_bools(tmp_path):
    import pandas as pd
    import tune
    r, n = np.random.default_rng(0), 300
    a, b = r.normal(size=n), r.normal(size=n)
    c = r.choice(['red', 'blue', None], n)
    b[::9] = np.nan
    pd.DataFrame({'a': a, 'b': b, 'c': c, 'd': a > 1, 'label': np.where(a + (c == 'red') > 0.3, 'yes', 'no')}
                 ).to_csv(tmp_path / 'm.csv', index=False)
    X, y = tune.load_data(str(tmp_path / 'm.csv'), 'label')
    assert X.shape == (n, 4)
    assert tune.tune(X, y, 'svm', 'qieo2', 'hb', 4, 0)['test_acc'] > 0.85


def test_tune_treats_infinity_as_missing_and_rejects_one_class(tmp_path):
    import pandas as pd
    import tune
    df = pd.DataFrame({'a': [np.inf, -np.inf] + [1.0] * 18, 'label': ['x', 'y'] * 10})
    df.to_csv(tmp_path / 'inf.csv', index=False)
    X, _ = tune.load_data(str(tmp_path / 'inf.csv'), 'label')
    assert X.a.isna().sum() == 2 and np.isfinite(X.a.dropna()).all()
    df.assign(label='x').to_csv(tmp_path / 'one.csv', index=False)
    with pytest.raises(SystemExit, match='one class'):
        tune.load_data(str(tmp_path / 'one.csv'), 'label')


def test_tune_by_time_continues_xgboost_training(monkeypatch):
    import pandas as pd
    import hpo
    import tune
    from xgboost import XGBClassifier
    fits = []

    class Cpu(XGBClassifier):
        def fit(self, X, y, xgb_model=None, **kw):
            super().fit(X, y, xgb_model=xgb_model, **kw)
            fits.append((self.n_estimators, xgb_model is not None, self.get_booster().num_boosted_rounds()))
            return self
    monkeypatch.setitem(hpo.MODELS, 'xgboost', lambda **kw: Cpu(n_jobs=2, **kw))
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 4)))
    row = tune.tune(X, (X[0] > 0).to_numpy().astype(int), 'xgboost', 'qea', 'hb', 20, 0, minutes=0.2)
    assert row['test_acc'] > 0.85 and row['n_full'] >= 1
    continued = [f for f in fits if f[1]]
    assert continued and all(total > added for added, _, total in continued)  # trees are added, not redone
