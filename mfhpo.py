"""Multi-fidelity hyperparameter optimization: how to PROPOSE configs x how to SPEND the budget.

The proposed method is qea + hb: Q-bit evolutionary search that spends budget with Hyperband.

Samplers (propose):  random, qea (Q-bits + rotation gate), pbil (same, linear update), qieo2, de (differential evolution), tpe (Optuna).
Schedules (spend):   full (every config trained fully) or hb (Hyperband, Li et al. 2018:
                     many configs on a small fraction of the training, the best third promoted).

`budget` is in units of one full training. A partial training at fraction f costs f, and a promoted
config pays again from scratch, so nothing is given away for free. Scores are maximised.
With `clock`, `budget` is seconds of real time instead, and a result that arrives late does not count.
"""
import math
from functools import partial
from typing import Callable

import numpy as np
from scipy.stats import rankdata

ETA = 3
FRACTIONS = [1 / 27, 1 / 9, 1 / 3, 1.0]  # share of a full training (epochs or training rows)


class Space:
    """hpo.SPACES-style dict <-> points in the unit cube (log-aware)."""

    def __init__(self, space: dict, levels: int | None = None):
        self.levels = levels  # e.g. 64: numbers snap to the grid qea and pbil use, range edges included
        self.space, self.names, self.dim = space, list(space), len(space)
        self.n_choices = np.array([len(i['choices']) if i['type'] == 'categorical' else 0 for i in space.values()])

    def decode(self, x) -> dict:
        out = {}
        for u, (name, info) in zip(x, self.space.items()):
            u = min(max(float(u), 0.0), 1.0)
            if info['type'] == 'categorical':
                c = info['choices']
                out[name] = c[min(int(u * len(c)), len(c) - 1)]
                continue
            if self.levels:
                u = min(int(u * self.levels + 1e-9), self.levels - 1) / (self.levels - 1)
            lo, hi = info['range']
            v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if info.get('log') else lo + u * (hi - lo)
            out[name] = int(min(max(round(v), lo), hi)) if info['type'] == 'int' else min(max(v, lo), hi)
        return out


class Random:
    def __init__(self, space: Space, rng):
        self.space, self.rng = space, rng

    def ask(self):
        return self.rng.random(self.space.dim)

    def tell(self, x, frac, score):
        pass

    def finish(self, x):
        """x will get no more training."""


class QEA(Random):
    """Q-bit individuals. After each first score, an individual that is worse than the best solution is
    moved toward it by the rotation gate (rotate=True) or by a linear step of equal size at P = 0.5."""
    BITS, POP, EPS = 6, 10, 0.02

    def __init__(self, space, rng, rotate=True, delta=0.1 * math.pi):
        super().__init__(space, rng)
        self.rotate, self.delta = rotate, delta
        self.prob = np.full((self.POP, space.dim * self.BITS), 0.5)
        self.turn, self.pending = 0, {}
        self.best = (0.0, -np.inf, None)  # fraction, score, bits

    def ask(self):
        i = self.turn % self.POP
        self.turn += 1
        bits = (self.rng.random(self.prob.shape[1]) < self.prob[i]).astype(int)
        x = bits.reshape(self.space.dim, -1) @ (2 ** np.arange(self.BITS)[::-1]) / (2 ** self.BITS - 1)
        self.pending[x.tobytes()] = [i, bits, False]
        return x

    def tell(self, x, frac, score):
        if x.tobytes() not in self.pending:  # random replacement of a duplicate
            return
        i, bits, moved = self.pending[x.tobytes()]
        if (frac, score) > self.best[:2]:
            self.best = (frac, score, bits)
        elif not moved:
            self.pending[x.tobytes()][2] = True
            p, target = self.prob[i], self.best[2]
            if self.rotate:
                th = np.arcsin(np.sqrt(p)) + np.where(target == 1, self.delta, -self.delta)
                new = np.sin(np.clip(th, 0, math.pi / 2)) ** 2
            else:
                new = p + math.sin(2 * self.delta) * (target - p)
            self.prob[i] = np.clip(np.where(bits != target, new, p), self.EPS, 1 - self.EPS)


class GuidedQEA(QEA):
    """QEA whose measurements are screened by a model. The Q-bits propose POOL candidates; extra trees, trained on every
    score so far with the share of training as an input, pick the one with the best optimistic prediction for a FULL
    training. They learn score RANKS, so a few terrible configs do not dominate (raw scores gave no gain on dev). One proposal in five skips the model. delta=0 freezes the Q-bits: the model-only control."""
    POOL, KAPPA = 64, 1.0

    def __init__(self, space, rng, **options):
        super().__init__(space, rng, **options)
        self.X, self.y, self.model = [], [], None

    def tell(self, x, frac, score):
        super().tell(x, frac, score)
        self.X.append([*x, frac])
        self.y.append(score)
        self.model = None  # refit only when needed

    def ask(self):
        if len(self.y) < 2 * self.space.dim or self.rng.random() < 0.2:
            return super().ask()
        if self.model is None:
            from sklearn.ensemble import ExtraTreesRegressor
            self.model = ExtraTreesRegressor(50, min_samples_leaf=2, random_state=int(self.rng.integers(2 ** 31))
                                             ).fit(self.X, rankdata(self.y))
        i = self.turn % self.POP
        self.turn += 1
        bits = (self.rng.random((self.POOL, self.prob.shape[1])) < self.prob[i]).astype(int)
        x = bits.reshape(self.POOL, self.space.dim, -1) @ (2 ** np.arange(self.BITS)[::-1]) / (2 ** self.BITS - 1)
        full = np.column_stack([x, np.ones(self.POOL)]).astype(np.float32)
        pred = np.array([t.predict(full, check_input=False) for t in self.model.estimators_])
        j = int(np.argmax(pred.mean(0) + self.KAPPA * pred.std(0)))
        self.pending[x[j].tobytes()] = [i, bits[j], False]
        return x[j]


class QIEO2(Random):
    """Alternative upgrade of the notebook's QIEO, kept as a comparison (it lost to qea on the dev datasets).
    Works in the unit cube (fixes the log-scale bug), samples around one elite at a time so parameter
    combinations survive, and keeps a share of uniform random proposals so it cannot collapse."""
    EXPLORE, TOP, WIDTH = 0.2, 0.1, 1.5

    def __init__(self, space, rng):
        super().__init__(space, rng)
        self.last = {}

    def tell(self, x, frac, score):
        self.last[x.tobytes()] = (frac, score, x)

    def elites(self, share, at_least):
        """Best configs: more training earned first, then higher score."""
        data = sorted(self.last.values(), key=lambda t: (-t[0], -t[1]))
        return np.array([t[2] for t in data[:max(at_least, math.ceil(share * len(data)))]])

    def ask(self):
        if len(self.last) < self.space.dim + 2 or self.rng.random() < self.EXPLORE:
            return super().ask()
        elite = self.elites(self.TOP, 3)
        w = np.arange(len(elite), 0, -1.0)
        x = elite[self.rng.choice(len(elite), p=w / w.sum())].copy()
        sd = np.maximum(self.WIDTH * elite.std(axis=0), 0.03)
        num = self.space.n_choices == 0
        x[num] += self.rng.normal(0, sd)[num]
        x = np.abs(x)                                  # reflect at 0 and 1
        x = np.clip(np.where(x > 1, 2 - x, x), 0, 1)
        flip = ~num & (self.rng.random(len(x)) < 0.1)  # categorical mutation
        x[flip] = self.rng.random(flip.sum())
        return x


class DE(QIEO2):
    """Differential evolution (rand/1/bin, F = CR = 0.5) on the best configs so far. With hb this is a
    simplified stand-in for DEHB (Awad et al. 2021), not the official implementation."""

    def ask(self):
        if len(self.last) < self.space.dim + 2:
            return Random.ask(self)
        pool = self.elites(0.3, 4)
        a, b, c, parent = pool[self.rng.choice(len(pool), 4, replace=False)]
        v = a + 0.5 * (b - c)
        v = np.where((v < 0) | (v > 1), self.rng.random(len(v)), v)
        cross = self.rng.random(len(v)) < 0.5
        cross[self.rng.integers(len(v))] = True
        return np.where(cross, v, parent)


class TPE(Random):
    """Optuna TPE; partially trained configs are reported as pruned trials (BOHB-like under hb)."""

    def __init__(self, space, rng):
        import optuna
        super().__init__(space, rng)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        D = optuna.distributions
        self.pruned = optuna.trial.TrialState.PRUNED
        # categoricals are searched by index, numbers in the unit cube (already log-scaled)
        self.dists = {n: D.CategoricalDistribution(list(range(k))) if k else D.FloatDistribution(0, 1)
                      for n, k in zip(space.names, space.n_choices.tolist())}
        self.study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(
            seed=int(rng.integers(2 ** 31))))
        self.trials = {}

    def ask(self):
        t = self.study.ask(self.dists)
        x = np.array([(t.params[n] + 0.5) / k if k else t.params[n]
                      for n, k in zip(self.space.names, self.space.n_choices)])
        self.trials[x.tobytes()] = [t, None]
        return x

    def tell(self, x, frac, score):
        if x.tobytes() in self.trials:
            t = self.trials[x.tobytes()]
            t[0].report(score, FRACTIONS.index(frac))
            t[1] = (frac, score)

    def finish(self, x):
        t, last = self.trials.pop(x.tobytes(), (None, None))
        if t is not None and last is not None:
            if last[0] == 1.0:
                self.study.tell(t, last[1])
            else:
                self.study.tell(t, state=self.pruned)


SAMPLERS = {
    'random': Random,
    'qea': QEA,
    'pbil': partial(QEA, rotate=False),
    'gqea': GuidedQEA,
    'gpbil': partial(GuidedQEA, rotate=False),  # gqea with the linear update
    'model': partial(GuidedQEA, delta=0.0),  # gqea without any Q-bit learning
    'qieo2': QIEO2,
    'de': DE,
    'tpe': TPE,
}


class Done(Exception):
    pass


class Runner:
    """Charges the budget and records the best FULLY trained config after every full training."""

    def __init__(self, evaluate: Callable, space: Space, sampler, budget: float, clock: Callable | None = None):
        self.clock, self.start = clock, clock() if clock else 0.0
        self.partial = (0.0, -np.inf, None)  # fraction, score, params: used only if nothing got fully trained
        self.evaluate, self.space, self.sampler, self.budget = evaluate, space, sampler, budget
        self.spent, self.best, self.best_params = 0.0, -np.inf, None
        self.trace, self.seen = [], set()  # trace: (budget spent, best full-training score)

    def propose(self):
        """A config not tried before; every sampler gets the same duplicate handling."""
        for i in range(20):
            x = self.sampler.ask() if i < 10 else self.sampler.rng.random(self.space.dim)
            key = tuple(self.space.decode(x).values())
            if key not in self.seen:
                self.seen.add(key)
                return x
            self.sampler.finish(x)
        raise Done  # the space is exhausted

    def train(self, x, frac):
        if self.spent + (0 if self.clock else frac) > self.budget + 1e-9:
            raise Done
        params = self.space.decode(x)
        score = float(self.evaluate(params, frac))
        self.spent = self.clock() - self.start if self.clock else self.spent + frac
        if self.clock and self.spent > self.budget:
            raise Done
        self.partial = max(self.partial, (frac, score, params), key=lambda t: t[:2])
        if frac == 1.0:
            if score > self.best:
                self.best, self.best_params = score, params
            self.trace.append((self.spent, self.best))
        self.sampler.tell(x, frac, score)
        return score

    def full(self):
        while True:
            x = self.propose()
            self.train(x, 1.0)
            self.sampler.finish(x)

    def hb(self):
        s_max = len(FRACTIONS) - 1
        while True:
            for s in range(s_max, -1, -1):
                xs = [self.propose() for _ in range(math.ceil((s_max + 1) / (s + 1) * ETA ** s))]
                for frac in FRACTIONS[s_max - s:]:
                    scores = [self.train(x, frac) for x in xs]
                    keep = len(xs) // ETA if frac < 1.0 else 0
                    order = np.argsort(scores)[::-1]
                    for j in order[keep:]:
                        self.sampler.finish(xs[j])
                    xs = [xs[j] for j in order[:keep]]


def optimize(evaluate: Callable, space: dict, sampler: str = 'qea', schedule: str = 'hb',
             budget: float = 50, seed: int = 0, clock: Callable | None = None, levels: int | None = None,
             **options) -> Runner:
    """Maximise evaluate(params, fraction). Returns the Runner (best, best_params, trace)."""
    sp, rng = Space(space, levels), np.random.default_rng(seed)
    r = Runner(evaluate, sp, SAMPLERS[sampler](sp, rng, **options), budget, clock)
    try:
        getattr(r, schedule)()
    except Done:
        pass
    return r
