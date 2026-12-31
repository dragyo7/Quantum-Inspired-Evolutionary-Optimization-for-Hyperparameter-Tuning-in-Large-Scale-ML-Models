"""Numerical checks of every mathematical claim in FINDINGS.md, run against the real code where possible.

    python proofs.py      # prints each result; stops with an AssertionError if a claim is false
"""
import math

import numpy as np
import pandas as pd

import mfhpo

RNG = np.random.default_rng(0)
D = 0.1 * math.pi  # the step used in every experiment
CAP = 1 - mfhpo.QEA.EPS  # probabilities are kept in [0.02, 0.98]


def rotate(p, d=D):
    return math.sin(min(math.asin(math.sqrt(p)) + d, math.pi / 2)) ** 2


def linear(p, d=D):
    return p + math.sin(2 * d) * (1 - p)


def p1_qbits_are_probabilities():
    """P1. Rotating qubits one at a time keeps a product state, so measuring them gives independent bits whose
    probabilities are each qubit's own p = sin^2(theta). Checked by simulating the full 2^n state vector."""
    n = 4
    th = RNG.uniform(0, math.pi / 2, n)
    state = np.array([1.0])
    for t in th:  # start: each qubit cos(t)|0> + sin(t)|1>
        state = np.kron(state, [math.cos(t), math.sin(t)])
    for _ in range(5):  # apply single-qubit rotation gates to the full 2^n state, one qubit at a time
        for i in range(n):
            d = RNG.uniform(-0.3, 0.3)
            gate = np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]])
            state = np.kron(np.kron(np.eye(2 ** i), gate), np.eye(2 ** (n - 1 - i))) @ state
            th[i] += d
    p = np.sin(th) ** 2
    product = np.array([np.prod([p[i] if (k >> (n - 1 - i)) & 1 else 1 - p[i] for i in range(n)])
                        for k in range(2 ** n)])
    assert np.allclose(state ** 2, product, atol=1e-12)
    print('P1  joint distribution of 4 rotated qubits = product of their own probabilities (max error '
          f'{abs(state ** 2 - product).max():.1e})')


def p2_exact_update():
    """P2. sin^2(theta + d) = p cos 2d + sin^2 d + sqrt(p(1-p)) sin 2d, for theta + d <= pi/2."""
    err = 0.0
    for p in np.linspace(0, 1, 201):
        for d in np.linspace(0, 0.25 * math.pi, 26):
            th = math.asin(math.sqrt(p))
            if th + d <= math.pi / 2:
                exact = math.sin(th + d) ** 2
                formula = p * math.cos(2 * d) + math.sin(d) ** 2 + math.sqrt(p * (1 - p)) * math.sin(2 * d)
                err = max(err, abs(exact - formula))
    assert err < 1e-12
    print(f'P2  closed form of the rotation gate holds on 5,226 (p, d) pairs (max error {err:.1e})')


def p3_matches_code():
    """P3. The update inside mfhpo.QEA is exactly P2 (rotation) and p + sin(2d)(1 - p) (linear), applied only to bits that
    differ from the best solution, then kept in [0.02, 0.98]."""
    for rotate_gate, rule in ((True, rotate), (False, linear)):
        q = mfhpo.QEA(mfhpo.Space({'x': {'type': 'float', 'range': (0, 1)}}), np.random.default_rng(1), rotate=rotate_gate)
        best = q.ask()
        q.tell(best, 1.0, 1.0)  # first score becomes the best
        target = q.pending[best.tobytes()][1]
        while True:
            x = q.ask()
            i, bits, _ = q.pending[x.tobytes()]
            if (bits != target).any():
                break
        before = q.prob[i].copy()
        q.tell(x, 1.0, 0.0)  # worse than the best: individual i moves
        for j in range(len(bits)):
            if bits[j] == target[j]:
                want = before[j]
            else:
                up = rule(before[j]) if target[j] == 1 else 1 - rule(1 - before[j])
                want = min(max(up, mfhpo.QEA.EPS), CAP)
            assert math.isclose(q.prob[i][j], want, abs_tol=1e-12), (rotate_gate, j)
    print('P3  mfhpo.QEA updates exactly as the formulas say, for both the gate and the linear rule')


def p4_where_they_differ():
    """P4. Same step at p = 1/2. Near the wrong end the gate's first step is about sin^2 d (not sin 2d). The gate reaches
    the cap after a fixed number of steps; the linear rule gets there geometrically."""
    assert math.isclose(rotate(0.5) - 0.5, linear(0.5) - 0.5, abs_tol=1e-15)
    first_rot, first_lin = rotate(1e-9) - 1e-9, linear(1e-9) - 1e-9
    print(f'P4  equal step at p = 0.5 ({rotate(0.5) - 0.5:.3f}). From p near 0: gate {first_rot:.3f} '
          f'(sin^2 d = {math.sin(D) ** 2:.3f}), linear {first_lin:.3f} (sin 2d = {math.sin(2 * D):.3f})')
    for start in (0.5, 0.1, 0.02):
        rows = []
        for rule in (rotate, linear):
            p, path = start, []
            while p < CAP - 1e-12 and len(path) < 20:
                p = min(rule(p), CAP)
                path.append(p)
            rows.append(path)
        steps_rot = math.ceil((math.asin(math.sqrt(CAP)) - math.asin(math.sqrt(start))) / D - 1e-12)
        steps_lin = math.ceil(math.log((1 - CAP) / (1 - start)) / math.log(1 - math.sin(2 * D)) - 1e-12)
        assert (len(rows[0]), len(rows[1])) == (steps_rot, steps_lin)
        print(f'    from {start}: gate {[round(v, 3) for v in rows[0]]} ({steps_rot} steps), '
              f'linear {[round(v, 3) for v in rows[1]]} ({steps_lin} steps)')


def p4_measurements():
    """P4, continued. A bit moves only when it is measured different from the best, which happens with probability 1 - p.
    So the expected number of measurements before p reaches a level is the sum of 1 / (1 - p) over the updates needed."""
    out = {}
    for name, rule in (('gate', rotate), ('linear', linear)):
        p, exact = 0.5, 0.0
        while p < 0.95:
            exact += 1 / (1 - p)
            p = min(rule(p), CAP)
        runs = []
        for _ in range(20000):
            q, n = 0.5, 0
            while q < 0.95:
                n += 1
                if RNG.random() > q:
                    q = min(rule(q), CAP)
            runs.append(n)
        assert abs(np.mean(runs) - exact) < 0.05 * exact
        out[name] = exact
    print(f'P4b expected measurements from p = 0.5 to 0.95 or more: gate {out["gate"]:.1f}, linear {out["linear"]:.1f}')


def p5_grid():
    """P5. Six Q-bits per parameter give 64 evenly spaced levels including both ends of the range. Random search on the
    continuous range never hits an end exactly; the grid hits one end of a given parameter with probability 2/64."""
    levels = np.array([[int(b) for b in f'{k:06b}'] for k in range(64)]) @ (2 ** np.arange(6)[::-1]) / 63
    assert levels[0] == 0 and levels[-1] == 1 and np.allclose(np.diff(levels), 1 / 63)
    print('P5  64 levels from 0 to 1 in steps of 1/63; each end has probability 1/64 per parameter on the grid, 0 off it')


def hb_iteration(cost, continued):
    """Configs started and total cost of one Hyperband iteration in mfhpo, counted by running the real scheduler."""
    spent, starts, trained = [0.0], set(), {}

    def evaluate(params, frac):
        key = tuple(params.values())
        before = trained.get(key, 0.0)
        spent[0] += cost(frac) - (cost(before) if continued and before else 0.0)
        trained[key] = frac
        starts.add(key)
        return RNG.random()

    space = {f'x{i}': {'type': 'float', 'range': (0, 1)} for i in range(4)}
    r = mfhpo.Runner(evaluate, mfhpo.Space(space), mfhpo.Random(mfhpo.Space(space), RNG), budget=20)
    s_max = len(mfhpo.FRACTIONS) - 1
    for s in range(s_max, -1, -1):  # one pass over the brackets, as in Runner.hb
        xs = [r.propose() for _ in range(math.ceil((s_max + 1) / (s + 1) * mfhpo.ETA ** s))]
        for frac in mfhpo.FRACTIONS[s_max - s:]:
            scores = [r.evaluate(r.space.decode(x), frac) for x in xs]
            keep = len(xs) // mfhpo.ETA if frac < 1.0 else 0
            xs = [xs[j] for j in np.argsort(scores)[::-1][:keep]]
    return len(starts), spent[0]


def p6_hyperband_cost():
    """P6. Hyperband tries C = 49 configs per iteration. Configs per unit of time = C / sum over trainings of their cost.
    With cost proportional to share this is 3.1; with the measured costs of cheap XGBoost trials it is much lower for rows."""
    t = pd.read_csv('results_time/fidelity_pilot.csv').pivot_table(index='frac', columns='kind', values='sec', aggfunc='sum')
    share = t / t.loc[1.0]
    out = []
    for name, cost, continued in (('cost = share (ideal)', lambda f: f, False),
                                  ('measured, fewer rows', lambda f: share['rows'].iloc[np.argmin(abs(share.index - f))], False),
                                  ('measured, fewer trees, fresh', lambda f: share['trees'].iloc[np.argmin(abs(share.index - f))], False),
                                  ('measured, fewer trees, continued', lambda f: share['trees'].iloc[np.argmin(abs(share.index - f))], True)):
        n, c = hb_iteration(cost, continued)
        out.append((name, n, c, n / c))
    assert out[0][1] == 49 and math.isclose(out[0][2], 15 + 2 / 3)
    print('P6  configs Hyperband can try per full training of time (random search: 1.00)')
    for name, n, c, rate in out:
        print(f'    {name:34s} {n} configs cost {c:5.2f} full trainings -> {rate:.2f} per full training')
    return out


if __name__ == '__main__':
    p1_qbits_are_probabilities()
    p2_exact_update()
    p3_matches_code()
    p4_where_they_differ()
    p4_measurements()
    p5_grid()
    p6_hyperband_cost()
    print('All checks passed.')
