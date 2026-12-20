"""run_dehb.optimize on a toy problem: uses every training level, keeps to the time limit, repeats exactly per seed."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '.dehb_pkgs'))
pytest.importorskip('dehb')
import mfhpo  # noqa: E402
import run_dehb  # noqa: E402

SPACE = {f'x{i}': {'type': 'float', 'range': (0, 1)} for i in range(5)}


def run(seed):
    used, fracs = [0.0], set()

    def f(params, frac):
        used[0] += frac
        fracs.add(frac)
        return -sum((v - 0.7) ** 2 for v in params.values()) - 0.05 * (1 - frac)

    r = run_dehb.optimize(f, SPACE, 'dehb', 'hb', 30, seed, clock=lambda: used[0], levels=64)
    return r, fracs, used[0]


def test_dehb_runner():
    r, fracs, used = run(0)
    assert fracs == set(mfhpo.FRACTIONS)
    assert used <= 30 + 1  # stops at the first check after the limit
    assert r.best_params is not None
    assert run(0)[0].best == r.best
