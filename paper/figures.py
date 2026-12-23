"""Figures for main.tex, from the project's own results and code.  python paper/figures.py"""
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D, CAP = 0.1 * math.pi, 0.98
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'  # validated slots 1-5
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'legend.frameon': False,
                     'pdf.fonttype': 42})  # TrueType: IEEE rejects Type 3 fonts


def rotate(p):
    return math.sin(min(math.asin(math.sqrt(p)) + D, math.pi / 2)) ** 2


def linear(p):
    return p + math.sin(2 * D) * (1 - p)


def update_figure():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.7), constrained_layout=True)
    ps = [i / 200 for i in range(201)]
    a.plot(ps, [rotate(p) - p for p in ps], color=BLUE, lw=1.5, label='rotation gate')
    a.plot(ps, [linear(p) - p for p in ps], color=ORANGE, lw=1.5, ls='--', label='linear (PBIL)')
    a.set(xlabel='p before the update', ylabel='step towards the best', xlim=(0, 1), ylim=(0, 0.62))
    a.legend(loc='upper right', fontsize=7)
    for rule, color, ls, mk in ((rotate, BLUE, '-', 'o'), (linear, ORANGE, '--', 's')):
        p, path = 0.02, [0.02]
        while p < CAP - 1e-12:
            p = min(rule(p), CAP)
            path.append(p)
        b.plot(range(len(path)), path, color=color, ls=ls, lw=1.5, marker=mk, ms=4)
    b.set(xlabel='updates', ylabel='p, starting wrong (0.02)', ylim=(0, 1), xticks=range(6))
    fig.savefig(os.path.join(HERE, 'fig_update.pdf'))


def regret_figure():
    t = open(os.path.join(HERE, '..', 'results_benchmark', 'paper_tables.md'), encoding='utf-8').read()
    table = t.split('| method | @5 |')[1].split('\n\n')[0].splitlines()[2:]  # rows of the first table
    rows = [line.strip().strip('|').split('|') for line in table]
    df = pd.DataFrame({r[0].strip(): [float(v) for v in r[1:]] for r in rows}, index=[5, 10, 20, 35, 50])
    show = [('random/full', 'random search', BLUE, 'o', ':'), ('tpe/full', 'TPE', ORANGE, 's', '-.'),
            ('random/hb', 'random + HB', AQUA, '^', '--'), ('pbil/hb', 'PBIL + HB', YELLOW, 'D', '-'),
            ('qea/hb', 'QEA + HB', MAGENTA, 'v', '-')]
    fig, ax = plt.subplots(figsize=(3.5, 2.1), constrained_layout=True)
    for key, name, color, mk, ls in show:  # marker and line style also tell series apart in grayscale
        ax.plot(df.index, df[key], color=color, lw=1.5, ls=ls, marker=mk, ms=4, label=name)
    ax.set(xlabel='budget (full trainings)', ylabel='mean normalised regret', xticks=df.index)
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(HERE, 'fig_regret.pdf'))


if __name__ == '__main__':
    update_figure()
    regret_figure()
    print('wrote fig_update.pdf, fig_regret.pdf')
