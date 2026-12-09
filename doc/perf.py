#!/usr/bin/env python3
"""The README's performance figure, from results-v0.7.0.json.
perf.py -> perf.svg (Nap with the driver's tables against teo)."""
import json
import os
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(here, 'results-v0.7.0.json')))['machines']
MACH = (('zen5', 'AMD Zen 5'), ('comet-lake-y', 'Intel Comet Lake-Y'),
        ('coffee-lake-refresh', 'Intel Coffee Lake Refresh'))
# categorical slots in fixed order (validated: CVD and normal-vision separation pass)
SER = (('balanced', 'Nap, balanced', '#257de0'), ('performance', 'Nap, performance', '#f47230'),
       ('teo', 'teo', '#00b894'))
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.grid': True,
                     'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'svg.fonttype': 'none', 'svg.hashsalt': 'nap',
                     'font.family': 'DejaVu Sans'})


def sess(m, prof, tab='driver'):
    return next(s for s in R[m]['sessions'] if s['tables'] == tab and s['profile'] == prof)


def med(runs, k):
    return st.median(r[k] for r in runs)


def draw(tab, fname, title):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={'height_ratios': [3, 2]})
    W = 0.26
    for c, (m, mname) in enumerate(MACH):
        # top: mean wakeup latency; teo pooled over both sessions (4 runs)
        a = ax[0][c]
        for i, wl in enumerate(('cyclictest', 'bursty')):
            vals = []
            for prof, _, _ in SER[:2]:
                vals.append(med(sess(m, prof, tab)['loads'][wl]['nap'], 'avg'))
            vals.append(st.median([r['avg'] for p in ('balanced', 'performance')
                                   for r in sess(m, p, tab)['loads'][wl]['teo']]))
            for j, ((_, lab, col), v) in enumerate(zip(SER, vals)):
                x = i + (j - 1) * W
                a.bar(x, v, W - 0.03, color=col, label=lab if i == 0 and c == 0 else None, zorder=2)
                a.text(x, v, f'{v:.1f}' if v < 20 else f'{v:.0f}', ha='center', va='bottom', fontsize=8, color=TXT)
        a.set_xticks([0, 1], ['timer (cyclictest)', 'bursty'])
        a.set_title(mname, fontsize=10, color=TXT, loc='left')
        a.grid(axis='x', visible=False)
        a.set_ylim(0, a.get_ylim()[1] * 1.12)
        if c == 0:
            a.set_ylabel('mean wakeup latency (µs)\nlower is better')
        # bottom: power against teo of the same session
        a = ax[1][c]
        for i, wl in enumerate(('idle', 'cyclictest', 'bursty')):
            for j, (prof, lab, col) in enumerate(SER[:2]):
                s = sess(m, prof, tab)['loads'][wl]
                v = round(100 * (med(s['nap'], 'W') / med(s['teo'], 'W') - 1)) + 0.0
                x = i + (j - 0.5) * W
                a.bar(x, v, W - 0.03, color=col, zorder=2)
                a.text(x, v, f'{v:+.0f}', ha='center', va='bottom' if v >= 0 else 'top',
                       fontsize=8, color=TXT)
        a.axhline(0, color=TXT2, lw=1, zorder=3)
        a.set_xticks([0, 1, 2], ['idle', 'timer', 'bursty'])
        a.grid(axis='x', visible=False)
        a.set_ylim(-32, 68)
        if c == 0:
            a.set_ylabel('package power\nvs teo (%)')
    fig.legend(loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(title,
                 x=0.01, ha='left', y=0.985, fontsize=11, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(here, fname + '.svg'), metadata={'Date': None})
    if os.environ.get('PNGDIR'):
        fig.savefig(os.path.join(os.environ['PNGDIR'], fname + '.png'), dpi=100)
    clean(os.path.join(here, fname + '.svg'))


def clean(path):
    text = open(path).read()
    open(path, 'w').write('\n'.join(l.rstrip() for l in text.split('\n')))


draw('driver', 'perf', "Nap v0.7.0 with the driver's tables (no calibration) against teo")
draw('calibrated', 'perf-cal', 'Nap v0.7.0 with calibrated tables against teo')


def tradeoff():
    """latency gained against power paid, every session, load and profile"""
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for c, (m, mname) in enumerate(MACH):
        a = ax[c]
        a.axhline(1, color=TXT2, lw=1, zorder=1)
        a.axvline(0, color=TXT2, lw=1, zorder=1)
        for tab, mk in (('driver', 'o'), ('calibrated', '^')):
            for prof, lab, col in SER[:2]:
                s = sess(m, prof, tab)['loads']
                for wl, tag in (('cyclictest', 'T'), ('bursty', 'B')):
                    x = 100 * (med(s[wl]['nap'], 'W') / med(s[wl]['teo'], 'W') - 1)
                    y = med(s[wl]['teo'], 'avg') / med(s[wl]['nap'], 'avg')
                    a.scatter(x, y, s=70, marker=mk, color=col, edgecolor='white',
                              linewidth=1.5, zorder=3)
                    a.annotate(tag, (x, y), xytext=(6, -3), textcoords='offset points',
                               fontsize=8, color=TXT2)
        a.set_yscale('log')
        a.set_yticks([0.5, 1, 2, 4, 8], ['0.5×', '1×', '2×', '4×', '8×'])
        a.set_ylim(0.5, 11)
        a.set_xlim(-30, 40)
        a.set_title(mname, fontsize=10, color=TXT, loc='left')
        a.set_xlabel('power vs teo (%)')
        if c == 0:
            a.set_ylabel('teo latency / Nap latency\nhigher is better')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='s', ms=9, color=col, label=lab) for _, lab, col in SER[:2]]
    h += [Line2D([], [], ls='', marker=mk, ms=8, color=TXT2, label=l)
          for mk, l in (('o', "driver's tables"), ('^', 'calibrated'))]
    fig.legend(handles=h, loc='upper left', ncol=4, frameon=False, bbox_to_anchor=(0.005, 0.93))
    fig.suptitle('What Nap buys and pays against teo (T = timer, B = bursty; mean latency)',
                 x=0.01, ha='left', y=0.985, fontsize=11, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(here, 'tradeoff.svg'), metadata={'Date': None})
    if os.environ.get('PNGDIR'):
        fig.savefig(os.path.join(os.environ['PNGDIR'], 'tradeoff.png'), dpi=100)
    clean(os.path.join(here, 'tradeoff.svg'))


tradeoff()
