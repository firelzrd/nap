#!/usr/bin/env python3
"""The README's model figures: prediction.svg (what each model of the next
arrival scores on recorded idle periods) and prewake.svg (the cost of waking
early for a timer, as a function of the lead)."""
import math
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
COL = ['#257de0', '#f47230', '#00b894']
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.grid': True,
                     'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'svg.fonttype': 'none', 'svg.hashsalt': 'nap',
                     'font.family': 'DejaVu Sans'})


def save(fig, name):
    path = os.path.join(here, name + '.svg')
    fig.savefig(path, metadata={'Date': None})
    if os.environ.get('PNGDIR'):
        fig.savefig(os.path.join(os.environ['PNGDIR'], name + '.png'), dpi=100)
    text = open(path).read()
    open(path, 'w').write('\n'.join(l.rstrip() for l in text.split('\n')))


# 1. log-likelihood per period of the next arrival (recorded Zen 5 idle periods)
models = [('timers counted as arrivals\n(the usual target)', -2.056),
          ('hazard by time since entry', -1.450),
          ('renewal per source,\nby age since its last arrival', -1.443),
          ('renewal × learned correction\n(Nap)', -1.347)]
fig, a = plt.subplots(figsize=(8, 3.2))
for i, (n, v) in enumerate(models):
    a.barh(i, v, 0.6, color=COL[0] if i == 3 else '#9dbfe9', zorder=2)
    a.text(v - 0.03, i, f'{v:.3f}', va='center', ha='right', fontsize=9, color=TXT)
a.set_yticks(range(len(models)), [n for n, _ in models])
a.invert_yaxis()
a.set_xlim(-2.3, 0)
a.grid(axis='y', visible=False)
a.set_xlabel('log-likelihood of the next arrival, nats per idle period (higher is better)')
a.set_title('Predicting only the surprises, by the age of each source', loc='left',
            fontsize=11, color=TXT)
fig.tight_layout()
save(fig, 'prediction')

# 2. the prewake: wake a lead l before the timer, poll what is left
TX, TS = 40.0, 12.0			# exit latency at the timer: mean and spread (µs)
PPOLL = 1.0				# polling, per µs (the tables' unit)


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def cost(l, late):
    z = (l - TX) / TS
    early = (l - TX) * Phi(z) + TS * phi(z)		# E[(l - X)+]: polling
    after = (TX - l) * (1 - Phi(z)) + TS * phi(z)	# E[(X - l)+]: the program waits
    return PPOLL * early, late * after


fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
ls = [i * 0.5 for i in range(0, 201)]
for a, (late, name) in zip(ax, ((3.0, 'waiting priced 3× polling'), (57.0, 'waiting priced 57× polling'))):
    poll = [cost(l, late)[0] for l in ls]
    wait = [cost(l, late)[1] for l in ls]
    tot = [p + w for p, w in zip(poll, wait)]
    a.plot(ls, poll, color=COL[2], lw=2, label='polling early')
    a.plot(ls, wait, color=COL[1], lw=2, label='the program waits')
    a.plot(ls, tot, color=COL[0], lw=2.5, label='total')
    q = late / (PPOLL + late)
    lo, hi = -6.0, 6.0				# the lead: Phi(z) = q
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if Phi(mid) < q else (lo, mid)
    lbest = TX + lo * TS
    a.axvline(lbest, color=TXT2, lw=1, ls='--')
    a.annotate(f'best lead {lbest:.0f} µs', (lbest, min(tot)), xytext=(8, 30),
               textcoords='offset points', fontsize=9, color=TXT)
    a.set_title(name, loc='left', fontsize=10, color=TXT)
    a.set_xlabel('lead before the timer (µs); exit latency 40 ± 12 µs')
    a.set_ylim(0, min(max(tot), 6 * min(tot) + 60))
ax[0].set_ylabel('expected cost (polling units)')
ax[0].legend(frameon=False, fontsize=9)
fig.suptitle('Waking early for a known timer: the lead where polling and waiting cost the same',
             x=0.01, ha='left', fontsize=11, color=TXT)
fig.tight_layout()
save(fig, 'prewake')
