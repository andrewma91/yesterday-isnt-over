import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from verification import certificates as cert
from experiments import checks
from controllers import count
from experiments import empirical as e
from experiments import horizon

sns.set_theme(style='ticks', context='paper', font_scale=1.2)
colors = ['#1265bf', '#db4826', '#008564', '#814ebc', '#414751']
sns.set_palette(colors)
blue, red, green, violet, gray = colors


def panels(n=1, w=5, h=3.4):
    fig, axes = plt.subplots(1, n, figsize=(n * w, h), layout='constrained', squeeze=False)
    for ax in axes[0]:
        ax.grid(alpha=0.25)
    return axes[0]


def logx(ax, ticks):
    ax.set_xscale('log', base=2)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))


def timeline():
    (ax,) = panels(w=7, h=2.6)
    ax.axis('off')
    ax.set(xlim=(0.4, 8.6), ylim=(-1.6, 1.6))
    for i in range(1, 9):
        if i < 8:
            ax.annotate(
                '', (i + 0.78, 0), (i + 0.22, 0), arrowprops=dict(arrowstyle='->', color='0.55')
            )
        miss = i in (4, 5)
        ax.scatter(i, 0, s=470, facecolor='black' if miss else 'white', edgecolor='black')
        ax.text(i, 0, str(i), ha='center', va='center', color='white' if miss else 'black')
    for i, j, s, title in [
        (1, 4, 1, 'Block 1'),
        (5, 8, 1, 'Block 2'),
        (2, 5, -1, 'Rolling window 2–5'),
    ]:
        ax.plot(
            [i - 0.36, i - 0.36, j + 0.36, j + 0.36],
            np.array([0.38, 0.53, 0.53, 0.38]) * s,
            color='k',
        )
        ax.text(
            (i + j) / 2, (1.24 if s > 0 else -0.87), title, ha='center', va='center', weight='bold'
        )
        ax.text(
            (i + j) / 2,
            (0.87 if s > 0 else -1.24),
            '1 miss' if s > 0 else '2 misses > k = 1',
            ha='center',
            va='center',
        )
    ax.text(6, -1.03, '●  Miss      ○  Covered', va='center')


def paths():
    first = np.cumsum([0, 0, 1, 0, 0, 1, 0])
    good = np.cumsum([0, 1, 0, 1, 0, 0, 1])
    bad = np.cumsum([0, 1, 1, 1, 0, 0, 0])
    for i, ax in enumerate(panels(2)):
        ax.plot(first + 1 - i, color=gray, lw=3, label=['First prefix + 1', 'First path'][i])
        ax.plot(good - 2 * i, 'o-', color=blue, label='Feasible')
        ax.plot(bad - 2 * i, '--', color=red, lw=2, label='Violating')
        ax.scatter(3, 3 - 2 * i, s=65, facecolor='white', edgecolor=red, zorder=5)
        ax.set(
            title=['Crossing constraint', 'Translated paths'][i],
            xlabel='Prefix length',
            ylabel=['Miss count', 'Height'][i],
        )
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)


def memories():
    a, b = panels(2)
    h = e.read('spare').spare
    y = e.read('paths').to_numpy()
    assert (np.diff(y, axis=1) < 0).all()
    a.plot(h.index / 512, h / 32, lw=1)
    a.set(xlabel='Time in windows', ylabel='Spare credits / 32', title='How many')
    _, _, p = count.solve(32768, 8192)
    a.margins(x=0)
    a.set_ylim(0, 1.7)
    side = a.inset_axes([1.01, 0, 0.12, 1])
    side.fill_betweenx(np.arange(55) / 32, 0, p[::-1][:55], alpha=0.5)
    side.set(ylim=a.get_ylim(), xticks=[], yticks=[])
    b.plot(np.arange(len(y)) / 512, y / 32, lw=1)
    b.set(xlabel='Position in block', ylabel='Shifted misses / 32', title='When')


def transition(relative):
    (ax,) = panels(w=6)
    for i, (W, g) in enumerate(horizon.evaluate().groupby('W')):
        y = g[g.B > 1] if relative else g
        ax.plot(y.x, y.ratio if relative else y.best, 'o-', color=colors[i], label=f'{W:,}')
        ax.plot(y.x, y.alg_ratio if relative else y.alg, 'D--', color=colors[i], mfc='white')
    ax.set_xscale('log', base=2)
    ax.axvline(1, ls=':', color=gray)
    ax.set(
        xlabel='Blocks / $W^{1/3}$',
        ylabel='Excess / matched rate' if relative else 'Scaled excess',
        title='Solid  feasible envelope      Dashed  Algorithm 2',
    )
    ax.legend(title='Window', ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22))


def universal():
    (ax,) = panels(w=6)
    for f, g in checks.summary().query('1024<=W<=262144').groupby('f'):
        ax.errorbar(
            g.W,
            g.save,
            g.half,
            marker='os^D'[f],
            capsize=3,
            label=f'{count.names[f]}, a = {count.quota[f]:g}',
        )
    c, r, *_ = count.constants()
    ax.axhline(100 * (1 - r / c), ls=':', color=gray)
    ax.set(xlabel='Window', ylabel='Saving over count (%)')
    logx(ax, [1024, 4096, 16384, 65536, 262144])
    ax.legend(ncol=2)


def sharp():
    a, b, c = panels(3, w=4.1)
    x = checks.summary().query('f==0').set_index('W')
    y = e.read('aci').set_index('W')
    for ax in [a, b]:
        logx(ax, x.index[::2])
        ax.set_xlabel('Window')
    u, v, *_ = count.constants()
    for z in [u, v]:
        a.axhline(z, color=gray, ls=':')
    a.plot(x.index, x['count'], 'o-', label='Count')
    a.errorbar(x.index, x['mean'], x.half * x['count'] / 100, fmt='D-', label='Algorithm 2')
    a.errorbar(y.index, y['mean'], 1.96 * y.se, fmt='s--', label='Tuned ACI')
    a.set_ylabel('Scaled excess')
    a.legend()
    b.axhline(100 * (1 - v / u), color=gray, ls=':')
    b.axhline(0, color=gray, lw=0.8)
    b.errorbar(x.index, x.save, x.half, fmt='o-', color=red)
    b.set_ylabel('Saving over count (%)')
    W = 65536
    exp = e.starts().query('law=="quadratic" and B==66').exp.iloc[0]
    values = [
        count.guard(W, W // 4)[0] * W ** (2 / 3),
        x.loc[W, 'count'],
        y.loc[W, 'mean'],
        exp,
        x.loc[W, 'mean'],
    ]
    bars = c.barh(
        ['Guard', 'Count', 'ACI', 'Learner', 'Algorithm 2'],
        values,
        color=[gray, blue, green, violet, red],
    )
    c.bar_label(bars, fmt='%.3f', padding=4)
    c.set(xlim=(0, max(values) * 1.24), xlabel='Scaled excess at W = 65,536')
    c.invert_yaxis()


def paired():
    (ax,) = panels(w=6.8)
    x = e.compare().query('target=="0.07"')
    for i, m in enumerate(['guard', 'aci']):
        y = x[x.method == m]
        scale = 100 / y.data.map(e.units)
        dy = [(y.gap - y.lo) * scale, (y.hi - y.gap) * scale]
        ax.errorbar(
            y.gap * scale,
            np.arange(len(y)) + 0.25 * i,
            xerr=dy,
            fmt='o',
            capsize=3,
            label=['Constant guard', 'Guarded ACI'][i],
        )
    ax.set_yticks(
        np.arange(len(y)) + 0.125,
        ['Housing', 'Bike random', 'Bike future', 'Bike shuffled', 'Wine'],
    )
    ax.invert_yaxis()
    ax.axvline(0, color=gray, lw=1)
    ax.set_xlabel('Count minus comparator (support pp)')
    ax.legend(loc='upper left')


def bike():
    a, b = panels(2)
    prices, knots, poly = e.curve()
    risk = 1 - np.arange(1, len(prices) + 1) / len(prices)
    mask = (0.088 <= risk) & (risk < 0.122)
    q = risk[mask][::-1]
    a.axvspan(10, 11, color='0.93')
    a.step(100 * q, prices[mask][::-1], where='post', label='Bike bank')
    a.plot(100 * q, poly(q), '--', label='Local quadratic')
    a.set(xlabel='Population miss probability (%)', ylabel='Width (rentals)')
    a.legend()
    y = e.bike().change
    bars = b.barh(
        ['≤9%', '9–10%', '10–11%', '>11%'], y, color=[gray, gray, blue, gray], height=0.58
    )
    b.axvline(0, color=gray, lw=1)
    b.bar_label(bars, fmt='%+.3f', padding=4)
    b.invert_yaxis()
    b.set(xlim=(-0.055, 0.135), xlabel='Contribution to gap (rentals)')


def stationary():
    axes = panels(3, w=4.2)
    x = cert.stationary()
    for ax, (target, y) in zip(axes, x.groupby('target')):
        base = count.width(y.k / y.W)
        for key, fmt in [('count', '.-'), ('guard', 'o-'), ('sine', '--'), ('reset', '.')]:
            ax.plot(
                y.W, 100 * (y[key] - base), fmt, label=key, mfc='white' if key == 'guard' else None
            )
        ax.plot(y.W, [100 * cert.bridge(w, k) for w, k in zip(y.W, y.k)], label='reset bridge')
        ax.set(
            yscale='log', xlabel='Window', title=f'{target:.0%} quota', ylabel='Excess width (pp)'
        )
        logx(ax, [16, 256, 4096, 65536])
        ax.legend(fontsize=8)
    a = axes[-1]
    y = x.dropna(subset=['word']).sort_values('W')
    for j, key in enumerate(['word', 'guard']):
        v = 100 * (y[key] - y['count'])
        r = np.arange(len(y)) + 0.19 * j
        a.hlines(r, 0, v, color=colors[j])
        a.scatter(v, r, label=key, color=colors[j])
    a.set_yticks(np.arange(len(y)) + 0.095, [f'{w}, {k}' for w, k in zip(y.W, y.k)])
    a.axvline(0, color=gray, lw=1)
    a.set(title='Age information', xlabel='Gap to count (pp)', ylabel='Window, quota')
    a.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=2)


def finite(key):
    (ax,) = panels()
    for (W, k), g in cert.finite().groupby(['W', 'k']):
        ax.plot(g.B, 100 * (g[key] - g.reset), 'o-', label=f'({W}, {k})')
    logx(ax, g.B)
    ax.set(xlabel='Blocks', ylabel='Width over reset (pp)')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))


def branches():
    a, b = panels(2)
    x = horizon.evaluate()
    y = x[x.W == x.W.max()]
    for key in ['band', 'wide', 'count', 'reset']:
        a.plot(y.x, y[key], 'o-', label=key)
    a.set(xscale='log', xlabel='Blocks / $W^{1/3}$', ylabel='Scaled excess')
    a.axvline(1, color=gray, ls=':')
    a.legend()
    y = x[x.x == 1]
    for key in ['half', 'count', 'reset']:
        b.plot(y.W, y[key] / y.W ** (2 / 3), 'o-', label=key)
    b.set(yscale='log', xlabel='Window', ylabel='Excess width')
    logx(b, y.W)
    b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.21), ncol=2)


def rates():
    a, b = panels(2)
    u = np.geomspace(1 / 64, 4, 500)
    a.plot(u, horizon.rate(u))
    a.axvline(1, color=gray, ls=':')
    a.set(xscale='log', xlabel='Blocks / $W^{1/3}$', ylabel='Scaled rate')
    y = horizon.table()
    for key, label in zip(
        ['best2', 'sqrt', 'critical', 'proof2'],
        ['2 blocks', 'floor($W^{1/6}$)', '$W^{1/3}$', '2 blocks, proof only'],
    ):
        b.plot(y.W, y[key], '--' if key == 'proof2' else 'o-', label=label)
    logx(b, y.W)
    b.set(xlabel='Window', ylabel='Scaled excess')
    b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.21), ncol=2)


def draw(i):
    figs = [
        timeline,
        paths,
        memories,
        lambda: transition(False),
        universal,
        sharp,
        paired,
        bike,
        stationary,
        lambda: finite('initialized'),
        lambda: finite('rolling'),
        lambda: transition(True),
        branches,
        rates,
    ]
    if not 1 <= i <= len(figs):
        raise ValueError('use fig1 through fig14')
    figs[i - 1]()
    plt.savefig(f'out/fig{i}.png', dpi=200, bbox_inches='tight')
    plt.close()
