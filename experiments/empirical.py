from math import ceil
from random import Random
import numpy as np
import pandas as pd
from scipy.stats import t
from controllers.learner import spacing


def read(name):
    return pd.read_csv('data/' + name + '.csv')


def interval(x):
    h = t.ppf(0.975, len(x) - 1) * x.sem()
    return x.mean(), x.mean() - h, x.mean() + h


def units(p):
    if p.startswith('bike'):
        return 1000
    return 10 if p.startswith('wine') else 1


def compare():
    rows = []
    for p, x in read('paired').groupby('protocol', sort=False):
        w = x.pivot(index='stream', columns=['target', 'method'], values='width')
        m = x.pivot(index='stream', columns=['target', 'method'], values='miss_rate')
        for key in w:
            target, method = key
            if method == 'count':
                continue
            base = (target, 'count')
            if base not in w:
                base = ('nominal', 'count')
            diff = w[base] - w[key]
            assert diff.notna().all()
            rows.append(
                [
                    p,
                    target,
                    method,
                    len(diff),
                    100 * m[base].mean(),
                    100 * m[key].mean(),
                    *interval(diff * units(p)),
                    100 * diff.mean() / w[key].mean(),
                ]
            )
    cols = 'data target method n count_miss other_miss gap lo hi pct'
    return pd.DataFrame(rows, columns=cols.split())


def nominal():
    x = read('paired').query('target=="nominal"').copy()
    x.width *= x.protocol.map(units)
    x.miss_rate *= 100
    x.full_rate *= 100
    return (
        x.groupby(['protocol', 'method'])
        .agg(
            width=('width', 'mean'),
            miss=('miss_rate', 'mean'),
            full=('full_rate', 'mean'),
            min_peak=('peak', 'min'),
            max_peak=('peak', 'max'),
        )
        .reset_index()
    )


def stress():
    x = read('stress')
    x[['miss_rate', 'bias']] *= 100
    return (
        x.groupby(['case', 'method'])[['bias', 'miss_rate', 'width', 'peak']].mean().reset_index()
    )


def fit_table():
    rng = Random(41023)
    rows = []
    for W in [256, 4096, 16384, 65536, 1048576]:
        h = min(0.125, W ** (-1 / 8))
        m = W // 2
        ranks = [ceil(m * (0.75 + j * h)) for j in [-1, 0, 1]]
        shape = np.diff([0, *ranks, m + 1])
        bad = 0
        ds = []
        for _ in range(4096):
            # uniform spacings give just the three order statistics we use
            gaps = [rng.gammavariate(int(z), 1.0) for z in shape]
            u = np.cumsum(gaps)[:3] / sum(gaps)
            values = (3 * u + u**2) / 4
            d, fallback = spacing(W, W // 4, h, values[::-1], floor=False)
            bad += fallback
            ds.append(d / W ** (1 / 3))
        ds.sort()
        rows.append([W, bad, *[ds[int(p * len(ds))] for p in [0.1, 0.5, 0.9]]])
    return pd.DataFrame(rows, columns=['W', 'fallback', 'p10', 'median', 'p90'])


def starts():
    rows = []
    for (law, B), x in read('learn').groupby(['law', 'B'], sort=False):
        costs = x.pivot(index='rep', columns='policy', values='value')
        raw = x.pivot(index='rep', columns='policy', values='width')
        assert costs.notna().all().all()
        d = costs['tail'] - costs['count']
        v = raw['tail'] - raw['count']
        if law == 'quadratic':
            v *= 65536 ** (2 / 3)
        rows.append(
            [
                law,
                B,
                len(d),
                *costs[['tail', 'ref', 'count', 'guard']].mean(),
                *interval(d),
                100 * d.mean() / costs['count'].mean(),
                *interval(v),
            ]
        )
    cols = 'law B n exp ref count guard diff lo hi pct raw raw_lo raw_hi'
    return pd.DataFrame(rows, columns=cols.split())


def bike():
    x = read('audit').set_index(['stream', 'policy'])
    d = x.xs('tail', level=1) - x.xs('count', level=1)
    d['residual'] = d.observed - d.expected
    print(d.apply(interval).T)
    b = read('bands')
    b['change'] = b.expected_diff - b.local_diff
    bins = pd.cut(b.hi, [-1, 0.09, 0.10, 0.11, 1])
    y = b.groupby(bins, observed=True)[['change', 'tail_mass', 'count_mass']].sum()
    assert abs(y.change.sum() - d.eval('expected-local').mean()) < 1e-9
    return y


def extras():
    for name, key in [
        ('issued', 'policy'),
        ('floor', ['law', 'policy']),
        ('replay', ['law', 'policy']),
    ]:
        print(name, read(name).groupby(key).mean(numeric_only=True))
    x = read('learn').query('B==66').copy()
    x['setup'] = (x['first'] + x.second) / 2
    x['miss_pct'] = x.misses * 100 / (65536 * 66)
    print(x.groupby(['law', 'policy'])[['setup', 'miss_pct', 'peak']].mean())
    stress_width = read('stress').pivot(index=['case', 'stream'], columns='method', values='width')
    print((stress_width['count'] - stress_width.reset).groupby(level=0).apply(interval))
    print(bike())
    print('two smallest earlier reserves', read('reserves').d.nsmallest(2).tolist())
    print('active bank means', read('audit').groupby('policy')['observed'].mean())
    v = compare().query('data=="housing"').set_index(['target', 'method']).gap
    print('reset gap closed (%)', 100 * (1 - v['count_base', 'slack'] / v['nominal', 'reset']))
    z = x[x.law == 'housing'].groupby('policy').setup.mean()
    print('setup gap closed (%)', 100 * (z.ref - z['tail']) / (z.ref - z['count']))
    print(
        read('finite')
        .groupby(['protocol', 'method'])[['absolute_width', 'miss_rate', 'full_map']]
        .mean()
    )
    y = read('paired').query('target in ["adjusted_base","nominal"]')
    for method, target in [('slack', 'adjusted_base'), ('reset', 'nominal')]:
        z = y[
            (y.target == target) & y.protocol.isin(['bike-chronological', 'bike-future-shuffled'])
        ]
        z = z.pivot(index='stream', columns=['protocol', 'method'], values='width')
        gap = z.xs('count', axis=1, level=1) - z.xs(method, axis=1, level=1)
        print(
            method,
            'chronological minus shuffled',
            interval(1000 * (gap.iloc[:, 0] - gap.iloc[:, 1])),
        )


def curve():
    c, r = np.loadtxt('data/bike.csv', delimiter=',', skiprows=1).T
    r.sort()

    def clipped(x):
        x = np.sort(x)
        i = np.searchsorted(x, r)
        return (np.r_[0, x.cumsum()][i] + (len(x) - i) * r) / len(x)

    prices = 1000 * (clipped(c) + clipped(1 - c))
    a = 6554 / 65536
    knots = a * np.array([0.5, 1, 1.5])
    values = prices[np.ceil(len(r) * (1 - knots)).astype(int) - 1]
    return prices, knots, np.poly1d(np.polyfit(knots, values, 2))


def ranks():
    prices, knots, poly = curve()
    m = len(prices)
    grid = np.sort(np.r_[np.arange(m + 1) / m, 1 - knots[::2]])
    nodes, weights = np.polynomial.legendre.leggauss(24)
    half = np.diff(grid)[:, None] / 2
    u = (grid[:-1, None] + half * (1 + nodes)).ravel()
    w = (weights * half).ravel()
    values = prices[(m * u).astype(int)]
    local = np.where((1 - u >= knots[0]) & (1 - u <= knots[2]), poly(1 - u), values)
    tests = read('ranks')
    error = 0.0
    for t, j, x, y in tests.itertuples(index=False):
        if j == 0 or j == t:
            assert x == y == 1000 * (j == t)
            continue
        logp = (j - 1) * np.log(u) + (t - j - 1) * np.log1p(-u)
        p = np.exp(logp - logp.max()) * w
        p /= p.sum()
        error = max(error, abs(np.sum(p * values) - x), abs(np.sum(p * local) - y))
    print(len(tests), 'ranks, max error', error)
    assert error < 4e-11
