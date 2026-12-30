from math import pi, comb
from time import perf_counter
from random import Random
import numpy as np
import pandas as pd
from scipy.stats import t
from controllers import count
from experiments.empirical import read
from controllers.rolling import requests, starts
from simulation.speed import samples, aci


def summary(check=False):
    a = read('groups')
    x = read('sim')
    for i, r in enumerate(x.itertuples()):
        y = a[(a.W == r.W) & (a.f == r.f)]
        if len(y):
            assert sorted(y.g) == list(range(r.groups))
            assert abs(y.cost.mean() - r.mean) < 1e-10 and abs(y.cost.sem() - r.se) < 1e-10
            x.loc[i, ['mean', 'se']] = y.cost.mean(), y.cost.sem()
        if check:
            c = count.solve(r.W, r.k, r.f)[0] * r.W ** (2 / 3)
            assert abs(c - r.count) < 5.1e-7
            assert round(count.constants(r.f)[2] * np.cbrt(r.W)) == r.d
    x['save'] = 100 * (1 - x['mean'] / x['count'])
    x['half'] = 100 * t.ppf(0.975, x.groups - 1) * x.se / x['count']
    # the nonquadratic panels have the local slope and curvature factored out
    for f in [1, 2, 3]:
        x.loc[x.f == f, ['mean', 'se', 'count']] /= count.constants(f)[3]
    return x


def simulate(f, W, groups=None, first=0):
    r = read('sim').query('W==@W and f==@f').iloc[0]
    g = int(r.groups) if groups is None else groups
    k, n, d = int(r.k), int(r.n), int(r.d)
    data = list(samples(f, W, k, n, d, first, g))
    v, full, elapsed, start = np.array(data).T
    se = v.std(ddof=1) / np.sqrt(g) if g > 1 else np.nan
    print(f, W, g, 'mean', v.mean(), 'se', se, 'saved', r['mean'], r.se)
    print(
        'full %',
        100 * full.mean() / (W * n),
        'us/round',
        elapsed.mean() * 1e6 / (W * n),
        'start s',
        max(start),
    )
    old = read('groups').query('W==@W and f==@f').set_index('g')
    if len(old) and 0 <= first and first + g <= len(old):
        print('max group error', abs(v - old.cost.loc[first : first + g - 1]).max())
    return pd.DataFrame(data, columns=['cost', 'full', 'seconds', 'start'])


def sweep(groups=None):
    print('saved percentages', read('dip'))
    for W in [2896, 3400]:
        d = round(count.constants()[2] * np.cbrt(W))
        c = count.solve(W, W // 4)[0] * W ** (2 / 3)
        n = (W - 1).bit_length()
        g = groups or max(30, 2400000 // (n * W))
        v = np.array(list(samples(0, W, W // 4, n, d, -W, g)))[:, 0]
        print(W, d, g, 100 * (1 - v.mean() / c), '+/-', 196 * v.std(ddof=1) / (np.sqrt(g) * c))


def timings(W):
    rng = Random(3)
    start = perf_counter()
    count.solve(W, W // 4, tol=1e-12)
    print('offline s', perf_counter() - start)
    simulate(0, W, 1)
    if W <= 1024:
        r = read('sim').query('f==0 and W==@W').iloc[0]
        n = int(r.n)
        gen = requests(W, W // 4, n, int(r.d))
        start = perf_counter()
        q = next(gen)
        for _ in range(n * W - 1):
            q = gen.send(int(rng.randrange(q.denominator) < q.numerator))
        print('exact us/round', (perf_counter() - start) * 1e6 / (n * W))


def baselines():
    for r in read('aci').itertuples():
        v, se = aci(r.W, r.eta, r.target)
        print(r.W, v, se, 'saved', r.mean, r.se, flush=True)


def full():
    rng = np.random.default_rng(11)
    for W, k in [(80, 8), (256, 64), (4096, 1024), (65536, 16384)]:
        _, q, p = count.solve(W, k)
        print(W, 'count %', 100 * (1 - k / W) * p[-1])
        if W < 65536:
            T = 600000 if W < 1000 else 1500000
            bits = [0] * W
            live = hits = 0
            for i, u in enumerate(rng.random(T)):
                live -= bits[i % W]
                hits += int(live == k and i > 20 * W)
                bits[i % W] = int(u < q[live])
                live += bits[i % W]
                assert live <= k
            print('sample %', 100 * hits / (T - 20 * W - 1))
    for W, g in [(256, 1500), (4096, 60), (65536, 4)]:
        simulate(0, W, g)
    x = read('bike_full')
    for key, y in x.groupby('protocol'):
        print(
            key,
            'all cells, W80, W80 T640 (%)',
            100 * y.full_map.mean(),
            100 * y.query('W==80').full_map.mean(),
            100 * y.query('W==80 and T==640').full_map.mean(),
        )


def examples():
    from fractions import Fraction as F

    H = sum(F(1, i) for i in range(1, 9))
    print('two rows', (15 - F(5, 4) + H / 32) / 16)
    p = [comb(8, j) * 3 ** (8 - j) for j in range(3)]
    stop = F(6 * p[-1], 8 * sum(p))
    print('guard', stop, stop + (1 - stop) * F(45, 64))
    print('one ticket', (F(4, 3) * F(13, 64) + 7) / (F(4, 3) + 7))
    for x in [(0.25 * 0.75) ** (2 / 3), 1]:
        print('fallback', 1.125 * x + pi**2 * 0.5 * (3 / 16) ** 2 / (6 * x * x))
    c, r, _, scale = count.constants()
    print('limits', float(c), float(r), 'normalized', float(c / scale), float(r / scale))
    q = read('sim').query('f==0 and W==65536').iloc[0]
    ac = read('aci').query('W==65536')['mean'].iat[0]
    print(
        'ACI vs count, algorithm vs ACI (%)',
        100 * (1 - ac / q['count']),
        100 * (1 - q['mean'] / ac),
    )
    print(
        'penultimate and preceding ratios',
        (5 * F(2, 8) + 4 * F(2, 7)) / (4 * (2 + F(2, 7))),
        F(2 * (5 * 8 + 6 - 2), 4 * 10 * 9),
    )
    print('guard', count.guard(65536, 16384)[0] * 65536 ** (2 / 3))
    print('reduced cap', count.width(0.125) - count.width(0.25))


def rational():
    # include the all-credits edge of the grid and narrow tubes at large W
    cases = [
        (W, k, n, d, seed)
        for W in range(2, 10)
        for k in range(1, W + 1)
        for n in (1, 3)
        for d in range(k + 1)
        for seed in (176, 709)
    ]
    cases += [
        (64, 16, 6, 1, 172),
        (128, 32, 7, 9, 23),
        (256, 64, 8, 3, 71),
        (256, 64, 8, 1, 501),
        (256, 64, 8, 10, 201),
        (1024, 256, 10, 4, 703),
    ]
    err = 0
    size = 0
    for W, k, n, d, seed in cases:
        gen = requests(W, k, n, d)
        q = next(gen)
        for i, (x, bit, _) in enumerate(samples(0, W, k, n, d, seed, -1)):
            size += 1
            err = max(err, abs(float(q) - x))
            if i + 1 < W * n:
                q = gen.send(int(bit))
    print(len(cases), size, err)
    assert size == 29168 and err < 1e-12


def memories():
    W, k = 32768, 8192
    _, q, p = count.solve(W, k)
    rng = np.random.default_rng(5)
    m = rng.choice(k + 1, p=p)
    bits = np.zeros(W, int)
    bits[rng.permutation(W)[:m]] = 1
    spare = []
    for t, u in enumerate(rng.random(2 * W + 1)):
        m -= bits[t % W]
        bits[t % W] = u < q[m]
        m += bits[t % W]
        if t % 64 == 0:
            spare.append(k - m)
    assert np.array_equal(spare, read('spare').spare)
    _, _, y = np.array(list(samples(0, W, k, 8, 13, 0, -1))).T
    paths = np.vstack([starts(8, 13), y.reshape(8, W)[:, 63::64].T])
    assert (np.diff(paths, axis=1) < 0).all()
    print('count trajectory matched, new ordered paths in out/paths.csv')
    return pd.DataFrame(paths)
