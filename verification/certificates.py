import json
from fractions import Fraction as F
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from controllers.count import width


def read(name):
    return json.loads(Path('data/' + name + '.json').read_text())


def count_bounds(x):
    W, k, D = x['W'], x['k'], x['den']
    t = [v for length, v in x['t'] for _ in range(length)]
    assert D > 0 and len(t) == k + 1 and t[k] == 0 and min(t) >= 0 and max(t) <= D
    # charge each unit of mass for both possible departing bits
    low = min((W - m) * (4 * D * D - t[m] ** 2) - m * (D - t[m - 1]) ** 2 for m in range(k + 1))
    low = F(low, 4 * W * D * D)

    p = x['mass']
    assert len(p) <= k + 1 and min(p) > 0
    p = [0] * (k + 1 - len(p)) + p + [0]
    total = W * sum(p)
    S = 10**45
    high = 0
    for m in range(k + 1):
        z = (m + 1) * p[m + 1]
        r = z + (W - m) * p[m]
        if r:
            high += S * (4 * r - 5 * z) - (-S * z * z // r)
    high = F(high, 4 * S * total)
    assert 0 <= high - low < F(1, 10**12)
    return low, high


def moments(W, k, q):
    # unnormalized binomial weights, rounded out from the mode
    a, b = q.numerator, q.denominator - q.numerator
    mid = min(k, (W + 1) * a // (a + b))
    S = 10**65
    s = [S, mid * S, mid * mid * S]
    h = s.copy()
    for step in [-1, 1]:
        l = u = S
        for m in range(mid + step, -1 if step < 0 else k + 1, step):
            if step < 0:
                num, den = (m + 1) * b, (W - m) * a
            else:
                num, den = (W - m + 1) * a, m * b
            l, u = l * num // den, -(-u * num // den)
            for i in range(3):
                s[i] += l * m**i
                h[i] += u * m**i
    lo, hi = F(s[1], h[0]), F(h[1], s[0])
    v = F(s[2], h[0]) - hi**2
    w = F(h[2], s[0]) - lo**2
    return lo, hi, (5 - q) * v - q * (1 - q) * hi, (5 - q) * w - q * (1 - q) * lo


def guard_bounds(x):
    W, k = x['W'], x['k']
    l, r = map(F, x['guard'])
    assert 0 < l < r < 1 and W - k >= 3
    # the penultimate coefficient ratio is at least the last one
    p, a = F(k, W - k + 1), F(k, W)
    assert (5 * a + 4 * p) / (4 * (2 + p)) >= a
    m, _, dl, _ = moments(W, k, l)
    _, M, _, dr = moments(W, k, r)
    assert dl > 0 > dr
    lo, hi = 1 - (5 - l) * M / (4 * W), 1 - (5 - l) * m / (4 * W)
    assert lo <= hi < 1 - a and hi - lo < F(1, 10**9)
    if k == 1:
        assert 5 - 2 * l - (W - 1) * l * l > 0 > 5 - 2 * r - (W - 1) * r * r
    return lo, hi


def words():
    rows = []
    for W, k, bias in read('words'):
        size = len(next(iter(bias)))
        assert size in (W - 1, W)
        h = {int(s, 2): F(v) for s, v in bias.items()}
        assert len(h) == sum(comb(size, i) for i in range(k + 1))
        mask = (1 << size) - 1
        for s, b in h.items():
            assert 0 <= s <= mask and s.bit_count() <= k
            t = (2 * s) & mask
            value = 1 + h[t]
            if (s % (1 << (W - 1))).bit_count() < k:
                gap = h[t + 1] - h[t]
                q = min(1, max(0, F(5, 2) - 2 * gap))
                value += q * (gap - F(5, 4) + F(q, 4))
            rows.append([W, k, format(s, '0%db' % size), str(b), value - b])
    return pd.DataFrame(rows, columns=['W', 'k', 'word', 'bias', 'cost'])


S = 1 << 30


def step(v, i, j, upper):
    # the gain over a full set is the clipped quadratic conjugate
    a, b = v[i], v[j]
    gap = 5 * S // 4 + a - b
    g = np.clip(gap, 0, S // 2)
    cost = S + a - (g * g + (0 if upper else S - 1)) // S
    return np.where(gap >= S // 2, b, cost)


def reset(W, k):
    i = np.arange(k + 1)
    vals = []
    for upper in [False, True]:
        v = i * 0
        for _ in range(W):
            z = step(v, i, i - 1, upper)
            z[0] = S + v[0]
            v = z
        vals.append(F(int(v[k]), S * W))
    return vals


def startup(W, k, p):
    p = list(map(lambda a: F(*a), p)) + [F(0)]
    assert len(p) == k + 2 and sum(p) == 1 and min(p) >= 0
    h = sum(F(1, i) for i in range(2, W + 1))
    first = later = 0
    for m in range(k + 1):
        a = F(m, W)
        first += p[m] * (1 - 5 * a / 4 + a * a / 4 + a * (1 - a) * h / (4 * (W - 1)))
        z = F(m + 1, W) * p[m + 1]
        r = (1 - a) * p[m] + z
        if r:
            later += r - 5 * z / 4 + z * z / (4 * r)
    return first, later


def finite():
    rows = []
    for W, k, p in read('start'):
        first, later = startup(W, k, p)
        l, r = reset(W, k)
        mask = (1 << (W - 1)) - 1
        states = [x for x in range(mask + 1) if x.bit_count() <= k]
        pos = {x: i for i, x in enumerate(states)}
        a = np.array([pos[2 * x & mask] for x in states])
        b = np.array([pos.get((2 * x & mask) + 1, 0) for x in states])
        stop = np.array([x.bit_count() == k for x in states])
        lo = hi = a * 0
        for t in range(1, 64 * W + 1):
            lo = np.where(stop, S + lo[a], step(lo, a, b, False))
            hi = np.where(stop, S + hi[a], step(hi, a, b, True))
            B, rem = divmod(t, W)
            if rem or B & (B - 1):
                continue
            x, y = F(int(lo[0]), t * S), F(int(hi[0]), t * S)
            init = (first + (B - 1) * later) / B
            assert 0 <= y - x < F(1, 10**8) and x <= init
            assert (x, y) == (l, r) if B == 1 else x > r
            rows.append([W, k, B, float(l), float(r), float(x), float(y), float(init)])
    return pd.DataFrame(rows, columns='W k B reset reset_hi rolling rolling_hi initialized'.split())


def bridge(W, k):
    a = k / W
    return a * (1 - a) * (sum(1 / i for i in range(2, W + 1))) / (4 * (W - 1))


def sine(W, k, d):
    m = np.arange(k - d - 1, k + 1)
    p = np.sin(np.pi * np.arange(d + 2) / (d + 2)) ** 2 * 2 / (d + 2)
    z = np.r_[m[1:] * p[1:] / W, 0]
    r = (1 - m / W) * p + z
    return r @ width(z / r)


def stationary():
    costs = words().groupby(['W', 'k']).cost
    bounds = {key: (min(x), max(x)) for key, x in costs}
    rows = []
    for x in read('stationary'):
        W, k = x['W'], x['k']
        l, h = count_bounds(x)
        g = u = y = z = r = s = np.nan
        if x['guard']:
            g, u = guard_bounds(x)
            assert h < g if k > 1 else l <= u and h >= g
        if (W, k) in bounds:
            y, z = bounds[W, k]
            assert z - y < F(1, 10**10)
            assert z < l if k > 1 else y <= h and z >= l
        if x.get('target') and W <= 1024:
            r, top = reset(W, k)
            assert top - r < F(1, 10**8)
        if x.get('d'):
            s = sine(W, k, x['d'])
        rows.append([W, k, x.get('target'), *map(float, [l, h, g, u, y, z, r, s])])
    cols = 'W k target count count_hi guard guard_hi word word_hi reset sine'
    return pd.DataFrame(rows, columns=cols.split())
