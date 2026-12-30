from fractions import Fraction as F
from math import ceil, floor
import pandas as pd
from verification.certificates import count_bounds, read
from controllers.rolling import completions


def log_unit(x):
    # log x = 2 atanh(y), with the remaining terms bounded geometrically
    y = (x - 1) / (x + 1)
    assert 0 <= y <= F(1, 2)
    l = 2 * sum(y**i / i for i in range(1, 65, 2))
    return l, l + 2 * y**65 / (65 * (1 - y * y))


def information(W, d):
    N = completions(W, W // 4, 8, d)
    a = N * 3 ** (8 * (W - W // 4 + d))
    e = a.bit_length() - 1
    b = a >> (e - 100)
    l, _ = log_unit(F(b, 2**100))
    _, u = log_unit(F(b + 1, 2**100))
    x, y = log_unit(F(2))
    return (16 * W - e) * x - u, (16 * W - e) * y - l


def verify():
    laws = {x['W']: x for x in read('stationary') if x['k'] * 4 == x['W']}
    for row in pd.read_csv('data/bounds.csv', dtype=str).itertuples():
        W, d = int(row.W), int(row.d)
        scale = 10**20
        r = floor(W ** (1 / 3) * scale)
        while r**3 > W * scale**3:
            r -= 1
        while (r + 1) ** 3 <= W * scale**3:
            r += 1
        s, t = F(r, scale), F(r + 1, scale)
        l, h = count_bounds(laws[W])
        base = F(45, 64)
        assert F(row.count_lo) <= (l - base) * s * s <= (h - base) * t * t <= F(row.count_hi)
        i, j = information(W, d)
        x, y = log_unit(F(3))
        assert (F(9 * d, 8) + j / 64) / s <= F(row.pinsker_hi)
        assert F(row.refined_lo) <= (F(9 * d, 8) + i / (64 * y)) / t
        assert (F(9 * d, 8) + j / (64 * x)) / s <= F(row.refined_hi)
        print(W, d, 'pass', flush=True)


def table():
    rows = []
    for r in pd.read_csv('data/bounds.csv', dtype=str).itertuples():
        u = F(r.refined_hi)
        low = F(r.count_lo)
        assert round(low, 6) == round(F(r.count_hi), 6)
        gain = floor(10000 * (1 - u / low))
        rows.append(
            [
                r.W,
                r.d,
                float(round(low, 6)),
                ceil(1_000_000 * F(r.pinsker_hi)) / 1e6,
                ceil(1_000_000 * u) / 1e6,
                gain / 100 if gain > 0 else '--',
            ]
        )
    return pd.DataFrame(rows, columns=['W', 'd', 'count', 'U0', 'U', 'saving_pct'])
