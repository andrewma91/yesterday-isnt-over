import json
from math import pi
from pathlib import Path
from subprocess import check_output, Popen, PIPE
import numpy as np
import pandas as pd
from controllers.learner import spacing, reference
from simulation.speed import exe, build

WINDOW_SIZE = 65_536


def uniform(x):
    return ((x >> 12) + 0.5) * 2**-52


def stream(bank, seed, B):
    n = 2 if bank is None else 3
    with Popen([exe, 'rng', str(seed), str(n * WINDOW_SIZE * B)], stdout=PIPE) as p:
        for _ in range(B):
            x = np.frombuffer(p.stdout.read(n * 8 * WINDOW_SIZE), np.uint64).reshape(WINDOW_SIZE, n)
            if bank is None:
                u = uniform(x[:, 0])
                scores = (3 * u + u * u) / 4
                centers = np.full(WINDOW_SIZE, -1.0)
                order = scores.argsort()
            else:
                indices = x[:, 0]
                assert (indices >= (1 << 64) % len(bank)).all()
                centers, scores = bank[indices % len(bank)].T
                order = np.lexsort((x[:, 1], scores))
            rank = np.empty(WINDOW_SIZE, int)
            rank[order] = np.arange(1, WINDOW_SIZE + 1)
            yield np.column_stack([rank, centers, scores, uniform(x[:, -1])])
        if p.wait():
            raise RuntimeError('stream failed')


def fit(x, k):
    m = WINDOW_SIZE // 2
    scores = np.sort(x[:m, 2])
    centers = x[m:, 1]
    a = k / WINDOW_SIZE
    h = min(a / 2, (1 - a) / 2, WINDOW_SIZE ** (-1 / 8))
    prices = []
    for risk in [a - h, a, a + h]:
        cut = scores[int(np.ceil(m * (1 - risk))) - 1]
        if centers[0] < 0:
            prices.append(cut)
        else:
            prices.append((np.minimum(1, centers + cut) - np.maximum(0, centers - cut)).mean())
    return spacing(WINDOW_SIZE, k, h, prices)[0]


def replay(law, rep=0, B=18, *, audit_dir=None):
    build()
    if B not in [18, 66]:
        raise ValueError('use 18 or 66 blocks')
    seed = dict(quadratic=150, housing=250, bike=350)[law] * 10**9 + rep
    bank = (
        None
        if law == 'quadratic'
        else np.loadtxt('data/' + law + '.csv', delimiter=',', skiprows=1)
    )
    k = WINDOW_SIZE // 4 if bank is None else 6554
    x = json.loads(Path('data/' + law + '.json').read_text())
    coin = check_output([exe, 'rng', str(seed + 600 * 10**9), '1'])
    u = uniform(np.frombuffer(coin, np.uint64))[0]
    m = int(x['lo'] + np.searchsorted(np.cumsum(x['mass']), u))
    count = np.r_[np.ones(x['lo'] - 1), x['q']]
    guard = np.r_[np.full(k, x['guard']), 0.0]
    start = round(np.cbrt(pi * pi * k * (1 - k / WINDOW_SIZE) ** 2 / 3))
    rows = []
    for name, mode, old, q in [
        ('tail', 0, start, None),
        ('ref', 0, reference(WINDOW_SIZE, k), None),
        ('count', 1, m, count),
        ('guard', 2, 0, guard),
    ]:
        if audit_dir is not None and name == 'ref':
            continue
        blocks = stream(bank, seed, B)
        first = next(blocks)
        d = fit(first, k)
        args = ['play', WINDOW_SIZE, k, mode, old, d, B]
        if audit_dir is not None:
            args.append(audit_dir / f'{name}.bin')
        with Popen([exe, *map(str, args)], stdin=PIPE, stdout=PIPE) as p:
            if q is not None:
                p.stdin.write(q.tobytes())
            p.stdin.write(first.tobytes())
            for block in blocks:
                p.stdin.write(block.tobytes())
            p.stdin.close()
            row = p.stdout.read().split()
            if p.wait():
                raise RuntimeError('policy failed')
        width, scaled, misses, peak = map(float, row)
        value = scaled if bank is None else width
        print(
            law,
            rep,
            B,
            name,
            d if mode == 0 else '-',
            width,
            value,
            int(misses),
            int(peak),
            flush=True,
        )
        rows.append((name, width, value, misses, peak))
    saved = pd.read_csv('data/learn.csv').query('law==@law and rep==@rep and B==@B')
    if len(saved):
        by = saved.set_index('policy')
        for name, *values in rows:
            old = by.loc[name, ['width', 'value', 'misses', 'peak']].to_numpy(float)
            np.testing.assert_allclose(values, old, rtol=0, atol=1e-9)
        print('matches saved widths, costs, misses and peaks')
    return rows
