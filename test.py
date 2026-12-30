from collections import Counter
from fractions import Fraction
from itertools import combinations, product, accumulate
from random import Random
import numpy as np
from controllers import rolling
from controllers import count
from simulation import speed
from controllers import learner


def words(W, k, n, d):
    M = k - d
    center = [d // 2 + M * r // W for r in range(W + 1)]
    rows = {}
    for ids in combinations(range(W), M):
        row = tuple(int(i in ids) for i in range(W))
        rows[row] = list(accumulate(row, initial=0))
    for group in product(rows, repeat=n):
        paths = [rows[x] for x in group]
        if any(b < u - d or a > u for a, b, u in zip(paths[0], paths[-1], center)):
            continue
        if all(y - x <= d for a, b in zip(paths, paths[1:]) for x, y in zip(a, b)):
            yield sum(group, ())


def safe(bits, W, k):
    assert all(sum(bits[i : i + W]) <= k for i in range(len(bits)))


def exhaustive():
    cells = groups = children = zero = joins = 0
    for W in range(2, 8):
        for k in range(1, W):
            for n in range(1, 5):
                if W * n > 14 and (W, n) != (4, 4) or n == 4 and W != 4:
                    continue
                for d in range(k + 1):
                    args = W, k, n, d
                    paths = list(words(*args))
                    cells += 1
                    groups += len(paths)
                    freq = Counter(u[:i] for u in paths for i in range(n * W + 1))
                    assert rolling.completions(*args) == len(paths) > 0
                    for p in freq:
                        if len(p) == n * W:
                            continue
                        for b in [0, 1]:
                            x = rolling.completions(*args, p + (b,))
                            assert x == freq[p + (b,)], (args, p, b)
                            children += 1
                            zero += x == 0
                    for u in paths:
                        safe(u, W, k)
                        gen = rolling.requests(*args)
                        q = next(gen)
                        for i, b in enumerate(u):
                            assert q == Fraction(freq[u[:i] + (1,)], freq[u[:i]])
                            if i + 1 < len(u):
                                q = gen.send(b)
                    for a in {u[-W:] for u in paths}:
                        for b in {u[:W] for u in paths}:
                            safe(a + b, W, k)
                            joins += 1
    print(
        f'{cells} cells, {groups} groups, {children} children, '
        f'{zero} impossible, {joins} joins'
    )
    assert (cells, groups, children, zero, joins) == (179, 7136, 42404, 14245, 10979)


def larger():
    total = 0
    rng = Random(733001)
    for args in [(9, 4, 5, 1), (13, 7, 4, 3), (17, 16, 6, 6), (19, 2, 7, 1), (28, 7, 8, 3)]:
        W, k, n, d = args
        for mode in range(3):
            gen = rolling.requests(*args)
            q = next(gen)
            p = ()
            while True:
                x = rolling.completions(*args, p + (1,))
                assert q == Fraction(x, rolling.completions(*args, p))
                total += 1
                bit = (
                    rng.randrange(q.denominator) < q.numerator
                    if not mode
                    else (q > 0 if mode == 1 else q == 1)
                )
                p += (int(bit),)
                if len(p) == W * n:
                    break
                q = gen.send(bit)
            safe(p, W, k)
    assert total == 1668
    print(total, 'larger exact requests')


def simulator():
    errors = []
    for args in [(4, 2, 3, 0), (7, 4, 3, 2), (13, 7, 4, 3), (32, 8, 4, 2), (64, 16, 6, 2)]:
        W, k, n, d = args
        bits = []
        for i, (v, b, _) in enumerate(speed.samples(0, *args, 0, -3)):
            if i % (W * n) == 0:
                gen = rolling.requests(*args)
                q = next(gen)
            errors.append(abs(float(q) - v))
            bits.append(int(b))
            if (i + 1) % (W * n):
                q = gen.send(int(b))
        assert len(bits) == 3 * n * W
        safe(bits, W, k)
    assert max(errors) < 1e-10
    print(len(errors), 'C requests, max error', max(errors))
    x = np.array(list(speed.samples(0, 256, 64, 8, 2, 0, 400)))[:, 0]
    half = 1.966 * x.std(ddof=1) / 20
    print(f'400 groups: {x.mean():.6f} +/- {half:.6f}')
    assert abs(x.mean() - 0.489422) < half


def learning():
    assert learner.reference(65536, 16384) == 14
    assert learner.reference(65536, 6554) == 9
    for W in [16, 256, 1024, 65536]:
        for k in [1, W // 4, W - 1]:
            r = learner.reference(W, k)
            assert ((r - 1) * W) ** 3 < (k * (W - k)) ** 2 <= (r * W) ** 3
    rng = Random(91)
    for W, k in [(8, 1), (16, 4), (32, 8)]:
        for ref in (True, False):
            gen = learner.policy(W, k, lambda x, s: s[0], rng, ref)
            action = next(gen)
            bits = []
            for i in range(12 * W):
                j, cut, d = action
                score = rng.randrange(4), rng.random()
                bits.append(int(j == 0 or cut is not None and score > cut))
                action = gen.send((None, score))
            safe(bits, W, k)
    print('learner with ties, both starts: pass')


def saved():
    from verification import certificates as cert
    from experiments import checks
    from experiments import empirical as e
    from experiments import horizon

    checks.summary()
    assert len(cert.stationary()) == 29
    assert len(cert.finite()) == 35
    assert len(horizon.evaluate()) == 24
    assert list(e.fit_table().fallback) == [1824, 1091, 412, 25, 0]
    assert len(e.starts()) == 6
    print('saved groups, certificates, horizons and fits: pass')


def replay_checks():
    from experiments.replication.matching import deploy_grid, mix_to_target
    from experiments.replication.nominal import apply, rank_threshold

    history = [(0.5, 0.4)]
    assert rank_threshold(0, 0.1, history) == 'full'
    assert rank_threshold(1, 0.1, history) == 'empty'
    assert apply((0.5, 0.3), history[0], 0.5)[1] == 0
    assert apply((0.5, 0.6), history[0], 0.5)[1] == 1

    guard = {'guard': ('guard', 1, [1., 0.], 0., 0.)}
    results = deploy_grid(np.ones(5), np.zeros(5), guard, 42, 4, 1)
    assert results['guard'] == dict(width=0.6, miss_rate=0.4, full_rate=0.6, peak=1)

    dev = {'count_a': dict(width=1., miss_rate=0.), 'count_b': dict(width=0., miss_rate=0.1)}
    assert mix_to_target(dev, 'count', 0.15) is None
    assert mix_to_target(dev, 'count', 0.05)['share_right'] == 0.5


if __name__ == '__main__':
    exhaustive()
    larger()
    learning()
    simulator()
    saved()
    replay_checks()
    for W, target in zip([256, 1024, 4096, 65536], [0.456515, 0.553252, 0.631856, 0.734660]):
        cost = count.solve(W, W // 4)[0] * W ** (2 / 3)
        print(W, round(cost, 6))
        assert round(cost, 6) == target
    c, r, _, _ = count.constants()
    print('limits', c, r, 100 * (1 - r / c))
    assert (round(c, 3), round(r, 3), round(100 * (1 - r / c), 1)) == (0.829, 0.627, 24.3)
