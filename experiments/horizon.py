import numpy as np
import pandas as pd
from verification.certificates import bridge, sine
from controllers.count import width
from simulation.speed import samples


def rate(x):
    z = np.minimum(x, 1.0)
    return z * (1 + np.log1p(z**-3))


def evaluate(fresh=False):
    old = pd.read_csv('data/horizon.csv')
    old = old.pivot(index=['W', 'B'], columns='policy', values='scaled_excess')
    short = pd.read_csv('data/short.csv').set_index(['W', 'n'])
    rows = []
    for r in [16, 32, 64]:
        W = r**3
        k = W // 4
        p = 2 * np.sin(np.pi * np.arange(1, r + 2) / (r + 2)) ** 2 / (r + 2)
        a = np.arange(k - r, k + 1) / W
        h = sum(1 / i for i in range(2, W + 1)) / (4 * (W - 1))
        first = p @ (width(a) + a * (1 - a) * h)
        later = sine(W, k, r)
        base = width(0.25)
        reset = r * r * bridge(W, k)
        half = r * r * (bridge(W, k // 2) + width(0.125) - base)
        for B in sorted({1, 2, int(np.sqrt(r)), r // 8, r // 4, r // 2, r, r * 2, r * 4}):
            count = r * r * ((first - later) / B + later - base)
            saved = old.loc[W, B]
            bands = [np.nan, np.nan]
            if 2 <= B <= r:
                for i, key in enumerate(['proof_band', 'pilot_band']):
                    bands[i] = saved[key]
                    if fresh:
                        y = list(samples('bands', W, B, i, 0, 0, 0))
                        assert len(y) == B
                        bands[i] = np.mean(y, axis=0)[0]
            proof = reset if B == 1 else min(count, bands[0])
            best = min(proof, bands[1])
            vals = [reset, half, count, *bands, proof, best]
            keys = [
                'reset_bridge',
                'half_quota_reset',
                'paid_count',
                'proof_band',
                'pilot_band',
                'best_proof_construction',
                'best_including_pilot',
            ]
            assert np.allclose(vals, saved[keys], atol=1e-9, rtol=1e-9, equal_nan=True)
            x = B / r
            alg = np.nan
            if x >= 0.25 and B & (B - 1) == 0:
                alg = short.loc[(W, min(B, 16)), 'mean']
            rows.append([W, B, x, *vals, alg, best / rate(x), alg / rate(x)])
    cols = 'W B x reset half count band wide proof best alg ratio alg_ratio'
    return pd.DataFrame(rows, columns=cols.split())


def table():
    rows = []
    for W, x in evaluate().groupby('W'):
        r = round(np.cbrt(W))
        y = x.set_index('B')
        rows.append([W, y.best[2], y.proof[2], y.best[int(np.sqrt(r))], y.best[r]])
    return pd.DataFrame(rows, columns=['W', 'best2', 'proof2', 'sqrt', 'critical'])


def rerun():
    for i, x in pd.read_csv('data/short.csv').iterrows():
        seeds = [300 + i] if i < 5 else [305, 306]
        g = int(x.groups) // len(seeds)
        costs, errors = [], []
        for seed in seeds:
            for cost, *_ in samples(0, int(x.W), int(x.W) // 4, int(x.n), int(x.d), -seed, g):
                costs.append(cost)
            errors.append(np.std(costs[-g:], ddof=1) / np.sqrt(g))
        # the last cell averaged two independent equal-size batches
        se = np.linalg.norm(errors) / len(seeds)
        print(
            int(x.W),
            int(x.n),
            np.mean(costs),
            se,
            'pooled',
            np.std(costs, ddof=1) / np.sqrt(len(costs)),
            'saved',
            x['mean'],
            x.se,
            flush=True,
        )
